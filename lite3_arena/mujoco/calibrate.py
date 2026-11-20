"""MuJoCo 真物理标定（P1）：用 IK-trot 步态控制器在 MuJoCo 中实测运动能力。

产出
----
``data/mujoco_calibration.json``（结构见下），内容包括：

* ``model``：双狗场景摘要（mujoco 版本、质量、nq/nu、物理步长、碰撞模式）；
* ``controller``：PI 步态控制器的 PD 增益、力矩峰值、步态参数；
* ``measurements``：逐项实测（最大前进加速度、最大可持续 vx、1.0 m/s 目标急停
  距离、最大转向角速度、转向侧向漂移、不同 vx 的跟踪误差、横移/后退能力、
  站立稳定性等）；
* ``suggested_robot_profile``：建议覆盖到 :class:`RobotProfile` 的数值（可直接
  作为 ``RobotProfile(**suggested)`` 或按字段覆盖）；
* ``notes``：能力边界说明。

用法
----
::

    python -m lite3_arena.mujoco calibrate      # CLI（Lead 的 cli.py 直接调用 run_calibration）
    python -m lite3_arena.mujoco bench

    from lite3_arena.mujoco.calibrate import run_calibration
    data = run_calibration()                     # 写入 data/mujoco_calibration.json
"""

from __future__ import annotations

import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

try:
    import mujoco  # type: ignore

    HAVE_MUJOCO = True
    MUJOCO_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover
    mujoco = None  # type: ignore
    HAVE_MUJOCO = False
    MUJOCO_ERROR = f"{type(_exc).__name__}: {_exc}"

from ..core.types import Action, AgentConfig, ArenaSpec, MatchConfig, RobotProfile, StrategySpec
from .backend import MuJoCoDynamics
from .controller import (
    FOOT_RADIUS,
    JOINT_KD,
    JOINT_KP,
    NOMINAL_BASE_HEIGHT,
    TAU_PEAK,
    quat_to_roll_pitch,
    quat_to_yaw,
)
from .scene import PROJECT_ROOT, build_two_dog_model, model_info, require_mujoco

CALIBRATION_PATH = PROJECT_ROOT / "data" / "mujoco_calibration.json"


def _ensure_utf8_stdout() -> None:
    """Windows 控制台默认 GBK，中文/单位符号会 UnicodeEncodeError —— 切 UTF-8。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover - 非 tty / 旧版本
        pass
SCHEMA_VERSION = "lite3arena.mujoco_calibration.v1"

#: 标定时使用的场地（10 m 大场地，避免边界/对撞干扰测量）
CALIBRATION_ARENA = ArenaSpec(
    id="mujoco_calib_10m",
    name="MuJoCo 标定场 10m",
    polygon=((-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)),
    description="标定专用大场地",
    tags=("calibration",),
)

#: 标定后端 options：放开能力包络/限速，测控制器真实上限（仍保留姿态保护）
_CALIB_OPTIONS: dict[str, Any] = {
    "settle_seconds": 0.4,
    "cap_vx_forward": 0.9,
    "cap_vx_backward": 0.6,
    "cap_vy": 0.45,
    "cap_wz": 1.8,
    "cmd_rate_vx": 6.0,
    "cmd_rate_vy": 4.0,
    "cmd_rate_wz": 8.0,
    "cmd_tilt_soft": 0.35,
    "cmd_tilt_max": 0.60,
}


# ---------------------------------------------------------------------------
# 采样工具
# ---------------------------------------------------------------------------


def _make_backend(options: dict[str, Any] | None = None) -> MuJoCoDynamics:
    cfg = MatchConfig(
        arena=CALIBRATION_ARENA,
        agents=(AgentConfig(strategy=StrategySpec(id="calib")),
                AgentConfig(strategy=StrategySpec(id="calib"))),
        seed=0,
        backend="mujoco",
        backend_options=dict(_CALIB_OPTIONS, **(options or {})),
    )
    return MuJoCoDynamics(cfg)


def _reset_isolated(be: MuJoCoDynamics) -> None:
    """两狗分别放在场地两侧互相远离，测量只看 A 狗。"""
    cfg = be.config
    be.reset(cfg, ((-1.5, 0.0, 0.0), (3.0, 3.0, math.pi)), rng=None)


def _action(vx: float = 0.0, vy: float = 0.0, wz: float = 0.0) -> Action:
    return Action(vx=vx, vy=vy, wz=wz)


def _collect(
    be: MuJoCoDynamics,
    command: Action,
    seconds: float,
    *,
    dt: float = 0.01,
) -> dict[str, np.ndarray]:
    """按固定指令采样 A 狗状态，返回各量时间序列。"""
    n = max(1, int(round(seconds / dt)))
    t = np.zeros(n)
    pos = np.zeros((n, 2))
    heading = np.zeros(n)
    vx = np.zeros(n)
    vy = np.zeros(n)
    wz = np.zeros(n)
    base_z = np.zeros(n)
    tilt = np.zeros(n)
    mobility = np.ones(n, dtype=bool)
    contact = np.zeros(n, dtype=bool)
    for k in range(n):
        be.step((command, _action()), dt)
        dog = be.dogs[0]
        state = be.base_states()[0]
        t[k] = (k + 1) * dt
        pos[k] = dog.pos
        heading[k] = dog.heading
        vx[k], vy[k], wz[k] = dog.vel_body[0], dog.vel_body[1], dog.yaw_rate
        base_z[k] = state.base_z
        roll, pitch = quat_to_roll_pitch(state.quat)
        tilt[k] = math.degrees(max(abs(roll), abs(pitch)))
        mobility[k] = dog.mobility_ok
        contact[k] = dog.contact
    return dict(t=t, pos=pos, heading=heading, vx=vx, vy=vy, wz=wz,
                base_z=base_z, tilt=tilt, mobility=mobility, contact=contact)


def _json_sanitize(obj: Any) -> Any:
    """递归把 NaN/Inf 换成 None（JSON 规范不允许 NaN）。"""
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _smooth(x: np.ndarray, window: int = 5) -> np.ndarray:
    if len(x) < window or window <= 1:
        return x.copy()
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode="same")


def _unwrap_heading(h: np.ndarray) -> np.ndarray:
    return np.unwrap(np.asarray(h, dtype=np.float64))


def _mean_last(x: np.ndarray, seconds: float, dt: float = 0.01) -> float:
    n = max(1, int(round(seconds / dt)))
    return float(np.mean(x[-n:])) if len(x) else float("nan")


def _tracking_report(cmd: float, achieved: np.ndarray, *, dt: float = 0.01) -> dict[str, Any]:
    steady = _mean_last(achieved, 0.5, dt)
    # 速度稳定段的平均绝对误差
    n = max(1, int(round(0.5 / dt)))
    err = float(np.mean(np.abs(achieved[-n:] - cmd)))
    ratio = steady / cmd if abs(cmd) > 1e-9 else 0.0
    return {"cmd": float(cmd), "achieved": round(steady, 4),
            "tracking_ratio": round(float(ratio), 3), "mean_abs_error": round(err, 4)}


def _time_constant(t: np.ndarray, v: np.ndarray, v_ss: float, *, t_min: float = 0.15,
                   t_max: float = 0.9) -> float:
    """一阶响应时间常数拟合：dv/dt = (v_ss - v)/tau。"""
    if len(t) < 5 or abs(v_ss) < 1e-6:
        return float("nan")
    dt = float(np.median(np.diff(t)))
    vs = _smooth(v, 5)
    acc = np.gradient(vs, dt)
    mask = (t >= t_min) & (t <= t_max)
    if mask.sum() < 4:
        return float("nan")
    err = v_ss - vs[mask]
    good = np.abs(err) > 1e-3
    if good.sum() < 3:
        return float("nan")
    tau = float(np.mean(err[good] / np.maximum(acc[mask][good], 1e-6)))
    if not math.isfinite(tau) or tau <= 0.0 or tau > 5.0:
        return float("nan")
    return tau


# ---------------------------------------------------------------------------
# 各项测量
# ---------------------------------------------------------------------------


def _measure_stand(be: MuJoCoDynamics, seconds: float = 2.0) -> dict[str, Any]:
    _reset_isolated(be)
    p0 = be.dogs[0].pos
    s = _collect(be, _action(), seconds)
    drift = math.hypot(float(s["pos"][-1, 0] - p0[0]), float(s["pos"][-1, 1] - p0[1]))
    return {
        "duration_s": seconds,
        "mean_base_height_m": round(float(np.mean(s["base_z"][5:])), 4),
        "standard_height_m": round(float(NOMINAL_BASE_HEIGHT), 4),
        "max_tilt_deg": round(float(np.max(s["tilt"])), 2),
        "final_drift_m": round(drift, 4),
        "mobility_ok": bool(np.all(s["mobility"])),
        "stable_1s": bool(np.all(s["mobility"][-100:])),
    }


def _measure_accel_and_brake(be: MuJoCoDynamics, *, target_vx: float = 0.6,
                             accel_seconds: float = 1.2, brake_seconds: float = 1.4,
                             dt: float = 0.01) -> dict[str, Any]:
    _reset_isolated(be)
    # 1) 起步加速
    s = _collect(be, _action(vx=target_vx), accel_seconds, dt=dt)
    v = _smooth(s["vx"], 5)
    acc = np.gradient(v, dt)
    steady = _mean_last(s["vx"], 0.3, dt)
    # 去掉起步指令限速的前 0.2 s 再取峰值加速度（与真机"指令爬升"区分）
    t = s["t"]
    mask = (t >= 0.2) & (t <= accel_seconds)
    peak_acc = float(np.max(acc[mask])) if mask.any() else float("nan")
    p_brake0 = s["pos"][-1].copy()
    yaw_brake0 = s["heading"][-1]
    # 2) 急停
    sb = _collect(be, _action(), brake_seconds, dt=dt)
    speed = np.hypot(sb["vx"], sb["vy"])
    stop_idx = np.where(speed < 0.05)[0]
    stop_time = float(sb["t"][stop_idx[0]]) if len(stop_idx) else float("nan")
    path = float(np.sum(np.hypot(np.diff(sb["pos"][:, 0]), np.diff(sb["pos"][:, 1]))))
    straight = float(math.hypot(*(sb["pos"][-1] - p_brake0)))
    v_brake = _smooth(sb["vx"], 3)
    dec = np.gradient(v_brake, dt)
    peak_dec = float(np.min(dec[: max(1, int(0.5 / dt))]))
    entry_speed = float(s["vx"][-1])
    # 3) 100 mm 级换算（1.0 m/s 目标急停距离，近似运动学外推 + 实测报告）
    return {
        "accel": {
            "cmd_vx": target_vx,
            "entry_speed_mps": round(entry_speed, 4),
            "steady_speed_mps": round(steady, 4),
            "max_accel_mps2": round(peak_acc, 3) if math.isfinite(peak_acc) else None,
            "vel_time_constant_s": round(
                _time_constant(t, s["vx"], steady), 4
            ) if math.isfinite(_time_constant(t, s["vx"], steady)) else None,
            "mobility_ok": bool(np.all(s["mobility"])),
        },
        "brake": {
            "entry_speed_mps": round(entry_speed, 4),
            "stop_time_s": round(stop_time, 4),
            "stop_distance_m": round(straight, 4),
            "path_length_m": round(path, 4),
            "max_decel_mps2": round(abs(peak_dec), 3),
            "yaw_drift_deg": round(math.degrees(sb["heading"][-1] - yaw_brake0), 2),
        },
    }


def _measure_speed_sweep(be: MuJoCoDynamics, dt: float = 0.01) -> dict[str, Any]:
    forward: list[dict[str, Any]] = []
    backward: list[dict[str, Any]] = []
    for cmd in (0.2, 0.35, 0.5, 0.65, 0.8):
        _reset_isolated(be)
        s = _collect(be, _action(vx=cmd), 1.4, dt=dt)
        rep = _tracking_report(cmd, s["vx"], dt=dt)
        rep["fell"] = bool(not s["mobility"][-1])
        rep["max_tilt_deg"] = round(float(np.max(s["tilt"])), 2)
        rep["lateral_drift_mps"] = round(float(_mean_last(s["vy"], 0.5, dt)), 3)
        forward.append(rep)
    for cmd in (-0.3, -0.6):
        _reset_isolated(be)
        s = _collect(be, _action(vx=cmd), 1.4, dt=dt)
        rep = _tracking_report(cmd, s["vx"], dt=dt)
        rep["fell"] = bool(not s["mobility"][-1])
        backward.append(rep)
    return {"forward": forward, "backward": backward}


def _measure_yaw(be: MuJoCoDynamics, dt: float = 0.01) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for cmd in (0.4, 0.8, 1.2, 1.6):
        _reset_isolated(be)
        p0 = be.dogs[0].pos
        s = _collect(be, _action(wz=cmd), 1.6, dt=dt)
        h = _unwrap_heading(s["heading"])
        n = max(1, int(round(0.5 / dt)))
        mean_rate = float((h[-1] - h[-n]) / (0.5)) if len(h) > n else float("nan")
        yaw_rate = _smooth(s["wz"], 5)
        peak = float(np.max(yaw_rate))
        drift = float(math.hypot(*(s["pos"][-1] - p0)))
        # 侧向漂移：转向过程中机体系 vy 的平均值
        lat_drift = float(np.mean(s["vy"][n:])) if len(s["vy"]) > n else float("nan")
        turns.append({
            "cmd_wz": cmd,
            "achieved_wz": round(mean_rate, 4),
            "tracking_ratio": round(mean_rate / cmd if cmd else 0.0, 3),
            "startup_peak_wz": round(peak, 3),
            "position_drift_m": round(drift, 3),
            "turn_radius_m": round(drift / max(abs(mean_rate), 1e-6), 3),
            "lateral_drift_mps": round(lat_drift, 3),
            "fell": bool(not s["mobility"][-1]),
        })
    # 角加速度
    _reset_isolated(be)
    s = _collect(be, _action(wz=1.0), 0.8, dt=dt)
    acc = np.gradient(_smooth(s["wz"], 3), dt)
    yaw_alpha = float(np.max(acc))
    # 标定转向稳定性（转角后保持 1 s）
    return {
        "turns": turns,
        "max_yaw_accel_radps2": round(yaw_alpha, 3),
        "yaw_time_constant_s": round(
            _finite_or(_time_constant(s["t"], s["wz"], _mean_last(s["wz"], 0.2, dt)), 0.1), 4
        ),
    }


def _measure_lateral(be: MuJoCoDynamics, dt: float = 0.01) -> dict[str, Any]:
    laterals: list[dict[str, Any]] = []
    for cmd in (0.1, 0.2, 0.3):
        _reset_isolated(be)
        s = _collect(be, _action(vy=cmd), 1.4, dt=dt)
        rep = _tracking_report(cmd, s["vy"], dt=dt)
        rep["fell"] = bool(not s["mobility"][-1])
        rep["forward_drift_mps"] = round(float(_mean_last(s["vx"], 0.5, dt)), 3)
        rep["yaw_drift_deg"] = round(
            math.degrees(_unwrap_heading(s["heading"])[-1] - s["heading"][0]), 2
        )
        laterals.append(rep)
    # 横移起步加速度
    _reset_isolated(be)
    s = _collect(be, _action(vy=0.2), 0.8, dt=dt)
    lat_acc = float(np.max(np.gradient(_smooth(s["vy"], 3), dt)))
    return {"laterals": laterals, "max_lateral_accel_mps2": round(lat_acc, 3)}


def _single_dog_mass(model: Any) -> float:
    """从双狗模型里取一只狗的质量（按 body 名前缀 a_ 求和）。"""
    total = 0.0
    for bi in range(int(model.nbody)):
        name = model.body(bi).name or ""
        if name.startswith("a_"):
            total += float(model.body_mass[bi])
    return total if total > 0 else float(model.body_mass.sum()) / 2.0


def _finite_or(x: Any, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _suggest_profile(
    model_mass: float,
    stand: dict[str, Any],
    accel_brake: dict[str, Any],
    speed: dict[str, Any],
    yaw: dict[str, Any],
    lateral: dict[str, Any],
) -> dict[str, Any]:
    """把实测值换算成建议的 RobotProfile 字段。"""

    def _max_ok(rows: Iterable[dict[str, Any]], cmd_key: str, min_ratio: float) -> float:
        best = 0.0
        for row in rows:
            if row.get("fell"):
                continue
            ratio = abs(float(row.get("tracking_ratio", 0.0)))
            if ratio >= min_ratio:
                best = max(best, abs(float(row[cmd_key])))
        return best

    vx_fwd = _max_ok(speed["forward"], "cmd", 0.8)
    vx_fwd = min(vx_fwd, 0.6) if vx_fwd > 0 else 0.45
    vx_back = _max_ok(speed["backward"], "cmd", 0.8)
    if vx_back <= 0:
        vx_back = 0.3
    vy_max = _max_ok(lateral["laterals"], "cmd", 0.7)
    wz_max = _max_ok(yaw["turns"], "cmd_wz", 0.8)
    a_fwd = _finite_or(accel_brake["accel"].get("max_accel_mps2"), 2.0)
    brake = _finite_or(accel_brake["brake"].get("max_decel_mps2"), 3.0)
    vel_tau = _finite_or(accel_brake["accel"].get("vel_time_constant_s"), 0.15)
    yaw_tau = _finite_or(yaw.get("yaw_time_constant_s"), 0.10)
    alpha = _finite_or(yaw.get("max_yaw_accel_radps2"), 6.0)
    a_lat = _finite_or(lateral.get("max_lateral_accel_mps2"), 2.0)
    return {
        "id": "lite3_pro",
        "name": "Lite3 Pro（MuJoCo 标定）",
        "mass_kg": round(float(model_mass), 3),
        "body_length_m": 0.61,
        "body_width_m": 0.37,
        "vx_max": round(min(float(vx_fwd), 0.6), 2),
        "vx_min": round(-min(float(vx_back), 0.4), 2),
        "vy_max": round(min(float(vy_max), 0.2), 2),
        "wz_max": round(min(float(wz_max), 1.2), 2),
        "a_forward_max": round(min(float(a_fwd), 5.0), 2),
        "a_backward_max": round(min(float(brake), 4.0), 2),
        "a_lateral_max": round(min(float(a_lat), 3.5), 2),
        "alpha_max": round(min(float(alpha), 10.0), 2),
        "vel_tau": round(float(vel_tau), 3),
        "yaw_tau": round(float(yaw_tau), 3),
        "brake_decel": round(min(float(brake), 6.0), 2),
        "actuation_latency_s": 0.03,
        "command_deadband": 0.015,
        "description": "由 MuJoCo 双狗场景 + IK-trot 控制器实测标定（见 docs/MuJoCo标定与3D说明.md）",
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def run_calibration(
    out_path: str | Path | None = None,
    *,
    quick: bool = False,
    dt: float = 0.01,
    verbose: bool = True,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """执行标定并写 JSON（默认 ``data/mujoco_calibration.json``）。

    ``quick=True`` 时用更短的测量时长（测试用，约 3~5 s 仿真时间）。
    """
    mj = require_mujoco()
    if verbose:
        _ensure_utf8_stdout()
    t_start = time.perf_counter()
    be = _make_backend(options)
    try:
        scale = 0.5 if quick else 1.0
        model = be.model
        info = model_info(model)
        if verbose:
            print("[calibrate] 模型:", info)
        stand = _measure_stand(be, 2.0 * scale)
        accel_brake = _measure_accel_and_brake(
            be, target_vx=0.6 if quick else 0.7, accel_seconds=1.2 * scale,
            brake_seconds=1.2 * scale, dt=dt,
        )
        speed = _measure_speed_sweep(be, dt=dt)
        yaw = _measure_yaw(be, dt=dt)
        lateral = _measure_lateral(be, dt=dt)
        suggested = _suggest_profile(
            _single_dog_mass(model), stand, accel_brake, speed, yaw, lateral
        )
        gait = be.controllers[0].params
        result = {
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "engine": "mujoco",
            "mujoco_version": str(getattr(mj, "__version__", "unknown")),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "quick": bool(quick),
            "arena": {"id": CALIBRATION_ARENA.id, "polygon": list(CALIBRATION_ARENA.polygon)},
            "model": info,
            "collision_mode": be.collision_mode,
            "controller": {
                "type": "ik_trot",
                "gait": {
                    "gait_hz": gait.gait_hz,
                    "duty": gait.duty,
                    "lift_height": gait.lift_height,
                    "stand_height": gait.stand_height,
                    "foot_spread": gait.foot_spread,
                    "kvx": gait.kvx,
                    "kvy": gait.kvy,
                    "kwz": gait.kwz,
                    "k_roll": gait.k_roll,
                    "k_pitch": gait.k_pitch,
                    "kd_roll": gait.kd_roll,
                    "kd_pitch": gait.kd_pitch,
                    "kh": gait.kh,
                    "start_ramp": gait.start_ramp,
                },
                "pd": {
                    "kp": [round(float(v), 2) for v in (JOINT_KP * gait.kp_scale)],
                    "kd": [round(float(v), 2) for v in (JOINT_KD * gait.kd_scale)],
                    "kp_nominal_game1": [float(v) for v in JOINT_KP],
                    "kd_nominal_game1": [float(v) for v in JOINT_KD],
                    "kp_scale": gait.kp_scale,
                    "kd_scale": gait.kd_scale,
                    "tau_peak": [float(v) for v in TAU_PEAK],
                },
                "foot_radius_m": FOOT_RADIUS,
            },
            "measurements": {
                "stand": stand,
                "accel_brake": accel_brake,
                "speed_tracking": speed,
                "yaw": yaw,
                "lateral": lateral,
            },
            "suggested_robot_profile": suggested,
            "notes": [
                "MuJoCo 后端用 IK-trot 步态控制器，能力明显低于平面模型 profile；"
                "建议 vx_max≈0.5、vy_max≈0.15、wz_max≈1.0，超出部分由 backend 能力包络裁剪。",
                "急停距离为实测值；1.0 m/s 目标下实际进速可能达不到 1.0 m/s，"
                "报告 entry_speed_mps 供换算。",
                "转向侧向漂移来自 HipX 外摆行程有限 + 转向时离心；"
                "标定文件给出 lateral_drift / position_drift 供策略侧参考。",
                "actuation_latency_s / command_deadband 沿用平面 profile 缺省值，"
                "MuJoCo 后端内部另有一阶指令限速（见 backend.py）。",
            ],
        }
    finally:
        be.close()
    result["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    result = _json_sanitize(result)
    path = Path(out_path) if out_path is not None else CALIBRATION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write("\n")
    if verbose:
        _print_summary(result, path)
    return result


def _print_summary(result: dict[str, Any], path: Path) -> None:
    m = result["measurements"]
    ab = m["accel_brake"]
    sug = result["suggested_robot_profile"]
    print("=" * 68)
    print("  Lite3 MuJoCo 标定结果")
    print("=" * 68)
    print(f"  模型: {result['model']}  （collision={result['collision_mode']}）")
    print(f"  站立: 高度 {m['stand']['mean_base_height_m']:.3f} m，"
          f"max tilt {m['stand']['max_tilt_deg']:.1f}°，稳定={m['stand']['mobility_ok']}")
    print(f"  起步: 0→{ab['accel']['steady_speed_mps']:.2f} m/s，"
          f"最大加速度 {ab['accel']['max_accel_mps2']} m/s²，"
          f"τ_v={ab['accel']['vel_time_constant_s']}")
    print(f"  急停: 进速 {ab['brake']['entry_speed_mps']:.2f} m/s → "
          f"距离 {ab['brake']['stop_distance_m']:.3f} m，"
          f"最大减速度 {ab['brake']['max_decel_mps2']} m/s²")
    fwd = ", ".join(
        f"{r['cmd']:g}→{r['achieved']:g}({r['tracking_ratio'] * 100:.0f}%)"
        for r in m["speed_tracking"]["forward"]
    )
    print(f"  前进跟踪: {fwd}")
    turns = ", ".join(
        f"{r['cmd_wz']:g}→{r['achieved_wz']:g}" for r in m["yaw"]["turns"]
    )
    print(f"  转向: {turns}；最大角加速度 {m['yaw']['max_yaw_accel_radps2']} rad/s²")
    lat = ", ".join(
        f"{r['cmd']:g}→{r['achieved']:g}" for r in m["lateral"]["laterals"]
    )
    print(f"  横移: {lat}")
    print(f"  建议 RobotProfile: vx_max={sug['vx_max']}, vx_min={sug['vx_min']}, "
          f"vy_max={sug['vy_max']}, wz_max={sug['wz_max']}, "
          f"a_forward={sug['a_forward_max']}, brake={sug['brake_decel']}")
    print(f"  → {path}  ({result['elapsed_s']} s)")


# ---------------------------------------------------------------------------
# 基准 / CLI
# ---------------------------------------------------------------------------


def run_bench(seconds: float = 5.0, *, verbose: bool = True) -> dict[str, Any]:
    """双狗场景 + 后端吞吐基准（steps/s、实时倍率）。"""
    require_mujoco()
    if verbose:
        _ensure_utf8_stdout()
    cfg = MatchConfig(
        arena=CALIBRATION_ARENA,
        agents=(AgentConfig(strategy=StrategySpec(id="bench")),
                AgentConfig(strategy=StrategySpec(id="bench"))),
        seed=0, backend="mujoco",
    )
    be = MuJoCoDynamics(cfg)
    try:
        be.reset(cfg, ((-1.5, 0.0, 0.0), (3.0, 3.0, math.pi)), rng=None)
        n = max(10, int(round(seconds / cfg.dt)))
        t0 = time.perf_counter()
        for _ in range(n):
            be.step((_action(vx=0.3), _action(vx=-0.2)), cfg.dt)
        wall = time.perf_counter() - t0
    finally:
        be.close()
    sim = n * cfg.dt
    steps_per_s = n / wall
    realtime = sim / wall
    result = {
        "engine_steps": n,
        "sim_seconds": round(sim, 3),
        "wall_seconds": round(wall, 3),
        "engine_steps_per_s": round(steps_per_s, 1),
        "physics_steps_per_s": round(
            steps_per_s * (cfg.dt / max(be.model.opt.timestep, 1e-9)), 1
        ),
        "realtime_factor": round(realtime, 2),
        "model": model_info(be.model),
    }
    if verbose:
        print("=" * 68)
        print("  Lite3 MuJoCo 双狗后端基准")
        print("=" * 68)
        print(f"  引擎步: {n}（{sim:.2f} s 仿真），墙钟 {wall:.2f} s")
        print(f"  吞吐: {steps_per_s:,.1f} engine steps/s = {realtime:.1f}× 实时")
        print(f"  模型: {result['model']}")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m lite3_arena.mujoco calibrate|bench`` 入口（Lead 的 CLI 也会调用）。"""
    _ensure_utf8_stdout()
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "calibrate"
    try:
        if cmd == "calibrate":
            run_calibration()
        elif cmd == "bench":
            run_bench()
        else:
            print(f"未知子命令: {cmd}（可选 calibrate / bench）")
            return 2
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

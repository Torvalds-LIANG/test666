"""离屏渲染可行性验证（P2）：``mujoco.GLContext`` + ``mujoco.Renderer``。

结论（Windows 11 + 本机 NVIDIA/GLFW，MuJoCo 4.0.1）：**可行**。
不需要可见窗口：先 ``mujoco.GLContext(w,h).make_current()`` 建立隐藏 GL 上下文，
再创建 ``mujoco.Renderer(model, h, w)``，``renderer.render()`` 返回 ``(h, w, 3)``
``uint8`` RGB 帧；640×480 实测 ≈400 fps（远高于 15 fps 要求）。帧可保存为
PNG/JPEG（Pillow 可选；无 Pillow 时退化为只返回数组）。

本模块提供两类能力：

1. :func:`smoke_test` —— 离屏渲染可行性验证（保存证据帧 + report JSON）；
2. :func:`run_render` —— **3D 物理对局展示渲染**：用 MuJoCo 真物理 + IK-trot
   步态驱动两只 Lite3 做脚本化对局（相向行走→错身→绕圈→急停），逐帧离屏渲染
   导出 ``showcase.gif``（≤8 MB）与关键帧 PNG / ``render_meta.json``。

用法::

    python -m lite3_arena.mujoco render              # 3D 展示 GIF（默认 8 s / 960×540 / 20 fps）
    python -m lite3_arena.mujoco render --smoke      # 离屏渲染冒烟测试 + 证据帧
    python -m lite3_arena.mujoco.render run_render() # 函数方式（Lead CLI 的 mujoco render action）
"""

from __future__ import annotations

import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import mujoco  # type: ignore

    HAVE_MUJOCO = True
    MUJOCO_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover
    mujoco = None  # type: ignore
    HAVE_MUJOCO = False
    MUJOCO_ERROR = f"{type(_exc).__name__}: {_exc}"

from ..core.types import (
    Action,
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    StrategySpec,
)
from .backend import MuJoCoDynamics
from .controller import Q_NOMINAL_12
from .scene import PROJECT_ROOT, build_two_dog_model, dog_model_maps, require_mujoco

DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "mujoco_render"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480


def _make_scene(arena: ArenaSpec | None = None) -> tuple[Any, Any]:
    model = build_two_dog_model(arena)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def _settle(model: Any, data: Any, seconds: float = 0.6) -> None:
    """在无控制器的 keyframe 上做一次简单 PD 站立，让画面接近对局姿态。"""
    maps = dog_model_maps(model)
    q_nominal = np.asarray(Q_NOMINAL_12)
    for _ in range(int(seconds / model.opt.timestep)):
        tau = np.zeros(model.nu)
        for dog, dm in enumerate(maps):
            q = np.asarray(data.qpos[list(dm.joint_qpos_addr)])
            qd = np.asarray(data.qvel[list(dm.joint_dof_addr)])
            kp = np.array([35.0, 45.0, 60.0] * 4)
            kd = np.array([1.0, 1.5, 2.0] * 4)
            tau[list(dm.actuator_ids)] = np.clip(kp * (q_nominal - q) - kd * qd,
                                                  -np.array([24.0, 24.0, 36.0] * 4),
                                                  np.array([24.0, 24.0, 36.0] * 4))
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)


def _save_frame(frame: np.ndarray, path: Path) -> bool:
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover - Pillow 缺失
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)
    return True


def render_frame(
    model: Any,
    data: Any,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    camera: str | None = "arena_camera",
    ctx: Any = None,
) -> tuple[np.ndarray, Any]:
    """渲染一帧；返回 (RGB uint8 数组, GLContext)。调用方负责 ``close``/``free``。"""
    require_mujoco()
    owns_ctx = ctx is None
    if owns_ctx:
        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
    renderer = mujoco.Renderer(model, height, width)
    try:
        if camera is not None:
            try:
                renderer.update_scene(data, camera)
            except Exception:  # pragma: no cover - 相机名不存在时退回自由相机
                renderer.update_scene(data)
        else:
            renderer.update_scene(data)
        frame = renderer.render()
    finally:
        renderer.close()
    if owns_ctx:
        ctx.free()
        ctx = None
    return frame, ctx


def smoke_test(
    out_dir: str | Path | None = None,
    *,
    n_frames: int = 30,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    arena: ArenaSpec | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """离屏渲染冒烟：渲染若干帧、保存证据 PNG/JPEG、记录 fps 与结论。"""
    require_mujoco()
    if verbose:
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover
            pass
    out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "ok": False,
        "method": "mujoco.GLContext + mujoco.Renderer（隐藏 GL 上下文，无需可见窗口）",
        "width": width,
        "height": height,
        "fps": None,
        "frames": [],
        "summary_png": None,
        "report_json": None,
        "error": None,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "note": "Web v1 仍用 2D 俯视渲染；本结论仅用于离线截图/可行性证据。",
        "fallback": "若离屏渲染不可用：本地 `python -m lite3_arena mujoco view` "
                    "用 mujoco.viewer.launch_passive 打开交互 3D 窗口。",
    }
    model = data = None
    ctx = None
    try:
        model, data = _make_scene(arena)
        _settle(model, data, 0.5)
        t0 = time.perf_counter()
        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
        renderer = mujoco.Renderer(model, height, width)
        try:
            cam_name = "arena_camera"
            try:
                renderer.update_scene(data, cam_name)
            except Exception:
                renderer.update_scene(data)
            frame = renderer.render()
            t_first = time.perf_counter() - t0
            if not (isinstance(frame, np.ndarray) and frame.shape == (height, width, 3)):
                raise RuntimeError(f"渲染返回了异常帧: {getattr(frame, 'shape', None)}")
            if int(frame.max()) == 0 and int(frame.min()) == 0:
                raise RuntimeError("渲染帧全黑（GL 上下文可能不可用）")
            t1 = time.perf_counter()
            frames = []
            for _ in range(max(1, n_frames)):
                renderer.update_scene(data, cam_name)
                frames.append(renderer.render())
            dt = time.perf_counter() - t1
        finally:
            renderer.close()
        # 保存证据：首帧 PNG + 末帧 JPEG + 拼图
        first_png = out / "frame_first.png"
        last_jpg = out / "frame_last.jpg"
        saved_png = _save_frame(frames[0], first_png)
        saved_jpg = _save_frame(frames[-1], last_jpg)
        if saved_png:
            result["frames"].append(str(first_png))
        if saved_jpg:
            result["frames"].append(str(last_jpg))
        # 4 帧拼图（时间序列证据）
        try:
            from PIL import Image  # type: ignore

            picks = [frames[i * len(frames) // 4] for i in range(4)]
            grid = Image.new("RGB", (width * 2, height * 2))
            for idx, img in enumerate(picks):
                grid.paste(Image.fromarray(img), ((idx % 2) * width, (idx // 2) * height))
            grid_path = out / "frames_grid.png"
            grid.save(grid_path)
            result["summary_png"] = str(grid_path)
            result["frames"].append(str(grid_path))
        except Exception:  # pragma: no cover - Pillow 缺失
            pass
        result["first_frame_seconds"] = round(t_first, 3)
        result["render_seconds"] = round(dt, 3)
        result["fps"] = round(len(frames) / max(dt, 1e-9), 1)
        result["rgb_stats"] = {
            "shape": list(frames[0].shape),
            "dtype": str(frames[0].dtype),
            "min": int(frames[0].min()),
            "max": int(frames[0].max()),
            "mean": round(float(frames[0].mean()), 2),
        }
        result["ok"] = True
    except Exception as exc:  # pragma: no cover - 依赖 GL 环境
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if ctx is not None:
            try:
                ctx.free()
            except Exception:
                pass
    report = out / "render_report.json"
    try:
        with open(report, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        result["report_json"] = str(report)
    except Exception:  # pragma: no cover
        pass
    if verbose:
        if result["ok"]:
            print("[render] 离屏渲染可行 ✅")
            print(f"  方法: {result['method']}")
            print(f"  分辨率 {width}×{height}，{result['fps']} fps，"
                  f"首帧 {result['first_frame_seconds']} s")
            print(f"  证据: {result['frames']}")
        else:
            print("[render] 离屏渲染不可用 ❌")
            print(f"  错误: {result['error']}")
            print(f"  替代方案: {result['fallback']}")
        print(f"  报告: {result['report_json'] or report}")
    return result


# ---------------------------------------------------------------------------
# 3D 物理对局展示渲染（showcase GIF）
# ---------------------------------------------------------------------------

#: 展示场（4m 略小、5m 便于绕圈；与对局场地解耦，纯展示用）
SHOWCASE_ARENA = ArenaSpec(
    id="mujoco_showcase_5m",
    name="MuJoCo 3D 展示场 5m",
    polygon=((-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)),
    description="3D 展示渲染专用场地（不对应正式对局规则）",
    tags=("render",),
)
#: 两狗初始位姿：相向而立，错开 1.8 m 侧向间距避免错身时接触
SHOWCASE_START_POSES: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-1.5, -0.9, 0.0),
    (1.5, 0.9, math.pi),
)
SHOWCASE_WIDTH = 960
SHOWCASE_HEIGHT = 540
SHOWCASE_FPS = 20
SHOWCASE_SECONDS = 8.0
SHOWCASE_MAX_GIF_BYTES = 8 * 1024 * 1024
EVIDENCE_DIR = PROJECT_ROOT / "assets" / "lite3_mjcf" / "evidence"

#: 脚本化对局阶段（秒）：相向行走 → 错身 → 各自绕圈 → 反向绕半圈 → 急停站立
SHOWCASE_SCRIPT: tuple[tuple[float, tuple[float, float, float], tuple[float, float, float]], ...] = (
    (0.5, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),                       # 0.0~0.5 站立预备
    (4.2, (0.45, 0.0, 0.0), (0.45, 0.0, 0.0)),                     # 0.5~4.2 相向行走并错身
    (4.6, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),                       # 4.2~4.6 短暂站立（交换节奏）
    (7.0, (0.40, 0.0, 0.80), (0.40, 0.0, -0.80)),                  # 4.6~7.0 各自反向绕圈
    (7.6, (0.30, 0.0, -0.60), (0.30, 0.0, 0.60)),                  # 7.0~7.6 反向绕半圈
    (1e9, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),                       # 7.6~结束 急停站立
)


def _showcase_commands(t: float) -> tuple[Action, Action]:
    """展示脚本在 ``t`` 时刻两只狗的速度指令 (vx, vy, wz)。"""
    for t_end, cmd_a, cmd_b in SHOWCASE_SCRIPT:
        if t < t_end:
            return Action(*cmd_a), Action(*cmd_b)
    return Action(), Action()


def _tint_background(frame: np.ndarray) -> np.ndarray:
    """MuJoCo 无 skybox 时远处背景是黑色；替换为深蓝灰竖向渐变，提升观感。"""
    out = np.array(frame, dtype=np.uint8, copy=True)
    dark = out.max(axis=2) <= 6
    if not bool(dark.any()):
        return out
    h = out.shape[0]
    ramp = np.linspace(30.0, 64.0, h)[:, None]
    sky = np.empty_like(out)
    sky[..., 0] = np.clip(ramp * 0.50, 0, 255).astype(np.uint8)
    sky[..., 1] = np.clip(ramp * 0.58, 0, 255).astype(np.uint8)
    sky[..., 2] = np.clip(ramp * 0.82, 0, 255).astype(np.uint8)
    out[dark] = sky[dark]
    return out


def _caption_frame(frame: np.ndarray, text: str) -> np.ndarray:
    """在左下角加英文小标题（避开中文字体问题；无 Pillow 时原样返回）。"""
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception:  # pragma: no cover - Pillow 缺失
        return frame
    img = Image.fromarray(frame).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    try:
        font = ImageFont.load_default(size=max(13, int(frame.shape[1] * 0.021)))
    except Exception:  # pragma: no cover - 旧 Pillow 无 size 参数
        font = ImageFont.load_default()
    pad = max(8, int(frame.shape[1] * 0.012))
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:  # pragma: no cover
        tw, th = len(text) * 8, 14
    x = pad
    y = frame.shape[0] - th - 2 * pad
    try:
        draw.rounded_rectangle([x - 6, y - 5, x + tw + 6, y + th + 5], radius=5,
                               fill=(8, 12, 20, 155))
    except Exception:  # pragma: no cover
        draw.rectangle([x - 6, y - 5, x + tw + 6, y + th + 5], fill=(8, 12, 20, 155))
    draw.text((x, y), text, fill=(235, 238, 246, 240), font=font)
    return np.asarray(img)


def _showcase_camera_pose(
    cam: Any, dogs: Any, look: np.ndarray, frame_index: int, n_frames: int
) -> np.ndarray:
    """逐帧更新自由相机：跟踪两狗中点 + 缓慢环绕 + 依间距动态缩放。"""
    pa = np.array(dogs[0].pos, dtype=np.float64)
    pb = np.array(dogs[1].pos, dtype=np.float64)
    mid = 0.5 * (pa + pb)
    sep = float(np.hypot(*(pa - pb)))
    target = np.array([mid[0], mid[1], 0.22], dtype=np.float64)
    look = 0.82 * look + 0.18 * target
    cam.lookat[:] = look
    # 依两狗间距动态缩放：靠近时拉近（看清关节步态），拉开时退远（看到全场）
    cam.distance = float(np.clip(2.6 + 0.30 * sep, 2.6, 4.2))
    cam.azimuth = 135.0 + 28.0 * math.sin(2.0 * math.pi * frame_index / max(1, n_frames - 1))
    cam.elevation = -27.0
    return look


def _capture_showcase(
    be: MuJoCoDynamics,
    *,
    n_frames: int,
    width: int,
    height: int,
    fps: int,
    caption: str,
    verbose: bool,
) -> dict[str, Any]:
    """逐帧推进 MuJoCo 物理并离屏渲染，返回帧/关键帧/统计信息。"""
    model, data = be.model, be.data
    sim_dt = 0.01
    steps_per_frame = max(1, int(round(1.0 / fps / sim_dt)))
    key_indices = sorted({0, n_frames // 3, (2 * n_frames) // 3})
    key_frames: dict[int, np.ndarray] = {}
    gallery: list[Any] = []          # 量化后的 PIL P 帧（GIF 用）
    frame_stats: list[dict[str, Any]] = []
    look = np.array([0.0, 0.0, 0.20], dtype=np.float64)
    tsim = 0.0
    min_sep = float("inf")
    min_base_z = float("inf")
    max_tilt = 0.0
    contact_steps = 0
    fell = False

    from PIL import Image  # type: ignore

    ctx = mujoco.GLContext(width, height)
    ctx.make_current()
    renderer = mujoco.Renderer(model, height, width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    mujoco.mjv_defaultFreeCamera(model, cam)
    render_wall = 0.0
    sim_wall = 0.0
    try:
        for i in range(n_frames):
            cmd_a, cmd_b = _showcase_commands(tsim)
            t_sim0 = time.perf_counter()
            for _ in range(steps_per_frame):
                be.step((cmd_a, cmd_b), sim_dt)
                tsim += sim_dt
            sim_wall += time.perf_counter() - t_sim0
            dogs = be.dogs
            states = be.base_states()
            pa, pb = dogs[0].pos, dogs[1].pos
            sep = float(math.hypot(pa[0] - pb[0], pa[1] - pb[1]))
            min_sep = min(min_sep, sep)
            for dog, state in zip(dogs, states):
                roll, pitch = _quat_to_rp(state.quat)
                max_tilt = max(max_tilt, math.degrees(abs(roll)), math.degrees(abs(pitch)))
                min_base_z = min(min_base_z, state.base_z)
                fell = fell or not dog.mobility_ok
            if be.contact_pairs():
                contact_steps += 1
            look = _showcase_camera_pose(cam, dogs, look, i, n_frames)
            t_render0 = time.perf_counter()
            renderer.update_scene(data, cam)
            frame = renderer.render()
            render_wall += time.perf_counter() - t_render0
            frame = _tint_background(frame)
            if caption:
                frame = _caption_frame(frame, caption)
            frame_stats.append(
                {"index": i, "t": round(tsim, 3), "mean": round(float(frame.mean()), 2),
                 "std": round(float(frame.std()), 2)}
            )
            if i in key_indices:
                key_frames[i] = frame
            gallery.append(
                Image.fromarray(frame).quantize(
                    colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
                )
            )
            if verbose and (i + 1) % max(1, n_frames // 5) == 0:
                print(f"  [render] frame {i + 1}/{n_frames}  t={tsim:5.2f}s  "
                      f"sep={sep:.2f}m  z={states[0].base_z:.3f}")
    finally:
        renderer.close()
        ctx.free()
    return {
        "keys": key_frames,
        "gallery": gallery,
        "frame_indices": key_indices,
        "stats": {
            "frame_count": len(gallery),
            "render_seconds": round(render_wall, 3),
            "sim_seconds": round(sim_wall, 3),
            "render_fps": round(len(gallery) / max(render_wall, 1e-9), 1),
            "sim_realtime_factor": round(tsim / max(sim_wall, 1e-9), 2),
            "sim_time": round(tsim, 3),
            "min_separation_m": round(min_sep, 3),
            "min_base_z_m": round(min_base_z, 4),
            "max_tilt_deg": round(max_tilt, 2),
            "contact_steps": contact_steps,
            "fell": bool(fell),
            "frames": frame_stats,
        },
    }


def _quat_to_rp(quat: tuple[float, float, float, float]) -> tuple[float, float]:
    """四元数 (w,x,y,z) → (roll, pitch)。"""
    w, x, y, z = quat
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return 0.0, 0.0
    w, x, y, z = w / n, x / n, y / n, z / n
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    return roll, pitch


def _write_showcase_gif(
    gallery: list[Any], path: Path, *, fps: int, max_bytes: int
) -> dict[str, Any]:
    """把量化帧写成 GIF；超过尺寸上限时逐级降色，返回体积/颜色/编码耗时。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    duration = int(round(1000.0 / max(1, fps)))
    attempts: list[dict[str, Any]] = []
    chosen: tuple[int, bytes] | None = None
    current = gallery
    for colors in (256, 192, 128, 96, 64):
        if colors != 256:
            from PIL import Image  # type: ignore

            current = [
                im.convert("RGB").quantize(
                    colors=colors, method=Image.Quantize.MEDIANCUT,
                    dither=Image.Dither.NONE,
                )
                for im in gallery
            ]
        buf = io.BytesIO()
        current[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=current[1:],
            duration=duration,
            loop=0,
            optimize=True,
            disposal=2,
        )
        payload = buf.getvalue()
        attempts.append({"colors": colors, "size_bytes": len(payload)})
        chosen = (colors, payload)
        if len(payload) <= max_bytes:
            break
    assert chosen is not None
    colors, payload = chosen
    path.write_bytes(payload)
    return {
        "path": str(path),
        "size_bytes": len(payload),
        "size_mb": round(len(payload) / 1e6, 2),
        "colors": colors,
        "duration_ms": duration,
        "encode_seconds": round(time.perf_counter() - t0, 3),
        "attempts": attempts,
        "frames": len(gallery),
    }


def run_render(
    out_dir: str | Path | None = None,
    seconds: float = SHOWCASE_SECONDS,
    width: int = SHOWCASE_WIDTH,
    height: int = SHOWCASE_HEIGHT,
    fps: int = SHOWCASE_FPS,
    *,
    verbose: bool = True,
    caption: bool = True,
    evidence: bool = True,
    max_gif_bytes: int = SHOWCASE_MAX_GIF_BYTES,
) -> dict[str, Any]:
    """**3D 物理对局展示渲染**：导出 MuJoCo 真物理双狗对局 GIF + 关键帧。

    两只狗由 IK-trot 步态控制器在 MuJoCo 中真实行走（500 Hz 物理），按脚本执行
    "相向行走 → 错身 → 各自绕圈 → 反向绕半圈 → 急停站立"；逐帧隐藏 GL 上下文
    离屏渲染（`GLContext` + `Renderer`），Pillow 合成 GIF。

    参数
    ----
    out_dir : 输出目录，默认 ``results/mujoco_render/``
    seconds : 时长（s），默认 8；帧数 = seconds × fps（默认 160 > 50）
    width, height : 分辨率，默认 960×540
    fps : GIF 帧率，默认 20
    caption : 是否叠加左下角英文小标题
    evidence : 是否把代表性帧写入 ``assets/lite3_mjcf/evidence/physics_render_frame.png``
    max_gif_bytes : GIF 体积上限（默认 8 MB），超限自动降色

    产物
    ----
    * ``showcase.gif``（≤8 MB，default 160 帧）
    * ``frame_000.png`` / ``frame_053.png`` / ``frame_106.png`` 3 张关键帧
    * ``render_meta.json``（尺寸/fps/帧数/耗时/fps/引擎版本/运动统计）
    * 可选证据帧 ``assets/lite3_mjcf/evidence/physics_render_frame.png``
    """
    require_mujoco()
    if verbose:
        _ensure_utf8_stdout()
    if seconds <= 0 or fps <= 0 or width < 64 or height < 64:
        raise ValueError("run_render 参数非法（seconds/fps/width/height）")
    n_frames = max(2, int(round(seconds * fps)))
    out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    t_total0 = time.perf_counter()
    meta: dict[str, Any] = {
        "schema_version": "lite3arena.mujoco.render_showcase.v1",
        "ok": False,
        "engine": "mujoco",
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "python": sys.version.split()[0],
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "seconds": float(seconds),
        "frames": n_frames,
        "arena": {"id": SHOWCASE_ARENA.id, "polygon": [list(p) for p in SHOWCASE_ARENA.polygon]},
        "start_poses": [list(p) for p in SHOWCASE_START_POSES],
        "script": [
            {"t_end": t_end if t_end < 1e8 else None,
             "a": {"vx": ca[0], "vy": ca[1], "wz": ca[2]},
             "b": {"vx": cb[0], "vy": cb[1], "wz": cb[2]}}
            for t_end, ca, cb in SHOWCASE_SCRIPT
        ],
        "caption": caption,
        "note": "MuJoCo 真物理（500 Hz）+ IK-trot 步态 + 隐藏 GL 上下文离屏渲染；"
                "纯展示用途，不代表正式对局规则/计分。",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    be: MuJoCoDynamics | None = None
    caption_text = "Lite3 x2  |  MuJoCo 4.0.1 real physics @500Hz  |  IK-trot gait"
    try:
        cfg = MatchConfig(
            arena=SHOWCASE_ARENA,
            agents=(AgentConfig(strategy=StrategySpec(id="showcase")),
                    AgentConfig(strategy=StrategySpec(id="showcase"))),
            seed=0,
            backend="mujoco",
            backend_options={"settle_seconds": 0.4},
        )
        be = MuJoCoDynamics(cfg)
        be.reset(cfg, SHOWCASE_START_POSES, rng=None)
        if verbose:
            print("[render] 3D 对局展示渲染：")
            print(f"  场景 {SHOWCASE_ARENA.name}，两只 Lite3（IK-trot 步态），"
                  f"{seconds:g}s / {n_frames} 帧 / {width}×{height} @ {fps} fps")
        capture = _capture_showcase(
            be,
            n_frames=n_frames,
            width=width,
            height=height,
            fps=fps,
            caption=caption_text if caption else "",
            verbose=verbose,
        )
        stats = capture["stats"]
        # 关键帧 PNG
        key_paths: list[str] = []
        for idx in sorted(capture["keys"]):
            kp = out / f"frame_{idx:03d}.png"
            if _save_frame(capture["keys"][idx], kp):
                key_paths.append(str(kp))
        # GIF
        gif_path = out / "showcase.gif"
        gif = _write_showcase_gif(
            capture["gallery"], gif_path, fps=fps, max_bytes=max_gif_bytes
        )
        # 代表性证据帧（取最接近 50% 的关键帧）+ GIF 证据副本（随仓库提交）
        evidence_png = None
        if evidence and capture["keys"]:
            EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
            best_idx = min(capture["keys"], key=lambda k: abs(k - n_frames * 0.5))
            ev_path = EVIDENCE_DIR / "physics_render_frame.png"
            if _save_frame(capture["keys"][best_idx], ev_path):
                evidence_png = str(ev_path)
                meta["evidence_png"] = evidence_png
                meta["evidence_frame_index"] = int(best_idx)
            ev_gif = EVIDENCE_DIR / "showcase.gif"
            try:
                ev_gif.write_bytes(gif_path.read_bytes())
                meta["evidence_gif"] = str(ev_gif)
            except Exception:  # pragma: no cover - 磁盘异常
                pass
        meta.update(
            {
                "ok": True,
                "gif": gif,
                "keyframes": key_paths,
                "stats": stats,
            }
        )
    except Exception as exc:  # pragma: no cover - 依赖 GL 环境
        meta["error"] = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"[render] 3D 展示渲染失败：{meta['error']}")
    finally:
        if be is not None:
            be.close()
        meta["total_elapsed_s"] = round(time.perf_counter() - t_total0, 2)
        try:
            with open(out / "render_meta.json", "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False, indent=2)
            meta["meta_json"] = str(out / "render_meta.json")
        except Exception:  # pragma: no cover
            pass
    if verbose:
        if meta["ok"]:
            gif = meta["gif"]
            stats = meta["stats"]
            print("[render] 3D 展示渲染完成 ✅")
            print(f"  GIF: {gif['path']}  {gif['size_mb']} MB / {gif['frames']} 帧 / "
                  f"{gif['duration_ms']} ms/帧（{gif['colors']} 色）")
            print(f"  关键帧: {meta['keyframes']}")
            print(f"  证据帧: {meta.get('evidence_png')}")
            print(f"  性能: 渲染 {stats['render_fps']} fps，物理 {stats['sim_realtime_factor']}× 实时，"
                  f"总耗时 {meta['total_elapsed_s']} s")
            print(f"  统计: 最小间距 {stats['min_separation_m']} m，最大倾角 "
                  f"{stats['max_tilt_deg']}°，摔倒={stats['fell']}，接触步数 {stats['contact_steps']}")
            print(f"  元数据: {meta.get('meta_json')}")
        else:
            print(f"[render] 3D 展示渲染失败 ❌ {meta.get('error')}")
    return meta


def _ensure_utf8_stdout() -> None:
    """Windows 控制台默认 GBK，中文输出会 UnicodeEncodeError —— 切 UTF-8。"""
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover
        pass


def main(argv: list[str] | None = None) -> int:
    """命令行入口：默认导出 3D 展示 GIF；``--smoke`` 做离屏渲染冒烟测试。"""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m lite3_arena.mujoco render",
        description="MuJoCo 3D 物理对局展示渲染（默认）或离屏渲染可行性冒烟测试（--smoke）",
    )
    parser.add_argument("--smoke", action="store_true", help="只做离屏渲染冒烟测试")
    parser.add_argument("--out", default=None, help="输出目录（默认 results/mujoco_render）")
    parser.add_argument("--seconds", type=float, default=SHOWCASE_SECONDS)
    parser.add_argument("--width", type=int, default=SHOWCASE_WIDTH)
    parser.add_argument("--height", type=int, default=SHOWCASE_HEIGHT)
    parser.add_argument("--fps", type=int, default=SHOWCASE_FPS)
    parser.add_argument("--no-caption", action="store_true", help="不叠加角标文字")
    parser.add_argument("--no-evidence", action="store_true", help="不写 assets 证据帧")
    args = parser.parse_args(argv)
    try:
        if args.smoke:
            res = smoke_test(verbose=True)
            return 0 if res.get("ok") else 1
        meta = run_render(
            args.out,
            seconds=args.seconds,
            width=args.width,
            height=args.height,
            fps=args.fps,
            verbose=True,
            caption=not args.no_caption,
            evidence=not args.no_evidence,
        )
        return 0 if meta.get("ok") else 1
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

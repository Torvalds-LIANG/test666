"""预设档案：机器人 / 感知 / 规则 / 出生点（DESIGN §11.5.3、附录 B）。

本模块只做"数据 + 解析"，不依赖引擎其它实现，Web/CLI/分析层都可安全导入。

约定
----
- ``get_robot`` / ``get_sensor`` / ``get_rules`` / ``get_spawn`` 一律返回
  **深拷贝**：调用方可以随意修改 ``rules.rounds`` 等字段而不会污染全局预设。
- 也接受完整的 dict（``RobotProfile.from_dict`` 风格）或同类型实例，
  便于 CLI/Web 直接透传用户配置。
- ``presets_meta()`` 返回 ``{"robots": [...], "sensors": [...], "rules": [...], "spawns": [...]}``，
  每项含 ``id`` / ``name`` / ``description`` / ``data``（完整可 JSON 化配置）。

标定依据
--------
默认档案的数值来自本机 Game1 官方资料调研（``docs/recon/01_lite3_assets.md``）
与 Lite3 官方 SDK/手册，逐项来源与假设见 ``docs/物理模型与场地说明.md`` §2：

- 真机实测只有 0.2 / 0.3 m/s 两档速度；UDP 速度指令上限 前后 1.0 m/s、
  横移 0.5 m/s、偏航 1.5 rad/s；指令 ≥20 Hz、250 ms 断流自动停。
- 加速度建议 3~5 m/s²（本档案取 4.0）；急停距离 ~0.04~0.05 m，
  叠加通信/执行延迟后总停止距离 ~0.07~0.09 m ⇒ ``brake_decel≈5.0``、
  ``vel_tau≈0.12``、``yaw_tau≈0.10``、``actuation_latency_s≈0.05``。
- 躯干 0.55×0.22×0.13 m，站立外廓 0.61×0.37 m：胶囊取 0.61×0.37（含腿），
  任何部位接触即 fault 判负，更符合"不撞到对方"的规则意图。
- 深度相机 D435i 水平 FOV 约 87°（外部规格；官方手册未给），
  realistic 取略宽松的 120°，harsh 取 90°。
"""
from __future__ import annotations

import copy
from typing import Any, TypeVar

from lite3_arena.core.types import (
    RobotProfile,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
    to_dict,
)

__all__ = [
    "ROBOT_PRESETS",
    "SENSOR_PRESETS",
    "RULES_PRESETS",
    "SPAWN_PRESETS",
    "DEFAULT_ROBOT",
    "DEFAULT_SENSOR",
    "DEFAULT_RULES",
    "DEFAULT_SPAWN",
    "get_robot",
    "get_sensor",
    "get_rules",
    "get_spawn",
    "presets_meta",
    "reset_presets",
]

DEFAULT_ROBOT = "lite3_factory"
DEFAULT_SENSOR = "realistic"
DEFAULT_RULES = "official_corrected"
DEFAULT_SPAWN = "symmetric"


# ---------------------------------------------------------------------------
# 机器人档案
# ---------------------------------------------------------------------------



def _robot_lite3_factory() -> RobotProfile:
    """原厂步态档案（Game2 备赛推荐）：官方 SDK 速度指令上限 + 保守响应估计。

    比赛机器狗的移动由**原厂步态**执行（低/中/高速挡），上层策略只输出速度指令；
    本档案对应"原厂步态 + SDK 速度指令"的真实使用方式：
      * 0x0140 前后 [-1.0, +1.0] m/s、0x0145 横移 [-0.5, +0.5] m/s、0x0141 偏航 [-1.5, +1.5] rad/s；
      * 真机目前只验证过 0.2~0.3 m/s（Game1 记录），加速度/转向响应按保守估计；
      * **不要**用本平台 MuJoCo 内置演示步态的能力来替代本档案：那是我方一次失败的仿真步态尝试，
        只用于 3D 展示，不代表原厂步态。
    真机标定后请按实测修改本档案（见 docs/真机迁移说明.md）。
    """
    return RobotProfile(
        id="lite3_factory",
        name="原厂步态（SDK 速度指令·备赛推荐）",
        mass_kg=12.9,
        body_length_m=0.61,
        body_width_m=0.37,
        vx_max=1.00,
        vx_min=-1.00,
        vy_max=0.50,
        wz_max=1.50,
        a_forward_max=3.0,
        a_backward_max=2.5,
        a_lateral_max=2.5,
        alpha_max=8.0,
        vel_tau=0.15,
        yaw_tau=0.12,
        brake_decel=4.5,
        actuation_latency_s=0.06,
        command_deadband=0.02,
        velocity_noise=0.0,
        description=(
            "原厂步态 + SDK 速度指令的备赛推荐档案：前后 ±1.0 m/s、横移 ±0.5 m/s、偏航 ±1.5 rad/s；"
            "加速度/转向按保守估计（a=3.0/2.5 m/s²、延迟 60 ms）；真机只实测过 0.2~0.3 m/s，"
            "建议再用实机标定。MuJoCo 内置演示步态不代表本档案能力。"
        ),
    )


def _robot_lite3_pro() -> RobotProfile:
    """默认档案：按真机 SDK 上限 + 标定建议设置（见模块 docstring）。"""
    return RobotProfile(
        id="lite3_pro",
        name="Lite3 Pro（标定默认）",
        mass_kg=12.9,
        body_length_m=0.61,
        body_width_m=0.37,
        vx_max=1.00,
        vx_min=-1.00,
        vy_max=0.50,
        wz_max=2.00,
        a_forward_max=4.0,
        a_backward_max=3.5,
        a_lateral_max=3.5,
        alpha_max=10.0,
        vel_tau=0.12,
        yaw_tau=0.10,
        brake_decel=5.0,
        actuation_latency_s=0.05,
        command_deadband=0.015,
        velocity_noise=0.0,
        description=(
            "默认档案（推荐）。vx 前后 1.0 m/s、横移 0.5 m/s、wz 2.0 rad/s；"
            "a=4.0 m/s²、brake=5.0 m/s²、执行延迟 50 ms、死区 0.015 m/s。"
            "体长/体宽取站立外廓 0.61×0.37 m（含腿）做胶囊。"
        ),
    )


def _robot_lite3_sdk() -> RobotProfile:
    """严格按 Lite3 SDK/UDP 速度指令上限设置（不含经验放大）。"""
    return RobotProfile(
        id="lite3_sdk",
        name="Lite3 SDK 上限（保守）",
        mass_kg=12.9,
        body_length_m=0.61,
        body_width_m=0.37,
        vx_max=1.00,
        vx_min=-1.00,
        vy_max=0.50,
        wz_max=1.50,
        a_forward_max=3.5,
        a_backward_max=3.0,
        a_lateral_max=3.0,
        alpha_max=9.0,
        vel_tau=0.12,
        yaw_tau=0.10,
        brake_decel=5.0,
        actuation_latency_s=0.05,
        command_deadband=0.015,
        velocity_noise=0.0,
        description=(
            "严格对应 SDK/UDP 速度指令上限：前后 1.0 m/s、横移 0.5 m/s、偏航 1.5 rad/s；"
            "用于验证策略在官方限幅下是否仍能完成对局。"
        ),
    )


def _robot_lite3_fast() -> RobotProfile:
    """激进实验档案：比真机上限更快，用于敏感性实验（不是真实能力）。"""
    return RobotProfile(
        id="lite3_fast",
        name="Lite3 Fast（激进实验）",
        mass_kg=12.9,
        body_length_m=0.61,
        body_width_m=0.37,
        vx_max=1.50,
        vx_min=-1.20,
        vy_max=0.60,
        wz_max=2.60,
        a_forward_max=5.0,
        a_backward_max=4.5,
        a_lateral_max=4.0,
        alpha_max=12.0,
        vel_tau=0.10,
        yaw_tau=0.08,
        brake_decel=6.5,
        actuation_latency_s=0.04,
        command_deadband=0.010,
        velocity_noise=0.0,
        description="激进实验档：vx_max=1.5、a_forward=5.0、wz_max=2.6（非真机能力，仅做对照）。",
    )


def _robot_lite3_slow() -> RobotProfile:
    """复现真机实测条件（0.3 m/s 档）的慢速对照档案。"""
    return RobotProfile(
        id="lite3_slow",
        name="Lite3 Slow（实测 0.3 m/s 对照）",
        mass_kg=12.9,
        body_length_m=0.61,
        body_width_m=0.37,
        vx_max=0.30,
        vx_min=-0.30,
        vy_max=0.20,
        wz_max=1.50,
        a_forward_max=2.0,
        a_backward_max=2.0,
        a_lateral_max=2.0,
        alpha_max=6.0,
        vel_tau=0.18,
        yaw_tau=0.12,
        brake_decel=3.0,
        actuation_latency_s=0.05,
        command_deadband=0.015,
        velocity_noise=0.0,
        description="复现实测条件（真机只验证过 0.2/0.3 m/s 两档），作为慢速对照组。",
    )


def _robot_lite3_ideal() -> RobotProfile:
    """理想执行器：无延迟、无死区、无惯性（与 ideal 感知配套做控制对照）。"""
    return RobotProfile(
        id="lite3_ideal",
        name="Lite3 Ideal（理想执行器）",
        mass_kg=12.9,
        body_length_m=0.61,
        body_width_m=0.37,
        vx_max=1.20,
        vx_min=-1.20,
        vy_max=0.60,
        wz_max=2.60,
        a_forward_max=100.0,
        a_backward_max=100.0,
        a_lateral_max=100.0,
        alpha_max=200.0,
        vel_tau=0.01,
        yaw_tau=0.01,
        brake_decel=100.0,
        actuation_latency_s=0.0,
        command_deadband=0.0,
        velocity_noise=0.0,
        description="理想执行器（无延迟/死区/惯性），配合 ideal 感知做控制算法对照实验。",
    )


# ---------------------------------------------------------------------------
# 感知档案
# ---------------------------------------------------------------------------


def _sensor_ideal() -> SensorProfile:
    return SensorProfile(
        id="ideal",
        name="理想感知（调试用）",
        fov_deg=360.0,
        range_m=50.0,
        detect_hz=100.0,
        detect_latency_s=0.0,
        pos_noise_std=0.0,
        vel_noise_std=0.0,
        heading_noise_std_deg=0.0,
        lost_after_s=1_000_000.0,
        odom_drift_mps=0.0,
        gyro_bias_dps=0.0,
        self_pos_noise_std=0.0,
        self_vel_noise_std=0.0,
        self_heading_noise_std_deg=0.0,
        exact_arena=True,
        description=(
            "无噪声、无延迟、360° 视野、50 m 量程、无漂移；用于算法调试与对照实验。"
            "注意：若要连执行延迟一起消除，请配套使用机器人档案 lite3_ideal。"
        ),
    )


def _sensor_realistic() -> SensorProfile:
    return SensorProfile(
        id="realistic",
        name="真实感知（默认）",
        fov_deg=120.0,
        range_m=4.0,
        detect_hz=20.0,
        detect_latency_s=0.10,
        pos_noise_std=0.06,
        vel_noise_std=0.10,
        heading_noise_std_deg=6.0,
        lost_after_s=2.0,
        odom_drift_mps=0.04,
        gyro_bias_dps=0.5,
        self_pos_noise_std=0.01,
        self_vel_noise_std=0.02,
        self_heading_noise_std_deg=0.3,
        exact_arena=True,
        description=(
            "前向相机 FOV 120°/量程 4 m/20 Hz 更新/100 ms 延迟；位置噪声 6 cm；"
            "里程计漂移 0.04 m/√s，陀螺零偏 0.5°/s。'卡 bug'玩法主档。"
        ),
    )


def _sensor_harsh() -> SensorProfile:
    return SensorProfile(
        id="harsh",
        name="恶劣感知（困难）",
        fov_deg=90.0,
        range_m=2.5,
        detect_hz=15.0,
        detect_latency_s=0.18,
        pos_noise_std=0.12,
        vel_noise_std=0.20,
        heading_noise_std_deg=12.0,
        lost_after_s=2.0,
        odom_drift_mps=0.06,
        gyro_bias_dps=1.5,
        self_pos_noise_std=0.02,
        self_vel_noise_std=0.04,
        self_heading_noise_std_deg=0.6,
        exact_arena=True,
        description=(
            "FOV 90°、量程 2.5 m、延迟 180 ms、位置噪声 12 cm、漂移 0.06 m/√s、"
            "陀螺零偏 1.5°/s。注意：执行延迟由机器人档案的 actuation_latency_s 决定。"
        ),
    )


# ---------------------------------------------------------------------------
# 规则档案
# ---------------------------------------------------------------------------


def _rules_official_corrected() -> RulesConfig:
    return RulesConfig(
        contact_mode="fault",
        boundary_mode="body",
        boundary_margin_m=0.0,
        round_seconds=45.0,
        rounds=3,
        inter_round_seconds=1.0,
        timeout_outcome="draw",
        sudden_death=False,
        max_match_seconds=240.0,
        push_collision_speed_mps=0.8,
        description="更正后的正式规则：碰撞判 0:0、身体压线即出界、3 回合×45 s、超时平局。",
    )


def _rules_experiment_push() -> RulesConfig:
    return RulesConfig(
        contact_mode="push",
        boundary_mode="body",
        boundary_margin_m=0.0,
        round_seconds=45.0,
        rounds=3,
        inter_round_seconds=1.0,
        timeout_outcome="draw",
        sudden_death=False,
        max_match_seconds=240.0,
        push_collision_speed_mps=0.8,
        description=(
            "实验规则：允许物理推挤（接触不终止回合），"
            "高速对撞（法向相对速度 >0.8 m/s）仍判碰撞（双方 0 分）。"
        ),
    )


def _rules_quick_test() -> RulesConfig:
    return RulesConfig(
        contact_mode="fault",
        boundary_mode="body",
        boundary_margin_m=0.0,
        round_seconds=8.0,
        rounds=1,
        inter_round_seconds=0.2,
        timeout_outcome="draw",
        sudden_death=False,
        max_match_seconds=30.0,
        push_collision_speed_mps=0.8,
        description="快速自检/演示用：1 回合×8 s，用于冒烟测试与性能基准。",
    )


# ---------------------------------------------------------------------------
# 出生点档案
# ---------------------------------------------------------------------------


def _spawn_symmetric() -> SpawnConfig:
    return SpawnConfig(
        mode="symmetric",
        separation_m=1.6,
        jitter_pos_m=0.15,
        jitter_heading_deg=8.0,
        min_boundary_clearance_m=0.45,
    )


def _spawn_random() -> SpawnConfig:
    return SpawnConfig(
        mode="random",
        separation_m=1.6,
        jitter_pos_m=0.0,
        jitter_heading_deg=180.0,
        min_boundary_clearance_m=0.45,
    )


def _spawn_fixed() -> SpawnConfig:
    return SpawnConfig(
        mode="fixed",
        separation_m=1.6,
        jitter_pos_m=0.0,
        jitter_heading_deg=0.0,
        min_boundary_clearance_m=0.45,
        fixed=((-0.8, 0.0, 0.0), (0.8, 0.0, 3.141592653589793)),
    )


def _spawn_near_edge() -> SpawnConfig:
    return SpawnConfig(
        mode="near_edge",
        separation_m=1.6,
        jitter_pos_m=0.1,
        jitter_heading_deg=8.0,
        min_boundary_clearance_m=0.35,
    )


# ---------------------------------------------------------------------------
# 预设表（key = id / mode，与属性一致；顺序元组保证 UI 展示顺序稳定）
# ---------------------------------------------------------------------------

ROBOT_PRESETS: dict[str, RobotProfile] = {
    r.id: r
    for r in (
        _robot_lite3_factory(),
        _robot_lite3_pro(),
        _robot_lite3_sdk(),
        _robot_lite3_fast(),
        _robot_lite3_slow(),
        _robot_lite3_ideal(),
    )
}

SENSOR_PRESETS: dict[str, SensorProfile] = {
    s.id: s for s in (_sensor_ideal(), _sensor_realistic(), _sensor_harsh())
}

RULES_PRESETS: dict[str, RulesConfig] = {
    "official_corrected": _rules_official_corrected(),
    "experiment_push": _rules_experiment_push(),
    "quick_test": _rules_quick_test(),
}

SPAWN_PRESETS: dict[str, SpawnConfig] = {
    "symmetric": _spawn_symmetric(),
    "random": _spawn_random(),
    "fixed": _spawn_fixed(),
    "near_edge": _spawn_near_edge(),
}

ROBOT_ORDER = ("lite3_factory", "lite3_pro", "lite3_sdk", "lite3_fast", "lite3_slow", "lite3_ideal")
SENSOR_ORDER = ("ideal", "realistic", "harsh")
RULES_ORDER = ("official_corrected", "experiment_push", "quick_test")
SPAWN_ORDER = ("symmetric", "random", "fixed", "near_edge")


# ---------------------------------------------------------------------------
# 解析（返回深拷贝）
# ---------------------------------------------------------------------------

_T = TypeVar("_T")


def _deepcopy(obj: _T) -> _T:
    return copy.deepcopy(obj)


def _lookup(mapping: dict[str, _T], key: str, kind: str) -> _T:
    try:
        return mapping[key]
    except KeyError:
        avail = ", ".join(sorted(mapping)) or "<none>"
        raise KeyError(f"未知{kind}预设 {key!r}；可用：{avail}") from None


def get_robot(name_or_dict: str | dict[str, Any] | RobotProfile) -> RobotProfile:
    """按预设名 / dict / 实例获取机器人档案（返回深拷贝）。"""
    if isinstance(name_or_dict, RobotProfile):
        return _deepcopy(name_or_dict)
    if isinstance(name_or_dict, str):
        return _deepcopy(_lookup(ROBOT_PRESETS, name_or_dict, "机器人"))
    if isinstance(name_or_dict, dict):
        return RobotProfile.from_dict(name_or_dict)
    raise TypeError(f"get_robot 不支持的类型 {type(name_or_dict).__name__}")


def get_sensor(name_or_dict: str | dict[str, Any] | SensorProfile) -> SensorProfile:
    """按预设名 / dict / 实例获取感知档案（返回深拷贝）。"""
    if isinstance(name_or_dict, SensorProfile):
        return _deepcopy(name_or_dict)
    if isinstance(name_or_dict, str):
        return _deepcopy(_lookup(SENSOR_PRESETS, name_or_dict, "感知"))
    if isinstance(name_or_dict, dict):
        return SensorProfile.from_dict(name_or_dict)
    raise TypeError(f"get_sensor 不支持的类型 {type(name_or_dict).__name__}")


def get_rules(name_or_dict: str | dict[str, Any] | RulesConfig) -> RulesConfig:
    """按预设名 / dict / 实例获取规则（返回深拷贝；可直接改 rounds 等字段）。"""
    if isinstance(name_or_dict, RulesConfig):
        return _deepcopy(name_or_dict)
    if isinstance(name_or_dict, str):
        return _deepcopy(_lookup(RULES_PRESETS, name_or_dict, "规则"))
    if isinstance(name_or_dict, dict):
        return RulesConfig.from_dict(name_or_dict)
    raise TypeError(f"get_rules 不支持的类型 {type(name_or_dict).__name__}")


def get_spawn(name_or_dict: str | dict[str, Any] | SpawnConfig) -> SpawnConfig:
    """按预设名 / dict / 实例获取出生点配置（返回深拷贝）。"""
    if isinstance(name_or_dict, SpawnConfig):
        return _deepcopy(name_or_dict)
    if isinstance(name_or_dict, str):
        return _deepcopy(_lookup(SPAWN_PRESETS, name_or_dict, "出生点"))
    if isinstance(name_or_dict, dict):
        return SpawnConfig.from_dict(name_or_dict)
    raise TypeError(f"get_spawn 不支持的类型 {type(name_or_dict).__name__}")


# ---------------------------------------------------------------------------
# 元数据
# ---------------------------------------------------------------------------


#: RulesConfig / SpawnConfig 契约里没有 id 字段，元数据用稳定中文名兜底。
_RULES_DISPLAY: dict[str, str] = {
    "official_corrected": "正式规则（更正版）",
    "experiment_push": "实验规则（允许推挤）",
    "quick_test": "快速自检（1 回合×8 s）",
}
_SPAWN_DISPLAY: dict[str, str] = {
    "symmetric": "对称出生",
    "random": "随机出生",
    "fixed": "固定出生点",
    "near_edge": "近边界出生（缺陷搜索）",
}


def _entry(key: str, obj: Any, fallback_name: str = "") -> dict[str, Any]:
    """构造单条预设元数据；``key`` 显式传入（Rules/Spawn 无 id 属性）。"""
    name = getattr(obj, "name", "") or fallback_name or key
    return {
        "id": key,
        "name": name,
        "description": getattr(obj, "description", ""),
        "data": to_dict(obj),
    }


def presets_meta() -> dict[str, list[dict[str, Any]]]:
    """给 ``/api/meta`` 用的预设清单（每项含 id/name/description/data 深拷贝）。"""
    return {
        "robots": [_entry(k, ROBOT_PRESETS[k]) for k in ROBOT_ORDER],
        "sensors": [_entry(k, SENSOR_PRESETS[k]) for k in SENSOR_ORDER],
        "rules": [_entry(k, RULES_PRESETS[k], _RULES_DISPLAY.get(k, k)) for k in RULES_ORDER],
        "spawns": [_entry(k, SPAWN_PRESETS[k], _SPAWN_DISPLAY.get(k, k)) for k in SPAWN_ORDER],
    }


def reset_presets() -> None:
    """把全局预设恢复为出厂定义（测试/调试用；正常情况下不需要调用）。"""
    global ROBOT_PRESETS, SENSOR_PRESETS, RULES_PRESETS, SPAWN_PRESETS
    ROBOT_PRESETS = {
        r.id: r
        for r in (
            _robot_lite3_factory(),
            _robot_lite3_pro(),
            _robot_lite3_sdk(),
            _robot_lite3_fast(),
            _robot_lite3_slow(),
            _robot_lite3_ideal(),
        )
    }
    SENSOR_PRESETS = {
        s.id: s for s in (_sensor_ideal(), _sensor_realistic(), _sensor_harsh())
    }
    RULES_PRESETS = {
        "official_corrected": _rules_official_corrected(),
        "experiment_push": _rules_experiment_push(),
        "quick_test": _rules_quick_test(),
    }
    SPAWN_PRESETS = {
        "symmetric": _spawn_symmetric(),
        "random": _spawn_random(),
        "fixed": _spawn_fixed(),
        "near_edge": _spawn_near_edge(),
    }

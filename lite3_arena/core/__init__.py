"""lite3_arena.core —— 核心数据契约与仿真引擎。

``types.py`` 是所有模块共享的数据契约（由 Lead 冻结）；其余模块由 CORE owner 实现：

    geometry.py   多边形/胶囊体几何（纯 Python，无第三方依赖）
    rng.py        确定性随机流（SeedSequence 派生 spawn/sensor/proc/strategy）
    arenas.py     场地预设、几何校验、用户场地读写
    profiles.py   robot / sensor / rules / spawn 预设档案（get_* 返回深拷贝）
    dynamics.py   PlanarDynamics（默认物理后端）+ create_backend 工厂
    sensors.py    感知/延迟/噪声/里程计漂移/对方检测流水线
    rules.py      回合判定与计分（固定优先级：碰撞→移动失效→越界→超时）
    match.py      MatchEngine（编排、策略调用、帧录制、指标、配置加载）
    replay.py     回放 JSON / 自包含 HTML / Pillow GIF 导出

为方便使用，本包按需（PEP 562 ``__getattr__``）从子模块导出常用名字；
``import lite3_arena.core`` 本身不会导入 numpy/Pillow 等重依赖。
"""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    # match
    "MatchEngine",
    "make_engine",
    "load_match_config",
    "match_config_from_dict",
    "sample_initial_poses",
    # dynamics
    "DynamicsBackend",
    "PlanarDynamics",
    "create_backend",
    # sensors
    "DogPerception",
    "PerceptionPipeline",
    # profiles
    "ROBOT_PRESETS",
    "SENSOR_PRESETS",
    "RULES_PRESETS",
    "SPAWN_PRESETS",
    "get_robot",
    "get_sensor",
    "get_rules",
    "get_spawn",
    "presets_meta",
    # arenas
    "ARENA_PRESETS",
    "list_arenas",
    "get_arena",
    "save_arena",
    "delete_arena",
    "default_arena_pool",
    "make_arena",
    "validate_polygon",
    # replay
    "ReplayRecorder",
    "save_replay",
    "save_replay_auto",
    "load_replay",
    "replay_dir",
    "export_replay_html",
    "export_replay_gif",
]

#: 名字 → (子模块, 属性名)；按需导入，避免 `import lite3_arena.core` 触发重依赖。
_LAZY: dict[str, tuple[str, str]] = {
    "MatchEngine": ("lite3_arena.core.match", "MatchEngine"),
    "make_engine": ("lite3_arena.core.match", "make_engine"),
    "load_match_config": ("lite3_arena.core.match", "load_match_config"),
    "match_config_from_dict": ("lite3_arena.core.match", "match_config_from_dict"),
    "sample_initial_poses": ("lite3_arena.core.match", "sample_initial_poses"),
    "DynamicsBackend": ("lite3_arena.core.dynamics", "DynamicsBackend"),
    "PlanarDynamics": ("lite3_arena.core.dynamics", "PlanarDynamics"),
    "create_backend": ("lite3_arena.core.dynamics", "create_backend"),
    "DogPerception": ("lite3_arena.core.sensors", "DogPerception"),
    "PerceptionPipeline": ("lite3_arena.core.sensors", "PerceptionPipeline"),
    "ROBOT_PRESETS": ("lite3_arena.core.profiles", "ROBOT_PRESETS"),
    "SENSOR_PRESETS": ("lite3_arena.core.profiles", "SENSOR_PRESETS"),
    "RULES_PRESETS": ("lite3_arena.core.profiles", "RULES_PRESETS"),
    "SPAWN_PRESETS": ("lite3_arena.core.profiles", "SPAWN_PRESETS"),
    "get_robot": ("lite3_arena.core.profiles", "get_robot"),
    "get_sensor": ("lite3_arena.core.profiles", "get_sensor"),
    "get_rules": ("lite3_arena.core.profiles", "get_rules"),
    "get_spawn": ("lite3_arena.core.profiles", "get_spawn"),
    "presets_meta": ("lite3_arena.core.profiles", "presets_meta"),
    "ARENA_PRESETS": ("lite3_arena.core.arenas", "ARENA_PRESETS"),
    "list_arenas": ("lite3_arena.core.arenas", "list_arenas"),
    "get_arena": ("lite3_arena.core.arenas", "get_arena"),
    "save_arena": ("lite3_arena.core.arenas", "save_arena"),
    "delete_arena": ("lite3_arena.core.arenas", "delete_arena"),
    "default_arena_pool": ("lite3_arena.core.arenas", "default_arena_pool"),
    "make_arena": ("lite3_arena.core.arenas", "make_arena"),
    "validate_polygon": ("lite3_arena.core.arenas", "validate_polygon"),
    "ReplayRecorder": ("lite3_arena.core.replay", "ReplayRecorder"),
    "save_replay": ("lite3_arena.core.replay", "save_replay"),
    "save_replay_auto": ("lite3_arena.core.replay", "save_replay_auto"),
    "load_replay": ("lite3_arena.core.replay", "load_replay"),
    "replay_dir": ("lite3_arena.core.replay", "replay_dir"),
    "export_replay_html": ("lite3_arena.core.replay", "export_replay_html"),
    "export_replay_gif": ("lite3_arena.core.replay", "export_replay_gif"),
}


def __getattr__(name: str) -> Any:
    entry = _LAZY.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(entry[0])
    value = getattr(module, entry[1])
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(list(globals().keys()) + list(_LAZY.keys()))

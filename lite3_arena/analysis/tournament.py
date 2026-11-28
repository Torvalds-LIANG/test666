"""批量锦标赛（DESIGN §11.5.5）。

职责
----
- :class:`TournamentConfig` / :class:`TournamentResult` 数据契约；
- :func:`run_tournament`：全配对 round-robin，每对 ``seeds_per_pair`` 场；
- Windows 下用 ``multiprocessing.get_context("spawn").Pool`` 并行跑真实对局；
- 单场异常隔离（记录到该场的 ``error`` 字段，不中断整体）；
- 进度回调 ``progress(done, total)`` 与取消回调 ``is_cancelled()``；
- 场地 / 感知难度 / 出生点 / 规则按配置轮换；
- 结果结构化（``matches`` / ``ratings`` / ``matrix`` / ``per_strategy`` / ``replay_ids``），
  ``to_dict()`` 可直接 ``json.dumps``，供 CLI 与 Web 使用。

约定
----
- **对局顺序**：策略对 ``(i, j) i<j``；第 ``k`` 场用 :func:`derive_match_seed`
  由 ``(seed_base, i, j, k)`` 稳定派生种子；``k`` 为奇数时交换 A/B 边以抵消
  先手偏差（摘要里 ``swapped=True``）。
- **场地轮换**：``arena_ids`` 为空时用默认场地池；否则按
  ``(pair_index * seeds_per_pair + k) % len(arenas)`` 轮换。
- **感知难度**：默认 ``sensor_rotation="per_strategy"``，即第 ``i`` 个策略固定用
  ``sensors[i % len(sensors)]``（DESIGN 的"每个策略可不同"）；设为
  ``"per_match"`` 时同一场的两只狗都用 ``sensors[match_index % len]``（用于
  感知难度鲁棒性曲线 / 缺陷搜索）。
- **扩展字段**（契约之外、均有默认值，不影响 CLI/Web 调用）：
  ``engine_factory``（``""``=真实 CORE 引擎；``"mock"``=自测假引擎；
  ``"module:func"`` 或 ``"path.py:func"``=自定义引擎工厂）、``backend``、
  ``plugin_dir``、``preload_modules``、``sensor_rotation``。
- **取消语义**：``is_cancelled()`` 返回 True 时停止派发新场次，返回已完成场次的
  部分结果（``TournamentResult.cancelled=True``），不抛异常。

出目录
------
``run_tournament`` 会创建 ``out_dir`` 并写入 ``config.json``（含解析后的场地/
感知/规则/出生点，便于复现）与最终 ``result.json``；``report.html``/
``matches.csv``/``summary.csv`` 由 :func:`lite3_arena.analysis.report.write_report`
生成（CLI 的流程是先 run 再 write_report，这里不重复生成报告）。
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import multiprocessing
import os
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from lite3_arena import PLUGINS_DIR, RESULTS_DIR
from lite3_arena.analysis.strategy_meta import (
    ensure_autonomous,
    enrich_specs,
    spec_extra,
    strategy_meta_map,
)
from lite3_arena.core.types import (
    SCHEMA_MATCH,
    SCHEMA_REPLAY,
    SCHEMA_TOURNAMENT,
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    Replay,
    RobotProfile,
    RoundResult,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
    StrategySpec,
    to_dict,
)
from lite3_arena.core.types import to_dict as _to_plain

from lite3_arena.analysis import metrics as _metrics
from lite3_arena.analysis import ratings as _ratings

logger = logging.getLogger("lite3_arena.analysis.tournament")

__all__ = [
    "TournamentConfig",
    "TournamentResult",
    "run_tournament",
    "tournament_config_from_dict",
    "derive_match_seed",
    "resolve_arena_spec",
    "resolve_rules_config",
    "resolve_sensor_profile",
    "resolve_spawn_config",
    "make_mock_engine",
    "MockMatchEngine",
    "_run_match_task",
    "_execute_tasks",
]

ProgressFn = Callable[[int, int], None]
CancelFn = Callable[[], bool]

#: 自动并行度上限（DESIGN §11.5.5：max_workers=0 -> min(cpu-1, 8)）。
AUTO_WORKERS_CAP = 8

#: worker 进程内状态（spawn 子进程/内联模式共用）。
_WORKER_STATE: dict[str, Any] = {}


# ===========================================================================
# 数据契约
# ===========================================================================
@dataclass
class TournamentConfig:
    """锦标赛配置（DESIGN §11.5.5 契约字段 + 少量可选扩展字段）。"""

    strategies: tuple[StrategySpec, ...]
    arena_ids: tuple[str, ...] = ()          # 空 = 默认场地池轮换
    seeds_per_pair: int = 10
    #: 场地配对方式："rotate"（每场在场地池中轮换，总场次不乘场地数）/
    #: "per_arena"（每对每个种子在每个场地各打一场，总场次 = 对局数×种子×场地数）
    arena_mode: str = "rotate"
    rules: RulesConfig | str = "official_corrected"
    sensors: tuple[SensorProfile | str, ...] = ("realistic",)
    spawn: SpawnConfig | str = "symmetric"
    seed_base: int = 1000
    max_workers: int = 0                     # 0 = min(cpu-1, 8)
    save_replays: bool = False
    out_dir: str = ""
    # ---- 扩展字段（可选，均有默认值）----
    backend: str = "planar"
    #: 机器人能力档案（预设名或 RobotProfile 对象）。Game2 备赛默认原厂步态档。
    robot: str | RobotProfile = "lite3_factory"
    engine_factory: str = ""                 # ""=CORE；"mock"=自测假引擎；"module:attr"/"path.py:attr"
    sensor_rotation: str = "per_strategy"    # per_strategy | per_match
    plugin_dir: str = ""                     # 默认使用项目 plugins/strategies
    preload_modules: tuple[str, ...] = ()    # worker 预导入模块（自定义/测试策略）

    def __post_init__(self) -> None:
        if not isinstance(self.strategies, tuple):
            self.strategies = tuple(self.strategies or ())
        self.strategies = tuple(
            _coerce_strategy_spec(s) if not isinstance(s, StrategySpec) else s
            for s in self.strategies
        )
        if not isinstance(self.arena_ids, tuple):
            self.arena_ids = tuple(self.arena_ids or ())
        if not isinstance(self.sensors, tuple):
            self.sensors = tuple(self.sensors or ("realistic",))
        if not self.sensors:
            self.sensors = (SensorProfile(),)
        if not isinstance(self.preload_modules, tuple):
            self.preload_modules = tuple(self.preload_modules or ())
        self.seeds_per_pair = int(self.seeds_per_pair)
        self.seed_base = int(self.seed_base)
        self.max_workers = int(self.max_workers)
        self.save_replays = bool(self.save_replays)
        self.out_dir = str(self.out_dir or "")
        if self.sensor_rotation not in ("per_strategy", "per_match"):
            raise ValueError(
                f"sensor_rotation 非法: {self.sensor_rotation!r}（可选 per_strategy / per_match）"
            )
        if self.arena_mode not in ("rotate", "per_arena"):
            raise ValueError(
                f"arena_mode 非法: {self.arena_mode!r}（可选 rotate / per_arena）"
            )
        if self.seeds_per_pair < 1:
            raise ValueError("seeds_per_pair 必须 >= 1")
        if self.seeds_per_pair > 10000:
            raise ValueError("seeds_per_pair 过大（上限 10000）")

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class TournamentResult:
    """锦标赛结果（DESIGN §11.5.5 契约字段 + 少量可选扩展字段）。

    ``to_dict()`` 输出纯 JSON 结构；Web 可以直接 ``json.dumps`` 返回。
    """

    schema_version: str
    config: dict
    matches: tuple[dict, ...]
    ratings: dict[str, dict]
    matrix: dict[str, dict[str, dict]]
    per_strategy: dict[str, dict]
    replay_ids: tuple[str, ...]
    elapsed_s: float
    out_dir: str
    # ---- 扩展字段（可选）----
    tournament_id: str = ""
    cancelled: bool = False
    total_matches: int = 0
    completed_matches: int = 0
    error_matches: int = 0
    generated_at: str = ""
    report_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TournamentResult":
        if not isinstance(d, Mapping):
            raise TypeError(f"TournamentResult.from_dict 需要 dict，得到 {type(d).__name__}")
        kwargs: dict[str, Any] = {}
        for name in ("schema_version", "config", "replay_ids", "elapsed_s", "out_dir",
                     "tournament_id", "cancelled", "total_matches", "completed_matches",
                     "error_matches", "generated_at", "report_path"):
            if name in d:
                kwargs[name] = d[name]
        kwargs.setdefault("schema_version", SCHEMA_TOURNAMENT)
        kwargs.setdefault("config", {})
        kwargs["matches"] = tuple(d.get("matches") or ())
        kwargs["ratings"] = dict(d.get("ratings") or {})
        kwargs["matrix"] = dict(d.get("matrix") or {})
        kwargs["per_strategy"] = dict(d.get("per_strategy") or {})
        kwargs["replay_ids"] = tuple(d.get("replay_ids") or ())
        kwargs["elapsed_s"] = float(d.get("elapsed_s") or 0.0)
        kwargs["out_dir"] = str(d.get("out_dir") or "")
        return cls(**kwargs)


# ===========================================================================
# 配置解析辅助
# ===========================================================================
def _coerce_strategy_spec(value: Any) -> StrategySpec:
    if isinstance(value, StrategySpec):
        return value
    if isinstance(value, str):
        return StrategySpec(id=value, display_name=value)
    if isinstance(value, Mapping):
        data = dict(value)
        # 允许 {"strategy": {...}} / {"id":..., "params":...}
        if "strategy" in data and isinstance(data["strategy"], Mapping):
            data = dict(data["strategy"])
        if "id" not in data:
            raise ValueError(f"策略配置缺少 id: {value!r}")
        params = data.get("params") or {}
        if not isinstance(params, Mapping):
            raise ValueError(f"策略 {data['id']!r} 的 params 必须是 dict")
        display = str(data.get("display_name") or data.get("name") or data["id"])
        return StrategySpec(id=str(data["id"]), params=dict(params), display_name=display)
    raise TypeError(f"无法解析策略配置: {value!r}")


def _coerce_sensor_value(value: Any) -> SensorProfile | str:
    if isinstance(value, (SensorProfile, str)):
        return value
    if isinstance(value, Mapping):
        return SensorProfile.from_dict(dict(value))
    raise TypeError(f"无法解析感知配置: {value!r}")


def _coerce_rules_value(value: Any) -> RulesConfig | str:
    if isinstance(value, (RulesConfig, str)):
        return value
    if isinstance(value, Mapping):
        return RulesConfig.from_dict(dict(value))
    raise TypeError(f"无法解析规则配置: {value!r}")


def _coerce_spawn_value(value: Any) -> SpawnConfig | str:
    if isinstance(value, (SpawnConfig, str)):
        return value
    if isinstance(value, Mapping):
        return SpawnConfig.from_dict(dict(value))
    raise TypeError(f"无法解析出生点配置: {value!r}")


def _coerce_arena_value(value: Any) -> ArenaSpec | str:
    if isinstance(value, (ArenaSpec, str)):
        return value
    if isinstance(value, Mapping):
        return ArenaSpec.from_dict(dict(value))
    raise TypeError(f"无法解析场地: {value!r}")


def tournament_config_from_dict(d: Mapping[str, Any]) -> TournamentConfig:
    """从 JSON/YAML 顶层 dict 构造 :class:`TournamentConfig`（允许缺省字段）。

    ``strategies`` 支持 ``["hold_center", {"id":"orbit","params":{...}}]`` 两种写法；
    ``rules`` / ``spawn`` 支持预设名字符串或 dict；``sensors`` 支持字符串/dict/对象。
    """
    if not isinstance(d, Mapping):
        raise TypeError(f"锦标赛配置必须是 dict，得到 {type(d).__name__}")
    data = dict(d)
    raw_strategies = data.get("strategies")
    if not raw_strategies:
        raise ValueError("锦标赛配置缺少 strategies（至少 2 个策略）")
    strategies = tuple(_coerce_strategy_spec(s) for s in raw_strategies)

    raw_arenas = data.get("arena_ids") or ()
    if isinstance(raw_arenas, str):
        raw_arenas = (raw_arenas,)
    arena_ids: list[Any] = []
    for a in raw_arenas:
        coerced = _coerce_arena_value(a)
        arena_ids.append(coerced.id if isinstance(coerced, ArenaSpec) else coerced)

    raw_sensors = data.get("sensors")
    if raw_sensors is None:
        sensors: tuple[Any, ...] = ("realistic",)
    elif isinstance(raw_sensors, (str, SensorProfile, Mapping)):
        sensors = (_coerce_sensor_value(raw_sensors),)
    else:
        sensors = tuple(_coerce_sensor_value(s) for s in raw_sensors)
    if not sensors:
        sensors = ("realistic",)

    seeds = data.get("seeds_per_pair", data.get("seeds", 10))
    return TournamentConfig(
        strategies=strategies,
        arena_ids=tuple(arena_ids),
        arena_mode=str(data.get("arena_mode", "rotate") or "rotate"),
        seeds_per_pair=int(seeds),
        rules=_coerce_rules_value(data.get("rules", "official_corrected")),
        sensors=sensors,
        spawn=_coerce_spawn_value(data.get("spawn", "symmetric")),
        seed_base=int(data.get("seed_base", 1000)),
        max_workers=int(data.get("max_workers", 0)),
        save_replays=bool(data.get("save_replays", False)),
        out_dir=str(data.get("out_dir", "") or ""),
        backend=str(data.get("backend", "planar") or "planar"),
        robot=data.get("robot", "lite3_factory") or "lite3_factory",
        engine_factory=str(data.get("engine_factory", "") or ""),
        sensor_rotation=str(data.get("sensor_rotation", "per_strategy") or "per_strategy"),
        plugin_dir=str(data.get("plugin_dir", "") or ""),
        preload_modules=tuple(data.get("preload_modules") or ()),
    )


# ===========================================================================
# 预设解析（CORE 未就绪时使用本地兜底表，保证 ANALYSIS 可独立自测）
# ===========================================================================
def _fallback_arena_table() -> dict[str, ArenaSpec]:
    def regular(name: str, n: int, radius: float) -> tuple[tuple[float, float], ...]:
        import math

        return tuple(
            (round(radius * math.cos(2 * math.pi * i / n), 6), round(radius * math.sin(2 * math.pi * i / n), 6))
            for i in range(n)
        )

    lshape = ((-2.0, -2.0), (2.0, -2.0), (2.0, 0.0), (0.0, 0.0), (0.0, 2.0), (-2.0, 2.0))
    return {
        "square_3m": ArenaSpec(id="square_3m", name="正方形 3m", polygon=regular("square", 4, 1.5),
                               description="兜底预设（CORE 未就绪）"),
        "square_4m": ArenaSpec(id="square_4m", name="正方形 4m", polygon=regular("square", 4, 2.0),
                               description="兜底预设（CORE 未就绪）"),
        "circle_4m": ArenaSpec(id="circle_4m", name="圆形 4m", polygon=regular("circle", 32, 2.0),
                               description="兜底预设（CORE 未就绪）"),
        "octagon_5m": ArenaSpec(id="octagon_5m", name="八边形 5m", polygon=regular("octagon", 8, 2.5),
                                description="兜底预设（CORE 未就绪）"),
        "lshape": ArenaSpec(id="lshape", name="L 形场地", polygon=lshape,
                            description="兜底预设（CORE 未就绪）"),
    }


def _fallback_sensor_table() -> dict[str, SensorProfile]:
    return {
        "ideal": SensorProfile(
            id="ideal", name="理想感知", fov_deg=360.0, range_m=10.0, detect_hz=60.0,
            detect_latency_s=0.0, pos_noise_std=0.0, vel_noise_std=0.0,
            heading_noise_std_deg=0.0, lost_after_s=1e9, odom_drift_mps=0.0,
            gyro_bias_dps=0.0, self_pos_noise_std=0.0, self_vel_noise_std=0.0,
            self_heading_noise_std_deg=0.0, exact_arena=True,
            description="兜底预设（CORE 未就绪）：无噪声/无延迟/FOV360",
        ),
        "realistic": SensorProfile(description="兜底预设（CORE 未就绪）：默认真实感知"),
        "harsh": SensorProfile(
            id="harsh", name="恶劣感知", fov_deg=100.0, range_m=4.5, detect_hz=12.0,
            detect_latency_s=0.15, pos_noise_std=0.12, vel_noise_std=0.20,
            heading_noise_std_deg=12.0, lost_after_s=1.5, odom_drift_mps=0.05,
            gyro_bias_dps=1.0, self_pos_noise_std=0.02, self_vel_noise_std=0.04,
            self_heading_noise_std_deg=0.6, description="兜底预设（CORE 未就绪）：恶劣感知",
        ),
    }


def _fallback_rules_table() -> dict[str, RulesConfig]:
    return {
        "official_corrected": RulesConfig(description="官方修正规则（默认）"),
        "experiment_push": RulesConfig(contact_mode="push", description="实验规则：允许物理推挤"),
    }


def _fallback_spawn_table() -> dict[str, SpawnConfig]:
    return {
        "symmetric": SpawnConfig(mode="symmetric"),
        "random": SpawnConfig(mode="random"),
        "fixed": SpawnConfig(mode="fixed", fixed=((-0.8, 0.0, 0.0), (0.8, 0.0, 3.141592653589793))),
        "near_edge": SpawnConfig(mode="near_edge"),
    }


_CORE_CACHE: dict[str, Any] = {}


def _import_core(name: str) -> Any:
    """尝试导入 ``lite3_arena.core.<name>``；不存在返回 None（不抛出）。"""
    if name in _CORE_CACHE:
        return _CORE_CACHE[name]
    module: Any = None
    try:
        module = importlib.import_module(f"lite3_arena.core.{name}")
    except Exception:  # ImportError / 模块内部开发期错误都视为"未就绪"
        module = None
    _CORE_CACHE[name] = module
    return module


def resolve_arena_spec(value: ArenaSpec | str | Mapping[str, Any]) -> ArenaSpec:
    """解析场地：ArenaSpec 直接用；字符串先查 CORE 预设，再退到本地兜底表。"""
    if isinstance(value, ArenaSpec):
        return value
    if isinstance(value, Mapping):
        return ArenaSpec.from_dict(dict(value))
    if not isinstance(value, str):
        raise TypeError(f"无法解析场地: {value!r}")
    arenas = _import_core("arenas")
    if arenas is not None:
        try:
            return arenas.get_arena(value)
        except KeyError:
            raise
        except Exception:  # pragma: no cover - CORE 内部错误不吞掉
            raise
    table = _fallback_arena_table()
    if value not in table:
        raise KeyError(f"未知场地 id: {value!r}；兜底可用：{sorted(table)}")
    return table[value]


def _default_arena_pool() -> list[ArenaSpec]:
    arenas = _import_core("arenas")
    if arenas is not None:
        try:
            pool = arenas.default_arena_pool()
            if pool:
                return list(pool)
        except Exception:  # pragma: no cover - 退化到兜底
            pass
    return list(_fallback_arena_table().values())


def resolve_robot_profile(value: RobotProfile | str | Mapping[str, Any]) -> RobotProfile:
    """解析机器人能力档案：预设名 / dict / RobotProfile；CORE 缺失时退回默认 RobotProfile。"""
    if isinstance(value, RobotProfile):
        return value
    if isinstance(value, Mapping):
        return RobotProfile.from_dict(dict(value))
    if not isinstance(value, str):
        raise TypeError(f"无法解析机器人档案: {value!r}")
    profiles = _import_core("profiles")
    if profiles is not None:
        try:
            return profiles.get_robot(value)
        except KeyError:
            avail = ", ".join(sorted(getattr(profiles, "ROBOT_PRESETS", {}))) or "<none>"
            raise KeyError(f"未知机器人档案 {value!r}；可用：{avail}") from None
        except AttributeError:
            pass
    return RobotProfile()


def resolve_sensor_profile(value: SensorProfile | str | Mapping[str, Any]) -> SensorProfile:
    if isinstance(value, SensorProfile):
        return value
    if isinstance(value, Mapping):
        return SensorProfile.from_dict(dict(value))
    if not isinstance(value, str):
        raise TypeError(f"无法解析感知档案: {value!r}")
    profiles = _import_core("profiles")
    if profiles is not None:
        try:
            return profiles.get_sensor(value)
        except (KeyError, AttributeError):
            pass
    table = _fallback_sensor_table()
    if value not in table:
        raise KeyError(f"未知感知档案: {value!r}；可用：{sorted(table)}")
    return table[value]


def resolve_rules_config(value: RulesConfig | str | Mapping[str, Any]) -> RulesConfig:
    if isinstance(value, RulesConfig):
        return value
    if isinstance(value, Mapping):
        return RulesConfig.from_dict(dict(value))
    if not isinstance(value, str):
        raise TypeError(f"无法解析规则配置: {value!r}")
    profiles = _import_core("profiles")
    if profiles is not None:
        try:
            return profiles.get_rules(value)
        except (KeyError, AttributeError):
            pass
    table = _fallback_rules_table()
    if value not in table:
        raise KeyError(f"未知规则预设: {value!r}；可用：{sorted(table)}")
    return table[value]


def resolve_spawn_config(value: SpawnConfig | str | Mapping[str, Any]) -> SpawnConfig:
    if isinstance(value, SpawnConfig):
        return value
    if isinstance(value, Mapping):
        return SpawnConfig.from_dict(dict(value))
    if not isinstance(value, str):
        raise TypeError(f"无法解析出生点配置: {value!r}")
    profiles = _import_core("profiles")
    if profiles is not None:
        try:
            return profiles.get_spawn(value)
        except (KeyError, AttributeError):
            pass
    table = _fallback_spawn_table()
    if value not in table:
        raise KeyError(f"未知出生点预设: {value!r}；可用：{sorted(table)}")
    return table[value]


# ===========================================================================
# 引擎工厂
# ===========================================================================
def _load_engine_callable(spec: str) -> Callable[[MatchConfig], Any]:
    """解析 ``"module:attr"`` / ``"path/to/file.py:attr"`` 形式的引擎工厂。"""
    text = str(spec).strip()
    if ":" in text:
        left, attr = text.rsplit(":", 1)
    else:
        left, attr = text, "make_engine"
    left, attr = left.strip(), (attr.strip() or "make_engine")
    if not left:
        raise ValueError(f"非法引擎工厂描述: {spec!r}")
    if left.endswith(".py") or os.sep in left or "/" in left:
        path = Path(left)
        if not path.exists():
            raise FileNotFoundError(f"引擎工厂文件不存在: {path}")
        mod_name = f"lite3arena_engine_{abs(hash(str(path.resolve())))}"
        module_spec = importlib.util.spec_from_file_location(mod_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"无法加载引擎工厂文件: {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(left)
    factory = getattr(module, attr, None)
    if factory is None or not callable(factory):
        raise AttributeError(f"引擎工厂 {left!r} 中没有可调用的 {attr!r}")
    return factory


def _resolve_engine_factory(spec: str | None) -> Callable[[MatchConfig], Any]:
    """把 ``engine_factory`` 配置解析成可调用对象。

    - ``""``（默认）：真实引擎 ``lite3_arena.core.match.make_engine``；CORE 未就绪时报
      带说明的 ``RuntimeError``；
    - ``"mock"``：ANALYSIS 自测假引擎（不依赖 CORE，确定性，仅用于测试/演示）；
    - 其它：``module:attr`` 或 ``path.py:attr`` 自定义引擎工厂。
    """
    text = (spec or "").strip()
    if not text or text == "core":
        try:
            from lite3_arena.core.match import make_engine  # noqa: WPS433 (延迟导入)
        except Exception as exc:  # pragma: no cover - CORE 未就绪时的路径
            raise RuntimeError(
                "CORE 引擎未就绪（无法导入 lite3_arena.core.match.make_engine）；"
                "在 CORE 完成前请用 engine_factory='mock' 做自测。"
            ) from exc
        return make_engine
    if text == "mock":
        return make_mock_engine
    return _load_engine_callable(text)


def make_mock_engine(config: MatchConfig) -> "MockMatchEngine":
    return MockMatchEngine(config)


# ===========================================================================
# 假引擎（仅 ANALYSIS 自测/演示用；不参与生产）
# ===========================================================================
def _mock_strength(spec: StrategySpec) -> float:
    value = spec.params.get("strength")
    try:
        return max(0.0, min(1.0, float(value)))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        pass
    # 没有 strength 参数时用 id 的稳定散列生成 0.35~0.65 的默认强度
    if not spec.id:
        return 0.5
    acc = sum(ord(ch) for ch in spec.id)
    return 0.35 + 0.30 * ((acc * 37) % 100) / 100.0


def _stable_int(text: str) -> int:
    h = 2166136261
    for ch in text:
        h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
    return h


class MockMatchEngine:
    """确定性假引擎（仅 ANALYSIS 自测/演示用）。

    - 结果由 ``MatchConfig.seed`` + 两策略 ``params["strength"]`` 决定；
    - 场景（场地 id / 感知难度 / 出生模式）会轻微改变失败概率，用于验证
      bugfinder 的"场景扫描"逻辑；
    - 产出结构完整的 ``MatchResult``（含 §7 stats、replay 构建能力）。
    """

    def __init__(self, config: MatchConfig) -> None:
        self.config = config
        self._result: Any = None
        self._finished = False

    # ---- 兼容 MatchEngine 的公开属性 ----
    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def result(self) -> Any:
        return self._result

    def reset(self) -> Any:
        self._result = None
        self._finished = False
        return None

    def run(self, on_snapshot: Any = None, max_steps: int | None = None) -> Any:
        if self._result is not None:
            return self._result
        import math

        import numpy as np

        cfg = self.config
        seed = int(cfg.seed) & 0x7FFFFFFF
        rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
        strengths = [_mock_strength(agent.strategy) for agent in cfg.agents]
        p_a = 1.0 / (1.0 + math.exp(-6.0 * (strengths[0] - strengths[1])))
        chaos, near_edge = self._scenario_bias()
        rules = cfg.rules
        rounds: list[RoundResult] = []
        score = [0.0, 0.0]
        collision_counts = [0, 0]
        total_sim = 0.0
        for r in range(int(rules.rounds)):
            category = self._pick_category(rng, chaos)
            duration = 0.0
            outcome = "timeout_draw"
            winner: int | None = None
            if category == "out":
                q_out0 = min(0.98, max(0.02, (1.0 - p_a) * 0.85 + near_edge * 0.18))
                if float(rng.random()) < q_out0:
                    outcome, winner = "a_out", 1
                else:
                    outcome, winner = "b_out", 0
                duration = float(rng.uniform(0.15, 0.95)) * rules.round_seconds
            elif category == "fell":
                q_fell0 = min(0.98, max(0.02, (1.0 - p_a) * 0.75 + near_edge * 0.10))
                if float(rng.random()) < q_fell0:
                    outcome, winner = "a_fell", 1
                else:
                    outcome, winner = "b_fell", 0
                duration = float(rng.uniform(0.20, 0.90)) * rules.round_seconds
            elif category == "collision":
                outcome, winner = "collision", None
                collision_counts = [c + 1 for c in collision_counts]
                duration = float(rng.uniform(0.10, 0.75)) * rules.round_seconds
            else:
                duration = rules.round_seconds
                if rules.timeout_outcome == "judge_center":
                    if float(rng.random()) < p_a:
                        outcome, winner = "timeout_judge_a", 0
                    else:
                        outcome, winner = "timeout_judge_b", 1
                else:
                    outcome, winner = "timeout_draw", None
            points = (0.0, 0.0)
            if winner == 0:
                points = (1.0, 0.0)
            elif winner == 1:
                points = (0.0, 1.0)
            score[0] += points[0]
            score[1] += points[1]
            total_sim += duration
            rounds.append(
                RoundResult(
                    index=r,
                    outcome=outcome,
                    winner=winner,
                    points=points,
                    duration=round(duration, 4),
                    reason=f"mock 引擎：{outcome}",
                )
            )
        winner_final: int | None = None
        if score[0] > score[1]:
            winner_final = 0
        elif score[1] > score[0]:
            winner_final = 1
        stats = self._build_stats(rng, rounds, collision_counts, total_sim, chaos, near_edge)
        result = _make_match_result(self.config, tuple(rounds), tuple(score), winner_final, stats, total_sim)
        self._result = result
        self._finished = True
        return result

    # ---- 内部 ----
    def _scenario_bias(self) -> tuple[float, float]:
        cfg = self.config
        sensor_ids = {agent.sensor.id for agent in cfg.agents}
        chaos = 0.0
        if "harsh" in sensor_ids:
            chaos += 0.12
        if "ideal" in sensor_ids:
            chaos -= 0.06
        chaos += ((_stable_int(cfg.arena.id) % 9) - 4) * 0.01
        near_edge = 1.0 if cfg.spawn.mode == "near_edge" else 0.0
        return max(-0.1, chaos), near_edge

    @staticmethod
    def _pick_category(rng: Any, chaos: float) -> str:
        weights = {
            "out": 0.72,
            "collision": max(0.02, 0.08 + chaos * 0.5),
            "timeout": max(0.03, 0.12 - chaos * 0.15),
            "fell": max(0.02, 0.08 - chaos * 0.1),
        }
        keys = list(weights)
        probs = [weights[k] for k in keys]
        total = sum(probs)
        r = float(rng.random()) * total
        acc = 0.0
        for key, p in zip(keys, probs):
            acc += p
            if r <= acc:
                return key
        return keys[-1]

    def _build_stats(self, rng: Any, rounds: Sequence[RoundResult], collision_counts: Sequence[int],
                     total_sim: float, chaos: float, near_edge: float) -> dict[str, Any]:
        dogs: list[dict[str, Any]] = []
        for i in range(2):
            active = total_sim if total_sim > 0 else float(self.config.rules.round_seconds)
            distance = float(rng.uniform(0.15, 0.95)) * 1.1 * active
            avg_speed = distance / active if active > 0 else 0.0
            clearance_bias = 0.55 - (0.20 * near_edge if i == 0 else 0.0) - 0.08 * chaos
            clearance = max(0.0, float(rng.normal(clearance_bias, 0.18)))
            dogs.append(
                {
                    "distance_traveled_m": round(distance, 4),
                    "avg_speed": round(avg_speed, 4),
                    "max_speed": round(float(rng.uniform(0.7, 1.15)), 4),
                    "time_moving_ratio": round(float(rng.uniform(0.45, 0.95)), 4),
                    "min_boundary_clearance_m": round(clearance, 4),
                    "time_in_danger_s": round(max(0.0, float(rng.normal(4.0 + 4.0 * near_edge, 2.5))), 4),
                    "danger_entries": int(rng.integers(0, 15)),
                    "near_miss_count": int(rng.integers(0, 6)),
                    "closest_approach_m": round(float(rng.uniform(0.25, 2.0)), 4),
                    "collision_count": int(collision_counts[i]),
                    "yaw_reversals_per_s": round(float(rng.uniform(0.2, 2.5)), 4),
                    "cmd_smoothness": round(float(rng.uniform(0.05, 0.6)), 4),
                    "idle_time_s": round(float(rng.uniform(0.0, 6.0)), 4),
                }
            )
        return {
            "dogs": dogs,
            "common": {"closest_approach_m": round(min(d["closest_approach_m"] for d in dogs), 4)},
            "sim_time_s": round(total_sim, 4),
            "backend": "mock",
        }

    def build_replay(self) -> Replay:
        if self._result is None:
            raise RuntimeError("MockMatchEngine.build_replay() 需先 run()")
        return Replay(
            schema_version=SCHEMA_REPLAY,
            config=self.config,
            result=self._result.to_dict(),
            frames=(),
            fps=float(self.config.viz_hz),
            created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        )


def _make_match_result(config: MatchConfig, rounds: tuple[RoundResult, ...],
                       score: tuple[float, float], winner: int | None,
                       stats: dict[str, Any], sim_time: float) -> Any:
    from lite3_arena.core.types import MatchResult

    return MatchResult(
        schema_version=SCHEMA_MATCH,
        config=config,
        rounds=rounds,
        score=(float(score[0]), float(score[1])),
        winner=winner,
        stats=stats,
        replay_id=None,
        elapsed_sim_s=float(sim_time),
    )


# ===========================================================================
# 种子派生 / 策略键 / 任务构造
# ===========================================================================
_MASK64 = 0xFFFFFFFFFFFFFFFF


def derive_match_seed(seed_base: int, i: int, j: int, k: int) -> int:
    """由 ``(seed_base, i, j, k)`` 稳定派生对局种子（与进程/顺序无关）。

    使用 splitmix64 风格整数混合，返回 ``[0, 2**31-1)`` 的非负整数。
    """
    x = (int(seed_base) * 0x9E3779B97F4A7C15 + (int(i) + 1) * 0xBF58476D1CE4E5B9
         + (int(j) + 1) * 0x94D049BB133111EB + (int(k) + 1) * 0x2545F4914F6CDD1D) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    x = x ^ (x >> 31)
    return int(x % 0x7FFFFFFF)


def _strategy_descriptions(strategies: Sequence[StrategySpec]) -> dict[str, str]:
    """策略 id -> 中文描述（结果页/报告展示用；插件策略也会包含）。"""
    try:
        from lite3_arena.strategies.base import list_strategies

        return {cls.id: str(getattr(cls, "description", "") or "") for cls in list_strategies()}
    except Exception:  # pragma: no cover - 策略库未就绪时降级为空
        return {}


def _strategy_keys(strategies: Sequence[StrategySpec]) -> tuple[list[str], dict[str, str]]:
    """给每个策略生成唯一键（重复 display_name 自动加 ``#2``）与显示名映射。"""
    keys: list[str] = []
    names: dict[str, str] = {}
    used: dict[str, int] = {}
    for spec in strategies:
        base = str(spec.display_name or spec.id)
        candidate = base
        if candidate in used:
            n = used[base]
            while True:
                n += 1
                candidate = f"{base}#{n}"
                if candidate not in used:
                    break
            used[base] = n
        used[candidate] = 1
        keys.append(candidate)
        names[candidate] = candidate
    return keys, names


def _normalize_workers(max_workers: int, task_count: int) -> int:
    if task_count <= 1:
        return 1
    if max_workers and max_workers > 0:
        workers = int(max_workers)
    else:
        cpu = os.cpu_count() or 1
        workers = min(max(1, cpu - 1), AUTO_WORKERS_CAP)
    return max(1, min(workers, task_count))


def _resolved_config_payload(
    cfg: TournamentConfig,
    tournament_id: str,
    keys: Sequence[str],
    names: Mapping[str, str],
    arenas: Sequence[ArenaSpec],
    sensors: Sequence[SensorProfile],
    rules: RulesConfig,
    spawn: SpawnConfig,
    total_matches: int,
    robot: RobotProfile | None = None,
    meta: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    robot = robot if robot is not None else RobotProfile()
    descriptions = _strategy_descriptions(cfg.strategies)
    meta = meta or {}
    return {
        "tournament_id": tournament_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "schema_version": SCHEMA_TOURNAMENT,
        "strategies": [
            {"key": key, "display_name": names.get(key, key),
             "description": descriptions.get(spec.id, ""),
             **to_dict(spec), **spec_extra(meta, spec.id)}
            for key, spec in zip(keys, cfg.strategies)
        ],
        "seeds_per_pair": cfg.seeds_per_pair,
        "seed_base": cfg.seed_base,
        "arena_ids": [a.id for a in arenas],
        "arenas": [a.to_dict() for a in arenas],
        "sensors": [s.to_dict() for s in sensors],
        "sensor_rotation": cfg.sensor_rotation,
        "rules": rules.to_dict(),
        "spawn": spawn.to_dict(),
        "robot": robot.to_dict(),
        "backend": cfg.backend,
        "arena_mode": cfg.arena_mode,
        "engine_factory": cfg.engine_factory,
        "max_workers": cfg.max_workers,
        "save_replays": cfg.save_replays,
        "out_dir": cfg.out_dir,
        "total_matches": int(total_matches),
        "rounds_per_match": rules.rounds,
        "round_seconds": rules.round_seconds,
    }


def _match_task(
    *,
    index: int,
    pair_index: int,
    seed_index: int,
    pair_indices: tuple[int, int],
    a_index: int,
    b_index: int,
    match_config: MatchConfig,
    keys: Sequence[str],
    names: Mapping[str, str],
    strategies: Sequence[StrategySpec],
    rules: RulesConfig,
    spawn: SpawnConfig,
    spinner: dict[str, Any],
    replay_when: str = "always",
) -> dict[str, Any]:
    a_key, b_key = keys[a_index], keys[b_index]
    spec_a, spec_b = strategies[a_index], strategies[b_index]
    return {
        "index": index,
        "pair_index": pair_index,
        "seed_index": seed_index,
        "pair": [keys[pair_indices[0]], keys[pair_indices[1]]],
        "pair_indices": [int(pair_indices[0]), int(pair_indices[1])],
        "swapped": int(a_index != pair_indices[0]),
        "a_key": a_key,
        "b_key": b_key,
        "a_id": spec_a.id,
        "b_id": spec_b.id,
        "a_name": names.get(a_key, a_key),
        "b_name": names.get(b_key, b_key),
        "a_params": dict(spec_a.params),
        "b_params": dict(spec_b.params),
        "arena_id": match_config.arena.id,
        "arena_name": match_config.arena.name,
        "sensor_a": match_config.agents[0].sensor.id,
        "sensor_b": match_config.agents[1].sensor.id,
        "spawn_mode": spawn.mode,
        "rules_id": rules.description or "custom",
        "seed": int(match_config.seed),
        "label": match_config.label,
        "match_config": match_config.to_dict(),
        "save_replays": bool(spinner.get("save_replays", False)),
        "replay_when": str(replay_when or "always"),
        "replay_dir": spinner.get("replay_dir", ""),
        "tournament_id": spinner["tournament_id"],
        "engine_factory": spinner.get("engine_factory", ""),
    }


def _build_tournament_tasks(
    cfg: TournamentConfig,
    *,
    keys: Sequence[str],
    names: Mapping[str, str],
    arenas: Sequence[ArenaSpec],
    sensors: Sequence[SensorProfile],
    rules: RulesConfig,
    spawn: SpawnConfig,
    robot: RobotProfile,
    tournament_id: str,
    replay_dir: Path | None,
    index_offset: int = 0,
) -> list[dict[str, Any]]:
    strategies = cfg.strategies
    n = len(strategies)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    spinner = {
        "tournament_id": tournament_id,
        "save_replays": cfg.save_replays,
        "replay_dir": str(replay_dir) if replay_dir is not None else "",
        "engine_factory": cfg.engine_factory,
    }
    tasks: list[dict[str, Any]] = []
    total = len(pairs) * cfg.seeds_per_pair
    if len(sensors) == 0:
        sensors = (SensorProfile(),)
    for pair_index, (i, j) in enumerate(pairs):
        for k in range(cfg.seeds_per_pair):
            match_index = index_offset + pair_index * cfg.seeds_per_pair + k
            seed = derive_match_seed(cfg.seed_base, i, j, k)
            swapped = k % 2 == 1
            a_index, b_index = (j, i) if swapped else (i, j)
            arena = arenas[match_index % len(arenas)]
            if cfg.sensor_rotation == "per_match":
                sensor_a = sensors[match_index % len(sensors)]
                sensor_b = sensor_a
            else:
                sensor_a = sensors[a_index % len(sensors)]
                sensor_b = sensors[b_index % len(sensors)]
            agents = (
                AgentConfig(strategy=strategies[a_index], sensor=sensor_a, robot=robot,
                            display_name=keys[a_index]),
                AgentConfig(strategy=strategies[b_index], sensor=sensor_b, robot=robot,
                            display_name=keys[b_index]),
            )
            # 引擎安全上限默认 300s；长回合（如 5×150s）必须显式放大，
            # 否则会在 max_sim_seconds 处提前结束（见 MatchConfig 契约）。
            sim_limit = max(
                300.0,
                float(rules.max_match_seconds or 0.0) + 10.0,
                rules.rounds * (rules.round_seconds + float(rules.inter_round_seconds or 0.0)) + 10.0,
            )
            match_config = MatchConfig(
                arena=arena,
                agents=agents,
                rules=rules,
                spawn=spawn,
                seed=seed,
                backend=cfg.backend,
                record=cfg.save_replays,
                max_sim_seconds=sim_limit,
                label=f"{keys[a_index]} vs {keys[b_index]} #{k}",
            )
            tasks.append(
                _match_task(
                    index=match_index,
                    pair_index=pair_index,
                    seed_index=k,
                    pair_indices=(i, j),
                    a_index=a_index,
                    b_index=b_index,
                    match_config=match_config,
                    keys=keys,
                    names=names,
                    strategies=strategies,
                    rules=rules,
                    spawn=spawn,
                    spinner=spinner,
                )
            )
    if len(tasks) != total:  # pragma: no cover - 防御
        raise RuntimeError(f"任务数不一致：{len(tasks)} != {total}")
    return tasks


# ===========================================================================
# 单场执行（worker 顶层函数，可 pickle）
# ===========================================================================
def _worker_init(init_payload: Mapping[str, Any] | None) -> None:
    """spawn worker 进程初始化：加载插件/预导入模块，解析引擎工厂。"""
    payload = dict(init_payload or {})
    _WORKER_STATE.clear()
    _WORKER_STATE["init_payload"] = payload
    _WORKER_STATE["engine_factory"] = None
    _WORKER_STATE["errors"] = []
    # 1) 用户插件（自定义策略）
    try:
        from lite3_arena.strategies.base import load_plugins

        plugin_dir = str(payload.get("plugin_dir") or "")
        if plugin_dir:
            load_plugins(plugin_dir)
    except Exception as exc:  # pragma: no cover - 插件加载失败不致命
        _WORKER_STATE["errors"].append(f"插件加载失败: {type(exc).__name__}: {exc}")
    # 2) 预导入模块（测试 / 自定义策略注册）
    for module_name in payload.get("preload_modules") or ():
        try:
            importlib.import_module(str(module_name))
        except Exception as exc:  # pragma: no cover - 测试辅助
            _WORKER_STATE["errors"].append(
                f"预导入模块 {module_name} 失败: {type(exc).__name__}: {exc}"
            )
    # 3) 引擎工厂（延迟到第一次对局；失败会在该场记录 error）
    try:
        _WORKER_STATE["engine_factory"] = _resolve_engine_factory(payload.get("engine_factory", ""))
    except Exception as exc:  # pragma: no cover
        _WORKER_STATE["errors"].append(f"引擎工厂解析失败: {type(exc).__name__}: {exc}")


def _worker_engine_factory(spec: str) -> Callable[[MatchConfig], Any]:
    factory = _WORKER_STATE.get("engine_factory")
    if factory is None:
        factory = _resolve_engine_factory(spec)
        _WORKER_STATE["engine_factory"] = factory
    return factory


def _base_summary(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "index": int(task.get("index", 0)),
        "pair_index": int(task.get("pair_index", 0)),
        "seed_index": int(task.get("seed_index", 0)),
        "pair": list(task.get("pair") or []),
        "pair_indices": list(task.get("pair_indices") or []),
        "swapped": bool(task.get("swapped", False)),
        "a_key": task.get("a_key"),
        "b_key": task.get("b_key"),
        "a_id": task.get("a_id"),
        "b_id": task.get("b_id"),
        "a_name": task.get("a_name", task.get("a_key")),
        "b_name": task.get("b_name", task.get("b_key")),
        "a_params": dict(task.get("a_params") or {}),
        "b_params": dict(task.get("b_params") or {}),
        "arena_id": task.get("arena_id"),
        "arena_name": task.get("arena_name"),
        "sensor_a": task.get("sensor_a"),
        "sensor_b": task.get("sensor_b"),
        "spawn_mode": task.get("spawn_mode"),
        "rules_id": task.get("rules_id"),
        "seed": task.get("seed"),
        "label": task.get("label", ""),
        "winner": None,
        "winner_key": None,
        "score": [0.0, 0.0],
        "rounds": [],
        "stats": {},
        "metrics": {"a": {}, "b": {}, "common": {}},
        "elapsed_s": 0.0,
        "elapsed_sim_s": 0.0,
        "error": None,
        "traceback": None,
        "replay_id": None,
        "replay_path": None,
        "status": "pending",
        "warnings": [],
    }


def _summarize_result(result: Any, task: Mapping[str, Any], summary: dict[str, Any]) -> None:
    """把 ``MatchResult`` 摘要写进 summary（扁平 dict，可 JSON）。"""
    rounds_raw = getattr(result, "rounds", None) or ()
    rounds: list[dict[str, Any]] = []
    for r in rounds_raw:
        if hasattr(r, "to_dict"):
            r = r.to_dict()
        if not isinstance(r, Mapping):
            continue
        points = r.get("points") or (0.0, 0.0)
        try:
            points = [float(points[0]), float(points[1])]
        except (TypeError, ValueError, IndexError):
            points = [0.0, 0.0]
        winner = r.get("winner")
        try:
            winner = None if winner is None else int(winner)
        except (TypeError, ValueError):
            winner = None
        rounds.append(
            {
                "index": int(r.get("index", len(rounds))),
                "outcome": str(r.get("outcome", "other")),
                "winner": winner,
                "points": points,
                "duration": float(r.get("duration") or 0.0),
                "reason": str(r.get("reason", "")),
            }
        )
    score = getattr(result, "score", (0.0, 0.0))
    try:
        score_list = [float(score[0]), float(score[1])]
    except (TypeError, ValueError, IndexError):
        score_list = [0.0, 0.0]
    winner = getattr(result, "winner", None)
    try:
        winner = None if winner is None else int(winner)
    except (TypeError, ValueError):
        winner = None
    winner_key = None
    if winner == 0:
        winner_key = summary.get("a_key")
    elif winner == 1:
        winner_key = summary.get("b_key")
    raw_stats = getattr(result, "stats", None) or {}
    if isinstance(raw_stats, Mapping):
        stats = _to_plain(dict(raw_stats))
    else:
        stats = {"raw": str(raw_stats)}
    if not isinstance(stats, Mapping):
        stats = {"raw": str(stats)}
    summary.update(
        {
            "winner": winner,
            "winner_key": winner_key,
            "score": score_list,
            "rounds": rounds,
            "stats": dict(stats),
            "metrics": _metrics.extract_match_metrics(stats),
            "round_count": len(rounds),
            "elapsed_sim_s": float(getattr(result, "elapsed_sim_s", 0.0) or 0.0),
            "status": "ok",
        }
    )
    if getattr(result, "replay_id", None):
        summary["replay_id"] = str(result.replay_id)


def _run_engine(engine: Any) -> Any:
    run = getattr(engine, "run", None)
    if run is None:
        raise TypeError(f"引擎对象 {type(engine).__name__} 没有 run() 方法")
    result = run()
    if result is None:
        result = getattr(engine, "result", None)
    if result is None:
        raise RuntimeError("引擎 run() 未返回 MatchResult 且 engine.result 为空")
    return result


def _save_replay(engine: Any, summary: dict[str, Any], task: Mapping[str, Any]) -> None:
    build = getattr(engine, "build_replay", None)
    if build is None:
        summary["warnings"].append("引擎不支持 build_replay()，未保存回放")
        return
    replay = build()
    replay_id = str(summary.get("replay_id") or f"{task.get('tournament_id', 't')}_m{int(task.get('index', 0)):04d}")
    try:
        replay.replay_id = replay_id
    except Exception:  # pragma: no cover
        pass
    replay_dir = str(task.get("replay_dir") or "")
    if not replay_dir:
        summary["warnings"].append("未配置 replay_dir，未保存回放")
        return
    path = Path(replay_dir) / f"{replay_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from lite3_arena.core.replay import save_replay as _core_save_replay

        _core_save_replay(replay, path)
    except Exception:
        # CORE replay 模块未就绪 / 保存失败时退化为标准 JSON 写入（格式仍是 replay.v1）
        payload = replay.to_dict() if hasattr(replay, "to_dict") else replay
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    summary["replay_id"] = replay_id
    summary["replay_path"] = f"replays/{replay_id}.json"


def _should_save_replay(task: Mapping[str, Any], summary: Mapping[str, Any]) -> bool:
    """按 ``replay_when`` 决定是否保存本场回放（"always" / "victim_fail"）。"""
    when = str(task.get("replay_when") or "always")
    if when != "victim_fail":
        return True
    try:
        side = int(task.get("victim_side", 0))
        return bool(_metrics.victim_failure_types(dict(summary), side))
    except Exception:  # pragma: no cover - 防御
        return True


def _run_match_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """执行单场对局并返回摘要 dict（顶层函数，供 spawn Pool 使用）。

    单场异常被完整捕获：``error`` 字段记录 ``ExceptionType: message``，
    ``status="error"``，不会中断整批锦标赛。
    """
    summary = _base_summary(task)
    started = time.perf_counter()
    engine: Any = None
    try:
        factory = _worker_engine_factory(str(task.get("engine_factory") or ""))
        match_config = MatchConfig.from_dict(task["match_config"])
        engine = factory(match_config)
        result = _run_engine(engine)
        _summarize_result(result, task, summary)
        if task.get("save_replays") and _should_save_replay(task, summary):
            try:
                _save_replay(engine, summary, task)
            except Exception as exc:
                summary["warnings"].append(f"回放保存失败: {type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - 单场异常隔离是契约要求
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = "".join(
            traceback.format_exception(type(exc), exc, exc.__traceback__, limit=10)
        )
        summary["status"] = "error"
    finally:
        if engine is not None:
            close = getattr(engine, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover - 清理失败不影响结果
                    pass
        summary["elapsed_s"] = round(time.perf_counter() - started, 4)
    return summary


def _safe_progress(progress: ProgressFn | None, done: int, total: int) -> None:
    if progress is None:
        return
    try:
        progress(int(done), int(total))
    except Exception:  # pragma: no cover - 回调异常不应中断锦标赛
        logger.warning("progress 回调异常", exc_info=True)


def _task_error_summary(task: Mapping[str, Any], message: str) -> dict[str, Any]:
    summary = _base_summary(task)
    summary["error"] = message
    summary["status"] = "error"
    return summary


# ===========================================================================
# 任务执行器（Pool / 内联）
# ===========================================================================
def _worker_ping() -> int:
    """worker 健康探测（spawn 子进程无法启动时避免无限重试卡死）。"""
    return os.getpid()


def _wait_pool_ready(pool: Any, timeout: float = 30.0) -> bool:
    """探测进程池 worker 是否可正常执行任务；失败返回 False。"""
    try:
        probe = pool.apply_async(_worker_ping)
        probe.get(timeout=timeout)
        return True
    except Exception:  # noqa: BLE001 - 包含 multiprocessing.TimeoutError
        return False



def _execute_tasks(
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_workers: int,
    progress: ProgressFn | None = None,
    is_cancelled: CancelFn | None = None,
    init_payload: Mapping[str, Any] | None = None,
    inline: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    """执行任务列表，返回 ``(按 index 排序的摘要列表, 是否被取消)``。

    - ``inline=True`` 时在当前进程串行执行（测试/调试/不支持多进程环境）；
    - 否则使用 ``spawn`` 上下文进程池；池创建失败时回收为内联执行。
    """
    task_list = list(tasks)
    total = len(task_list)
    if total == 0:
        return [], False
    results: dict[int, dict[str, Any]] = {}
    done = 0
    cancelled = False
    payload = dict(init_payload or {})

    def _notify() -> None:
        nonlocal done
        done += 1
        _safe_progress(progress, done, total)

    if inline:
        _worker_init(payload)
        for task in task_list:
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                break
            summary = _run_match_task(task)
            results[int(summary.get("index", len(results)))] = summary
            _notify()
        return _ordered_results(task_list, results), cancelled

    workers = _normalize_workers(max_workers, total)
    pool: Any = None
    try:
        ctx = multiprocessing.get_context("spawn")
        pool = ctx.Pool(processes=workers, initializer=_worker_init, initargs=(payload,))
    except Exception:  # pragma: no cover - 极端环境下退回串行
        logger.warning("多进程池创建失败，退回串行执行", exc_info=True)
        pool = None
    if pool is None:
        return _execute_tasks(task_list, max_workers=1, progress=progress,
                              is_cancelled=is_cancelled, init_payload=payload, inline=True)
    if not _wait_pool_ready(pool):
        logger.warning("进程池 worker 启动失败（spawn 环境受限），退回串行执行")
        try:
            pool.terminate()
            pool.join()
        except Exception:  # pragma: no cover
            pass
        return _execute_tasks(task_list, max_workers=1, progress=progress,
                              is_cancelled=is_cancelled, init_payload=payload, inline=True)
    try:
        iterator = pool.imap_unordered(_run_match_task, task_list, chunksize=1)
        for summary in iterator:
            index = int(summary.get("index", len(results)))
            results[index] = summary
            _notify()
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                break
    except Exception as exc:  # pragma: no cover - 进程池级别的意外
        logger.warning("进程池执行异常，已收集部分结果", exc_info=True)
        for task in task_list:
            index = int(task.get("index", 0))
            if index not in results:
                results[index] = _task_error_summary(
                    task, f"进程池执行异常: {type(exc).__name__}: {exc}"
                )
    finally:
        try:
            if cancelled:
                pool.terminate()
            else:
                pool.close()
            pool.join()
        except Exception:  # pragma: no cover
            logger.warning("进程池关闭异常", exc_info=True)
    return _ordered_results(task_list, results), cancelled


def _ordered_results(tasks: Sequence[Mapping[str, Any]],
                     results: Mapping[int, dict[str, Any]]) -> list[dict[str, Any]]:
    ordered: list[dict[str, Any]] = []
    for task in tasks:
        index = int(task.get("index", 0))
        summary = results.get(index)
        if summary is None:
            summary = _task_error_summary(task, "未执行（已取消或进程异常退出）")
            summary["status"] = "cancelled"
        ordered.append(summary)
    return ordered


# ===========================================================================
# 结果构造
# ===========================================================================
def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _make_tournament_id(cfg: TournamentConfig) -> str:
    if cfg.out_dir:
        name = Path(cfg.out_dir).name.strip()
        if name:
            return name
    base = time.strftime("tournament_%Y%m%d_%H%M%S")
    candidate = base
    suffix = 2
    while (RESULTS_DIR / candidate).exists():
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _resolve_out_dir(cfg: TournamentConfig, tournament_id: str) -> Path:
    out_dir = Path(cfg.out_dir) if cfg.out_dir else (RESULTS_DIR / tournament_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _validate_strategy_ids(cfg: TournamentConfig) -> None:
    """在父进程提前校验策略 id（真实引擎路径），给出清晰错误。"""
    if (cfg.engine_factory or "").strip() not in ("", "core"):
        return
    for module_name in cfg.preload_modules:
        try:
            importlib.import_module(str(module_name))
        except Exception:  # pragma: no cover - worker 会再尝试并记录
            pass
    # 与 Web/CLI 的策略注册保持一致：未显式给 plugin_dir 时也要加载默认插件目录，
    # 否则 Web 里能选到的插件策略（如 example_shadow）会在锦标赛父进程校验时被误判为未知。
    plugin_dir = cfg.plugin_dir or str(PLUGINS_DIR / "strategies")
    if plugin_dir:
        try:
            from lite3_arena.strategies.base import load_plugins

            load_plugins(plugin_dir)
        except Exception:  # pragma: no cover
            pass
    try:
        from lite3_arena.strategies.base import create_strategy
    except Exception:  # pragma: no cover - 策略模块未就绪时不在父进程强校验
        return
    for spec in cfg.strategies:
        try:
            create_strategy(spec)
        except ValueError as exc:
            raise ValueError(f"策略配置无效（id={spec.id!r}）：{exc}") from exc
        except Exception:  # pragma: no cover - 其它异常交给 worker 逐场隔离
            pass


def _build_result(
    cfg: TournamentConfig,
    *,
    tournament_id: str,
    out_dir: Path,
    config_payload: dict[str, Any],
    keys: Sequence[str],
    names: Mapping[str, str],
    matches: Sequence[dict[str, Any]],
    elapsed_s: float,
    cancelled: bool,
    total_matches: int,
    report_path: str = "",
) -> TournamentResult:
    completed = [m for m in matches if m.get("status") in ("ok", "error")]
    error_matches = [m for m in completed if m.get("error")]
    ordered_matches = sorted(completed, key=lambda m: int(m.get("index", 0)))
    ratings = _ratings.compute_ratings(ordered_matches, keys, names)
    matrix = _ratings.build_win_matrix(ordered_matches, keys)
    per_strategy = _metrics.aggregate_metrics(ordered_matches, keys, names)
    # 把策略描述注入结果（Elo 表/报告/CSV 与 Web 结果页展示）
    descriptions = _strategy_descriptions(cfg.strategies)
    key_to_id: dict[str, str] = {}
    for match in ordered_matches:
        a_key, b_key = match.get("a_key"), match.get("b_key")
        a_id, b_id = match.get("a_id"), match.get("b_id")
        if a_key and a_id:
            key_to_id[str(a_key)] = str(a_id)
        if b_key and b_id:
            key_to_id[str(b_key)] = str(b_id)
    for key, entry in ratings.items():
        entry["description"] = descriptions.get(key_to_id.get(str(key), ""), "")
    for key, entry in per_strategy.items():
        entry["description"] = descriptions.get(key_to_id.get(str(key), ""), "")
    replay_ids = tuple(
        str(m["replay_id"]) for m in ordered_matches if m.get("replay_id")
    )
    return TournamentResult(
        schema_version=SCHEMA_TOURNAMENT,
        config=config_payload,
        matches=tuple(ordered_matches),
        ratings=ratings,
        matrix=matrix,
        per_strategy=per_strategy,
        replay_ids=replay_ids,
        elapsed_s=round(float(elapsed_s), 4),
        out_dir=str(out_dir),
        tournament_id=tournament_id,
        cancelled=bool(cancelled),
        total_matches=int(total_matches),
        completed_matches=len(ordered_matches),
        error_matches=len(error_matches),
        generated_at=_utc_now(),
        report_path=report_path,
    )


# ===========================================================================
# 对外入口
# ===========================================================================
def run_tournament(
    cfg: TournamentConfig,
    progress: ProgressFn | None = None,
    is_cancelled: CancelFn | None = None,
    *,
    inline: bool = False,
) -> TournamentResult:
    """运行全配对锦标赛并返回结构化结果（DESIGN §11.5.5）。

    参数
    ----
    cfg : TournamentConfig
        锦标赛配置（通常由 :func:`tournament_config_from_dict` 构造）。
    progress : Callable[[int, int], None] | None
        每完成一场调用一次 ``progress(done, total)``；主进程回调。
    is_cancelled : Callable[[], bool] | None
        返回 True 时停止派发新场次并返回部分结果（``cancelled=True``）。
    inline : bool
        仅测试/调试用：``True`` 时在当前进程串行执行（不创建进程池）。

    Windows 注意
    ------------
    真实对局在 ``multiprocessing.get_context("spawn").Pool`` 中执行，调用方必须在
    ``if __name__ == "__main__":`` 保护下调用（CLI 已保证）。
    """
    if not isinstance(cfg, TournamentConfig):
        raise TypeError(f"run_tournament 需要 TournamentConfig，得到 {type(cfg).__name__}")
    if len(cfg.strategies) < 2:
        raise ValueError("锦标赛至少需要 2 个策略（当前 %d 个）" % len(cfg.strategies))
    started = time.perf_counter()
    _validate_strategy_ids(cfg)
    # 与训练赛/缺陷搜索共用同一套算法元数据与名称，并拒绝真人遥控
    meta = strategy_meta_map(cfg.plugin_dir)
    cfg.strategies = enrich_specs(cfg.strategies, meta)
    ensure_autonomous(cfg.strategies, "锦标赛")
    # 提前解析引擎工厂：CORE 未就绪时在此处抛出带说明的 RuntimeError
    _resolve_engine_factory(cfg.engine_factory)

    tournament_id = _make_tournament_id(cfg)
    out_dir = _resolve_out_dir(cfg, tournament_id)
    replay_dir = out_dir / "replays" if cfg.save_replays else None
    if replay_dir is not None:
        replay_dir.mkdir(parents=True, exist_ok=True)

    keys, names = _strategy_keys(cfg.strategies)
    arenas = _default_arena_pool() if not cfg.arena_ids else [
        resolve_arena_spec(a) for a in cfg.arena_ids
    ]
    if not arenas:
        raise ValueError("场地池为空：arena_ids 未给出且默认场地池不可用")
    sensors = [resolve_sensor_profile(s) for s in cfg.sensors] or [SensorProfile()]
    rules = resolve_rules_config(cfg.rules)
    spawn = resolve_spawn_config(cfg.spawn)
    robot = resolve_robot_profile(cfg.robot)

    plugin_dir = cfg.plugin_dir or str(PLUGINS_DIR / "strategies")
    init_payload = {
        "engine_factory": cfg.engine_factory,
        "plugin_dir": plugin_dir,
        "preload_modules": list(cfg.preload_modules),
    }
    pairs_count = len(keys) * (len(keys) - 1) // 2
    if cfg.arena_mode == "per_arena" and len(arenas) > 1:
        # 每对×每种子×每场地各一场；按场地分块构建/执行，内存占用与"单个场地"同级。
        chunk_matches = pairs_count * cfg.seeds_per_pair
        total_matches = chunk_matches * len(arenas)
        per_arena_results: list[dict[str, Any]] = []
        done_base = 0
        cancelled = False
        for arena_index, arena in enumerate(arenas):
            chunk = _build_tournament_tasks(
                cfg, keys=keys, names=names, arenas=[arena], sensors=sensors,
                rules=rules, spawn=spawn, robot=robot,
                tournament_id=tournament_id, replay_dir=replay_dir,
                index_offset=arena_index * chunk_matches,
            )
            chunk_progress = None
            if progress is not None:
                chunk_progress = (
                    lambda d, _t, _base=done_base: _safe_progress(progress, _base + d, total_matches)
                )
            chunk_results, chunk_cancelled = _execute_tasks(
                chunk, max_workers=cfg.max_workers, progress=chunk_progress,
                is_cancelled=is_cancelled,
                init_payload=init_payload,
                inline=inline,
            )
            per_arena_results.extend(
                m for m in chunk_results if m.get("status") in ("ok", "error")
            )
            done_base += chunk_matches
            if chunk_cancelled:
                cancelled = True
                break
        tasks = []
        matches = sorted(per_arena_results, key=lambda m: int(m.get("index", 0)))
    else:
        tasks = _build_tournament_tasks(
            cfg,
            keys=keys,
            names=names,
            arenas=arenas,
            sensors=sensors,
            rules=rules,
            spawn=spawn,
            robot=robot,
            tournament_id=tournament_id,
            replay_dir=replay_dir,
        )
        total_matches = len(tasks)
        matches, cancelled = _execute_tasks(
            tasks,
            max_workers=cfg.max_workers,
            progress=progress,
            is_cancelled=is_cancelled,
            init_payload=init_payload,
            inline=inline,
        )
    config_payload = _resolved_config_payload(
        cfg, tournament_id, keys, names, arenas, sensors, rules, spawn, total_matches,
        robot=robot, meta=meta,
    )
    try:
        (out_dir / "config.json").write_text(
            json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:  # pragma: no cover - 磁盘错误不应中断对局
        logger.warning("写 config.json 失败", exc_info=True)

    elapsed_s = time.perf_counter() - started
    result = _build_result(
        cfg,
        tournament_id=tournament_id,
        out_dir=out_dir,
        config_payload=config_payload,
        keys=keys,
        names=names,
        matches=matches,
        elapsed_s=elapsed_s,
        cancelled=cancelled,
        total_matches=total_matches,
    )
    # 早写一份 result.json：CLI/Web 在 run 结束后都可直接读取；write_report 会覆盖为最终版
    try:
        (out_dir / "result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:  # pragma: no cover
        logger.warning("写 result.json 失败", exc_info=True)
    return result

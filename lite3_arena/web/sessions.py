"""实时对局会话管理（Web 层）。

本模块与 :mod:`lite3_arena.web.server` 分工：

- ``server.py`` 只负责 HTTP/SSE/静态文件；
- 本模块负责 ``SessionManager`` / ``MatchSession``：惰性导入 CORE 依赖、把请求体解析成
  :class:`lite3_arena.core.types.MatchConfig`、用后台线程按"实时节奏 + 倍速"推进
  :class:`lite3_arena.core.match.MatchEngine`，并向 SSE 订阅者广播快照。

设计要点
--------
- **依赖惰性化**：CORE/STRATEGIES 由其他 owner 并行开发，本模块在导入时**不** import
  ``core.match`` / ``core.arenas`` / ``core.profiles`` / ``core.replay``。这样 Web 服务
  在核心模块尚未就绪时也能启动，并在 ``/api/meta`` 中如实报告可用性。
- **依赖可注入**：测试可以把 :class:`CoreDeps` 换成假实现（假引擎/假场地），无需真实物理引擎。
- **线程模型**：每个会话一个后台线程；``threading.Condition`` 保护"状态 + 引擎步进"；
  SSE 广播不进锁内（每个订阅者一个定长队列，慢客户端丢帧不阻塞仿真）。
- **响应形状**：严格遵循 ``docs/DESIGN.md`` §10.2.1（冻结）。
"""
from __future__ import annotations

import importlib
import json
import logging
import math
import queue
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from lite3_arena import PLUGINS_DIR, PROJECT_ROOT, RESULTS_DIR, __version__
from lite3_arena.core.types import (
    BACKENDS,
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    StrategySpec,
    to_dict,
)
from lite3_arena.strategies.base import ExternalControlStrategy

__all__ = [
    # 异常（server 统一映射成 JSON 错误）
    "ConfigError",
    "CoreUnavailableError",
    "BackendUnavailableError",
    "SessionStateError",
    "SessionLimitError",
    "SessionExportError",
    # 依赖
    "CoreDeps",
    "resolve_core_deps",
    # 配置解析
    "build_match_config",
    # 会话
    "MatchSession",
    "SessionManager",
    "Subscription",
]

_LOG = logging.getLogger("lite3_arena.web.sessions")

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

SPEED_MIN = 0.25
SPEED_MAX = 8.0
DEFAULT_SPEED = 1.0
#: SSE 每个订阅者的队列长度（满则丢弃最旧帧 → 慢客户端丢帧）
SSE_QUEUE_SIZE = 8
#: SSE 心跳（秒）；DESIGN §10.2.1：约 15 s 一次 ``event: ping``
HEARTBEAT_S = 15.0
#: 真人输入看门狗：超过该时长没有新输入则自动回零（安全保护）
HUMAN_INPUT_TIMEOUT_S = 0.75
#: 单次循环最多追赶的物理步数（防止卡顿后长时间补帧）
MAX_CATCHUP_STEPS = 500
#: 已完成会话的默认保留时长（秒）；到期由 SessionManager 清理
FINISHED_SESSION_TTL_S = 30 * 60.0
#: 从未开始的会话默认保留时长（秒）
READY_SESSION_TTL_S = 2 * 60 * 60.0
#: 同时存在的会话上限
MAX_SESSIONS = 16
#: 全局随机种子安全上限（避免 numpy SeedSequence 溢出等问题）
_MAX_SEED = 2**31 - 1


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class WebSessionError(Exception):
    """Web 会话层异常基类。"""


class ConfigError(WebSessionError):
    """请求体/配置非法 → HTTP 400 bad_request。"""


class CoreUnavailableError(WebSessionError):
    """核心模块不可用 → HTTP 503 unavailable。"""


class BackendUnavailableError(WebSessionError):
    """请求的物理后端不可用 → HTTP 400 bad_request。"""


class SessionStateError(WebSessionError):
    """会话状态不允许该操作 → HTTP 409 conflict。"""


class SessionLimitError(WebSessionError):
    """会话数量超限 → HTTP 503 unavailable。"""


class SessionExportError(WebSessionError):
    """导出失败/导出能力不可用（GIF/HTML 依赖 core.replay）→ HTTP 503 unavailable。"""


# ---------------------------------------------------------------------------
# 依赖解析（惰性 + 可注入）
# ---------------------------------------------------------------------------


@dataclass
class CoreDeps:
    """Web 层用到的 CORE/STRATEGIES 模块句柄集合。

    每个字段是一个"模块对象"（或其等价命名空间），缺失时为 ``None``；
    ``errors`` 记录导入失败原因（给日志/FAQ 用，不直接暴露到冻结的 /api/meta）。
    """

    arenas: Any = None
    profiles: Any = None
    match: Any = None
    replay: Any = None
    strategies: Any = None
    errors: dict[str, str] = field(default_factory=dict)

    # ---- 能力判断 ----
    @property
    def arenas_ready(self) -> bool:
        return self.arenas is not None and callable(getattr(self.arenas, "list_arenas", None))

    @property
    def sessions_ready(self) -> bool:
        """会话需要引擎 + 场地 + 预设 + 策略库。"""
        return (
            self.match is not None
            and self.arenas_ready
            and self.profiles is not None
            and self.strategies is not None
        )

    @property
    def replay_ready(self) -> bool:
        return self.replay is not None

    @property
    def export_ready(self) -> bool:
        return (
            self.replay is not None
            and callable(getattr(self.replay, "export_replay_gif", None))
            and callable(getattr(self.replay, "export_replay_html", None))
        )

    def missing(self) -> list[str]:
        out = []
        for name in ("arenas", "profiles", "match", "replay", "strategies"):
            if getattr(self, name) is None:
                out.append(name)
        return out

    def replays_dir(self) -> Path:
        """回放目录：优先用 ``core.replay.replay_dir()``，否则 ``results/replays``。"""
        fn = getattr(self.replay, "replay_dir", None)
        if callable(fn):
            try:
                return Path(fn())
            except Exception:  # pragma: no cover - 防御
                pass
        return RESULTS_DIR / "replays"


def _try_import(module_name: str) -> tuple[Any | None, str | None]:
    try:
        return importlib.import_module(module_name), None
    except Exception as exc:  # noqa: BLE001 - 任何导入错误都应优雅降级
        return None, f"{type(exc).__name__}: {exc}"


def resolve_core_deps() -> CoreDeps:
    """解析 CORE/STRATEGIES 模块；缺失的模块记为 ``None`` 并记录错误原因。

    ``lite3_arena.strategies`` 是 Lead 冻结的包（只依赖 types/base），通常总是可用。
    """
    deps = CoreDeps()
    deps.strategies, err = _try_import("lite3_arena.strategies")
    if err:
        deps.errors["strategies"] = err
    for name, mod in (
        ("arenas", "lite3_arena.core.arenas"),
        ("profiles", "lite3_arena.core.profiles"),
        ("match", "lite3_arena.core.match"),
        ("replay", "lite3_arena.core.replay"),
    ):
        obj, err = _try_import(mod)
        setattr(deps, name, obj)
        if err:
            deps.errors[name] = err
    if not deps.sessions_ready:
        _LOG.warning(
            "Web 实时对局依赖尚未就绪：缺少 %s；%s",
            ", ".join(deps.missing()) or "<none>",
            "; ".join(f"{k}: {v}" for k, v in deps.errors.items()) or "无错误详情",
        )
    return deps


_PLUGIN_CACHE: dict[str, Any] | None = None


def load_plugin_strategies(deps: CoreDeps) -> dict[str, Any]:
    """加载内置策略 + 用户插件（启动时调用一次，失败不阻断服务）。

    同一进程内重复调用（例如测试里多次创建 WebApp）直接复用第一次结果，
    避免插件被重复注册触发"策略 id 重复"警告。
    """
    global _PLUGIN_CACHE
    if _PLUGIN_CACHE is not None:
        return {"loaded": list(_PLUGIN_CACHE["loaded"]),
                "errors": list(_PLUGIN_CACHE["errors"])}
    info: dict[str, Any] = {"loaded": [], "errors": []}
    strategies = deps.strategies
    if strategies is None:
        _PLUGIN_CACHE = info
        return info
    try:
        res = strategies.load_all(PLUGINS_DIR / "strategies")
        if isinstance(res, dict):
            info = {
                "loaded": list(res.get("loaded", [])),
                "errors": list(res.get("errors", [])),
            }
    except Exception as exc:  # noqa: BLE001
        info["errors"].append({"file": "<plugins>", "error": f"{type(exc).__name__}: {exc}"})
        _LOG.warning("加载用户策略插件失败: %s", exc)
    for err in info.get("errors", []):
        _LOG.warning("策略插件加载失败 %s: %s", err.get("file"), err.get("error"))
    _PLUGIN_CACHE = info
    return {"loaded": list(info["loaded"]), "errors": list(info["errors"])}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def _iso(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
    except Exception:  # pragma: no cover - 极端时间戳
        return ""


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{what} 必须是整数，不接受布尔值")
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{what} 必须是整数，得到 {value!r}") from None
    if not math.isfinite(f) or abs(f - round(f)) > 1e-9:
        raise ConfigError(f"{what} 必须是整数，得到 {value!r}")
    return int(round(f))


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise ConfigError(f"{what} 必须是数字，不接受布尔值")
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{what} 必须是数字，得到 {value!r}") from None
    if not math.isfinite(f):
        raise ConfigError(f"{what} 必须是有限数字")
    return f


def _parse_strategy_spec(value: Any, where: str) -> StrategySpec:
    """把 ``"id"`` / ``{"id":..,"params":{..}}`` 解析为 StrategySpec。"""
    if isinstance(value, str):
        sid = value.strip()
        if not sid:
            raise ConfigError(f"{where}.strategy 不能为空字符串")
        return StrategySpec(id=sid)
    if not isinstance(value, dict):
        raise ConfigError(f"{where}.strategy 必须是策略 id 字符串或 {{id, params}} 对象")
    sid = value.get("id") or value.get("strategy_id") or value.get("name")
    if not isinstance(sid, str) or not sid.strip():
        raise ConfigError(f"{where}.strategy 缺少非空 id 字段")
    params = value.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ConfigError(f"{where}.strategy.params 必须是对象")
    display = value.get("display_name", "")
    if not isinstance(display, str):
        display = str(display)
    return StrategySpec(id=sid.strip(), params=dict(params), display_name=display)


def _validate_strategy(spec: StrategySpec, where: str, deps: CoreDeps) -> None:
    """提前校验策略 id/参数（失败返回 400 而不是等引擎报错）。"""
    strategies = deps.strategies
    if strategies is None:
        raise CoreUnavailableError("策略库不可用（lite3_arena.strategies 导入失败）")
    try:
        strategy = strategies.create_strategy(spec)
    except KeyError as exc:
        raise ConfigError(f"{where} 策略不存在: {spec.id!r}") from exc
    except ValueError as exc:
        raise ConfigError(f"{where} 策略配置非法: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - 策略构造不应 500
        raise ConfigError(f"{where} 策略创建失败: {type(exc).__name__}: {exc}") from exc
    finally:
        pass
    close = getattr(strategy, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # pragma: no cover - 防御
            pass


def _parse_arena_value(value: Any, deps: CoreDeps) -> ArenaSpec:
    """解析 ``arena``：ArenaSpec 字典 / ``{"arena_id": "..."}`` / 场地 id 字符串。"""
    arenas = deps.arenas
    if arenas is None:
        raise CoreUnavailableError("场地库不可用（lite3_arena.core.arenas 导入失败）")

    if value is None:
        # 未指定 → 默认第一个预设场地
        try:
            presets = arenas.list_arenas()
        except Exception as exc:  # noqa: BLE001
            raise CoreUnavailableError(f"场地库读取失败: {exc}") from exc
        if not presets:
            raise ConfigError("request.arena 未指定，且场地库为空")
        return presets[0]

    if isinstance(value, ArenaSpec):
        return value

    if isinstance(value, str):
        return _get_arena_or_error(value, deps, "request.arena")

    if not isinstance(value, dict):
        raise ConfigError("request.arena 必须是场地对象、{\"arena_id\": ...} 或场地 id 字符串")

    if "arena_id" in value and len(value) <= 3:
        arena_id = value.get("arena_id")
        if not isinstance(arena_id, str) or not arena_id:
            raise ConfigError("request.arena.arena_id 必须是非空字符串")
        return _get_arena_or_error(arena_id, deps, "request.arena")

    if "polygon" in value:
        # 内联自定义场地：必须能构造 ArenaSpec（服务端不落盘）
        try:
            return ArenaSpec.from_dict(value)
        except (ValueError, TypeError, KeyError) as exc:
            raise ConfigError(f"request.arena 场地非法: {exc}") from exc

    arena_id = value.get("id")
    if isinstance(arena_id, str) and arena_id:
        return _get_arena_or_error(arena_id, deps, "request.arena")
    raise ConfigError("request.arena 缺少 arena_id / polygon 字段")


def _get_arena_or_error(arena_id: str, deps: CoreDeps, where: str) -> ArenaSpec:
    try:
        return deps.arenas.get_arena(arena_id)
    except KeyError as exc:
        raise ConfigError(f"{where} 场地不存在: {arena_id!r}") from exc
    except Exception as exc:  # noqa: BLE001
        raise CoreUnavailableError(f"场地库读取失败: {exc}") from exc


def _parse_preset(value: Any, getter_name: str, default: Any, deps: CoreDeps, where: str) -> Any:
    profiles = deps.profiles
    if profiles is None:
        raise CoreUnavailableError("预设档案不可用（lite3_arena.core.profiles 导入失败）")
    getter: Callable[[Any], Any] | None = getattr(profiles, getter_name, None)
    if not callable(getter):
        raise CoreUnavailableError(f"预设档案缺少 {getter_name}()")
    raw = default if value is None else value
    try:
        return getter(raw)
    except KeyError as exc:
        raise ConfigError(f"{where} 预设不存在: {raw!r}") from exc
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"{where} 预设非法: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise CoreUnavailableError(f"{where} 预设读取失败: {exc}") from exc


def _parse_agents(value: Any, deps: CoreDeps) -> tuple[AgentConfig, AgentConfig]:
    if not isinstance(value, list):
        raise ConfigError("request.agents 必须是长度为 2 的数组")
    if len(value) != 2:
        raise ConfigError(f"request.agents 必须恰好包含 2 只狗（当前 {len(value)} 个）")
    agents: list[AgentConfig] = []
    for idx, item in enumerate(value):
        where = f"request.agents[{idx}]"
        if isinstance(item, str):
            item = {"strategy": item}
        if not isinstance(item, dict):
            raise ConfigError(f"{where} 必须是对象")
        strategy_raw = item.get("strategy")
        if strategy_raw is None and ("id" in item or "strategy_id" in item):
            strategy_raw = item
        if strategy_raw is None:
            raise ConfigError(f"{where}.strategy 不能为空")
        spec = _parse_strategy_spec(strategy_raw, where)
        _validate_strategy(spec, where, deps)
        robot = _parse_preset(item.get("robot"), "get_robot", "lite3_factory", deps,
                              f"{where}.robot")
        sensor = _parse_preset(item.get("sensor"), "get_sensor", "realistic", deps,
                               f"{where}.sensor")
        display = item.get("display_name", "")
        if not isinstance(display, str):
            display = str(display)
        if not display:
            display = spec.display_name or spec.id
        agents.append(AgentConfig(strategy=spec, robot=robot, sensor=sensor,
                                  display_name=display))
    return agents[0], agents[1]


def build_match_config(payload: Any, deps: CoreDeps) -> tuple[MatchConfig, float]:
    """把 ``POST /api/session`` 请求体解析成 :class:`MatchConfig`。

    返回 ``(config, speed)``；非法输入抛 :class:`ConfigError`（HTTP 400）。
    """
    if not isinstance(payload, dict):
        raise ConfigError("请求体必须是 JSON object")

    arena = _parse_arena_value(payload.get("arena"), deps)
    agents = _parse_agents(payload.get("agents"), deps)
    rules = _parse_preset(payload.get("rules"), "get_rules", "official_corrected",
                          deps, "request.rules")
    spawn = _parse_preset(payload.get("spawn"), "get_spawn", "symmetric",
                          deps, "request.spawn")

    seed = payload.get("seed", 0)
    if seed is None:
        seed = 0
    seed = _as_int(seed, "request.seed")
    if seed < 0:
        raise ConfigError("request.seed 不能为负数")
    if seed > _MAX_SEED:
        raise ConfigError(f"request.seed 不能超过 {_MAX_SEED}")

    backend = str(payload.get("backend") or "planar").strip().lower()
    if backend not in BACKENDS:
        raise ConfigError(f"request.backend 非法: {backend!r}（可选 {'/'.join(BACKENDS)}）")

    speed = _as_float(payload.get("speed", DEFAULT_SPEED), "request.speed")
    if not (SPEED_MIN <= speed <= SPEED_MAX):
        raise ConfigError(
            f"request.speed 需在 [{SPEED_MIN}, {SPEED_MAX}] 之间（当前 {speed}）"
        )

    # 可选覆盖：dt / control_hz / viz_hz / record / max_sim_seconds / label
    overrides: dict[str, Any] = {}
    if payload.get("dt") is not None:
        overrides["dt"] = _as_float(payload.get("dt"), "request.dt")
    if payload.get("control_hz") is not None:
        overrides["control_hz"] = _as_float(payload.get("control_hz"), "request.control_hz")
    if payload.get("viz_hz") is not None:
        overrides["viz_hz"] = _as_float(payload.get("viz_hz"), "request.viz_hz")
    if payload.get("max_sim_seconds") is not None:
        overrides["max_sim_seconds"] = _as_float(
            payload.get("max_sim_seconds"), "request.max_sim_seconds")
    if payload.get("record") is not None:
        overrides["record"] = bool(payload.get("record"))
    if payload.get("label") is not None:
        overrides["label"] = str(payload.get("label"))

    label = overrides.pop("label", "")
    if not label:
        label = f"{agents[0].display_name}_vs_{agents[1].display_name}"

    try:
        config = MatchConfig(
            arena=arena,
            agents=agents,
            rules=rules,
            spawn=spawn,
            seed=seed,
            backend=backend,  # type: ignore[arg-type]
            label=label,
            **overrides,
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"对局配置非法: {exc}") from exc
    return config, speed


# ---------------------------------------------------------------------------
# SSE 订阅
# ---------------------------------------------------------------------------


class Subscription:
    """一个 SSE 客户端订阅：定长队列，满了丢最旧帧。"""

    __slots__ = ("session_id", "queue", "closed", "dropped", "created_at")

    def __init__(self, session_id: str, maxsize: int = SSE_QUEUE_SIZE) -> None:
        self.session_id = session_id
        self.queue: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=maxsize)
        self.closed = False
        self.dropped = 0
        self.created_at = time.time()

    def put(self, event: str, data: dict[str, Any]) -> None:
        if self.closed:
            return
        try:
            self.queue.put_nowait((event, data))
        except queue.Full:
            # 慢客户端：丢弃最旧一帧，再尝试放入最新帧
            self.dropped += 1
            try:
                self.queue.get_nowait()
            except queue.Empty:  # pragma: no cover - 竞态兜底
                pass
            try:
                self.queue.put_nowait((event, data))
            except queue.Full:  # pragma: no cover
                pass

    def close(self) -> None:
        self.closed = True

    def get(self, timeout: float) -> tuple[str, dict[str, Any]] | None:
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None


# ---------------------------------------------------------------------------
# 实时对局会话
# ---------------------------------------------------------------------------


def _empty_snapshot(config: MatchConfig) -> dict[str, Any]:
    """引擎尚未产出快照时的兜底（正常不会用到）。"""
    return {
        "t": 0.0,
        "status": "ready",
        "round_index": 0,
        "round_time_left": float(getattr(config.rules, "round_seconds", 0.0)),
        "scores": [0.0, 0.0],
        "dogs": [],
        "believed": [],
        "events": [],
        "result": None,
        "frame": None,
    }


class MatchSession:
    """一场实时对局：包装 MatchEngine + 后台步进线程 + SSE 广播。"""

    def __init__(
        self,
        session_id: str,
        config: MatchConfig,
        speed: float,
        deps: CoreDeps,
        *,
        exports_dir: Path | None = None,
    ) -> None:
        self.id = session_id
        self.config = config
        self.speed = float(speed)
        self.deps = deps
        self.exports_dir = Path(exports_dir) if exports_dir else PROJECT_ROOT / "exports"
        self.created_at = time.time()
        self.updated_at = self.created_at

        # 状态（受 _cond 保护）
        self._cond = threading.Condition(threading.RLock())
        self._status = "ready"  # ready|running|paused|match_end|error
        self._finished = False
        self._stop = False
        self._seq = 0
        self._sim_time = 0.0
        self._snapshot: Any = None
        self._pending_events: list[dict[str, Any]] = []
        self._result: Any = None
        self._replay: Any = None
        self._replay_path: Path | None = None
        self._replay_error: str = ""
        self._engine_error: str = ""
        self._human_input: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._human_last_input = 0.0
        self._human_zeroed = True
        self._base_sim_time = 0.0
        self._base_wall = time.perf_counter()
        self._last_broadcast = 0.0
        self._subs: set[Subscription] = set()
        self._thread: threading.Thread | None = None

        # 引擎（构造失败 → 向上抛；SessionManager 不注册半成品）
        self._engine = self._make_engine(config)
        self._human_indices = self._detect_human()
        self._reset_engine_state()

    # -- 构造辅助 ---------------------------------------------------------

    def _make_engine(self, config: MatchConfig) -> Any:
        match = self.deps.match
        if match is None:
            raise CoreUnavailableError(
                "核心引擎不可用（lite3_arena.core.match 尚未就绪），无法创建实时对局"
            )
        factory = getattr(match, "make_engine", None)
        try:
            if callable(factory):
                engine = factory(config)
            else:
                cls = getattr(match, "MatchEngine", None)
                if cls is None:
                    raise CoreUnavailableError(
                        "核心引擎缺少 make_engine()/MatchEngine（core.match 不完整）"
                    )
                engine = cls(config)
        except (ConfigError, CoreUnavailableError, BackendUnavailableError):
            raise
        except ValueError as exc:
            raise ConfigError(f"引擎配置非法: {exc}") from exc
        except RuntimeError as exc:
            message = str(exc)
            if "mujoco" in message.lower():
                raise BackendUnavailableError(f"MuJoCo 后端不可用: {message}") from exc
            raise CoreUnavailableError(f"引擎初始化失败: {message}") from exc
        except Exception as exc:  # noqa: BLE001
            raise CoreUnavailableError(
                f"引擎初始化失败: {type(exc).__name__}: {exc}"
            ) from exc
        if engine is None:
            raise CoreUnavailableError("引擎工厂返回了 None")
        return engine

    def _detect_human(self) -> list[int]:
        indices: list[int] = []
        try:
            strategies = getattr(self._engine, "strategies", ()) or ()
        except Exception:  # pragma: no cover - 防御
            strategies = ()
        for idx, strategy in enumerate(strategies):
            if isinstance(strategy, ExternalControlStrategy):
                indices.append(idx)
        return indices

    def _reset_engine_state(self) -> None:
        """调用 engine.reset() 并回到 ready 状态（在持锁或构造期调用）。"""
        try:
            snap = self._engine.reset()
        except Exception as exc:  # noqa: BLE001
            raise CoreUnavailableError(f"引擎 reset 失败: {type(exc).__name__}: {exc}") from exc
        if snap is None:
            try:
                snap = self._engine.snapshot()
            except Exception:  # pragma: no cover - 防御
                snap = None
        self._snapshot = snap
        self._sim_time = float(getattr(snap, "t", 0.0) or 0.0)
        self._pending_events = []
        self._result = None
        self._replay = None
        self._replay_path = None
        self._replay_error = ""
        self._engine_error = ""
        self._status = "ready"
        self._finished = False
        self._base_sim_time = 0.0
        self._base_wall = time.perf_counter()
        self._last_broadcast = 0.0
        self._human_input = (0.0, 0.0, 0.0)
        self._human_last_input = 0.0
        self._human_zeroed = True
        self.updated_at = time.time()

    # -- 后台线程 ---------------------------------------------------------

    def _ensure_thread_locked(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._run, name=f"lite3-session-{self.id}", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:  # pragma: no cover - 线程主体，通过 HTTP 层测试覆盖
        dt = float(self.config.dt)
        viz_period = 1.0 / max(float(self.config.viz_hz), 1e-6)
        try:
            while True:
                with self._cond:
                    if self._stop:
                        return
                    if self._status != "running":
                        self._cond.wait(0.2)
                        continue
                    speed = self.speed
                    base_sim = self._base_sim_time
                    base_wall = self._base_wall
                now = time.perf_counter()
                target = base_sim + (now - base_wall) * speed
                ahead = target - self._sim_time
                if ahead < dt * 0.5:
                    time.sleep(0.002)
                    continue
                steps = int(ahead / dt)
                steps = max(1, min(steps, MAX_CATCHUP_STEPS))

                events: list[dict[str, Any]] = []
                finished = False
                failure: Exception | None = None
                with self._cond:
                    if self._stop or self._status != "running":
                        continue
                    self._apply_human_watchdog_locked(now)
                    for _ in range(steps):
                        try:
                            snap = self._engine.step()
                        except Exception as exc:  # noqa: BLE001
                            failure = exc
                            break
                        if snap is None:
                            continue
                        self._accept_snapshot_locked(snap)
                        snap_events = getattr(snap, "events", None) or ()
                        if snap_events:
                            events.extend(list(snap_events))
                        if bool(getattr(self._engine, "finished", False)):
                            finished = True
                            break
                    self.updated_at = time.time()
                if failure is not None:
                    self._fail(failure)
                    return
                if events:
                    self._publish_engine_events(events)
                if finished:
                    self._finish()
                    return
                now2 = time.perf_counter()
                if now2 - self._last_broadcast >= viz_period:
                    self.broadcast_snapshot()
        except Exception as exc:  # noqa: BLE001 - 线程兜底，绝不让异常无声消失
            _LOG.exception("会话 %s 后台线程异常", self.id)
            self._fail(exc)

    def _accept_snapshot_locked(self, snap: Any) -> None:
        self._snapshot = snap
        t = getattr(snap, "t", None)
        if t is not None:
            try:
                self._sim_time = float(t)
            except (TypeError, ValueError):  # pragma: no cover
                pass
        events = getattr(snap, "events", None) or ()
        if events:
            self._pending_events.extend(events)
            if len(self._pending_events) > 500:
                del self._pending_events[: len(self._pending_events) - 500]
        self.updated_at = time.time()

    def _publish_engine_events(self, events: list[dict[str, Any]]) -> None:
        """把回合计分事件转成 SSE 的 round_end（match_end 由 _finish 统一发）。"""
        for event in events:
            if not isinstance(event, dict):
                continue
            if event.get("type") != "round_end":
                continue
            self._publish(
                "round_end",
                {
                    "round_index": int(event.get("data", {}).get(
                        "round_index", self._round_index())),
                    "outcome": str(event.get("data", {}).get("outcome", "")),
                    "points": list(event.get("data", {}).get("points", [0, 0])),
                    "reason": str(event.get("text", "") or event.get("data", {}).get("reason", "")),
                },
            )

    def _round_index(self) -> int:
        try:
            return int(getattr(self._snapshot, "round_index", 0))
        except Exception:  # pragma: no cover
            return 0

    # -- 广播 -------------------------------------------------------------

    def _publish(self, event: str, data: dict[str, Any]) -> None:
        with self._cond:
            subs = list(self._subs)
        for sub in subs:
            sub.put(event, data)

    def _snapshot_dict_locked(self, override_status: bool = False) -> dict[str, Any] | None:
        snap = self._snapshot
        if snap is None:
            return None
        try:
            data = snap.to_dict() if hasattr(snap, "to_dict") else None
        except Exception:  # noqa: BLE001 - 引擎实现异常不应拖垮 SSE
            _LOG.warning("会话 %s 快照序列化失败", self.id, exc_info=True)
            data = None
        if not isinstance(data, dict):
            data = _empty_snapshot(self.config)
        if override_status:
            data["status"] = self._status
        return data

    def broadcast_snapshot(self, force: bool = False) -> None:
        """把最新快照广播给所有 SSE 订阅者（约 viz_hz 频率）。

        队列满的订阅者会丢帧（见 :class:`Subscription`），不会阻塞仿真线程。
        """
        now = time.perf_counter()
        viz_period = 1.0 / max(float(self.config.viz_hz), 1e-6)
        with self._cond:
            if not force and now - self._last_broadcast < viz_period:
                return
            self._last_broadcast = now
            payload = self._snapshot_dict_locked(override_status=True)
            if payload is None:
                return
            self._seq += 1
            subs = list(self._subs)
        for sub in subs:
            sub.put("snapshot", payload)

    # -- 控制动作 ---------------------------------------------------------

    def _require_usable_locked(self, action: str) -> None:
        if self._status == "error":
            raise SessionStateError(
                f"会话已因引擎异常结束，无法 {action}；请先 reset"
                + (f"（{self._engine_error}）" if self._engine_error else "")
            )
        if self._finished or self._status == "match_end":
            raise SessionStateError(f"对局已结束，无法 {action}；请先 reset")

    def start(self) -> dict[str, Any]:
        with self._cond:
            self._require_usable_locked("start")
            if self._status != "running":
                self._base_sim_time = self._sim_time
                self._base_wall = time.perf_counter()
                self._status = "running"
                self._ensure_thread_locked()
                self._cond.notify_all()
                self.updated_at = time.time()
        self.broadcast_snapshot(force=True)
        return self.control_result()

    def pause(self) -> dict[str, Any]:
        with self._cond:
            if self._status == "running":
                self._status = "paused"
                self._cond.notify_all()
                self.updated_at = time.time()
        self.broadcast_snapshot(force=True)
        return self.control_result()

    def resume(self) -> dict[str, Any]:
        with self._cond:
            self._require_usable_locked("resume")
            if self._status != "running":
                self._base_sim_time = self._sim_time
                self._base_wall = time.perf_counter()
                self._status = "running"
                self._ensure_thread_locked()
                self._cond.notify_all()
                self.updated_at = time.time()
        self.broadcast_snapshot(force=True)
        return self.control_result()

    def step(self, count: int = 1) -> dict[str, Any]:
        """单步：推进 ``count`` 个控制周期（仅 ready/paused 下有效）。"""
        count = max(1, min(int(count), 200))
        control_steps = max(
            1, int(round((1.0 / max(self.config.control_hz, 1e-6)) / self.config.dt))
        )
        with self._cond:
            if self._status == "running":
                raise SessionStateError("对局正在运行，请先 pause 再单步")
            self._require_usable_locked("step")
            self._status = "paused"
            self._cond.notify_all()
            finished = False
            for _ in range(control_steps * count):
                try:
                    snap = self._engine.step()
                except Exception as exc:  # noqa: BLE001
                    self._status = "error"
                    self._engine_error = f"{type(exc).__name__}: {exc}"
                    self._cond.notify_all()
                    raise SessionStateError(f"引擎推进失败: {self._engine_error}") from exc
                if snap is not None:
                    self._accept_snapshot_locked(snap)
                if bool(getattr(self._engine, "finished", False)):
                    finished = True
                    break
            if not finished:
                self._status = "paused"
            self.updated_at = time.time()
        if finished:
            self._finish()
        else:
            self.broadcast_snapshot(force=True)
        return self.control_result()

    def reset(self) -> dict[str, Any]:
        with self._cond:
            # 先冻结线程，再 reset 引擎，避免并发
            self._status = "paused"
            self._cond.notify_all()
            try:
                snap = self._engine.reset()
            except Exception as exc:  # noqa: BLE001
                raise CoreUnavailableError(f"引擎 reset 失败: {exc}") from exc
            if snap is None:
                try:
                    snap = self._engine.snapshot()
                except Exception:  # pragma: no cover
                    snap = None
            self._snapshot = snap
            self._sim_time = float(getattr(snap, "t", 0.0) or 0.0)
            self._pending_events = []
            self._result = None
            self._replay = None
            self._replay_path = None
            self._replay_error = ""
            self._engine_error = ""
            self._finished = False
            self._status = "ready"
            self._base_sim_time = 0.0
            self._base_wall = time.perf_counter()
            self._human_input = (0.0, 0.0, 0.0)
            self._human_last_input = 0.0
            self._human_zeroed = True
            self._apply_external_input_locked(0.0, 0.0, 0.0)
            self.updated_at = time.time()
        self.broadcast_snapshot(force=True)
        return self.control_result()

    def set_speed(self, value: Any) -> dict[str, Any]:
        speed = _as_float(value, "speed")
        if not (SPEED_MIN <= speed <= SPEED_MAX):
            raise ConfigError(
                f"speed 需在 [{SPEED_MIN}, {SPEED_MAX}] 之间（当前 {speed}）"
            )
        with self._cond:
            if self._status == "running":
                # 重新锚定，避免变速瞬间跳帧
                self._base_sim_time = self._sim_time
                self._base_wall = time.perf_counter()
            self.speed = speed
            self.updated_at = time.time()
        self.broadcast_snapshot(force=True)
        return self.control_result()

    def set_seed(self, value: Any) -> dict[str, Any]:
        seed = _as_int(value, "seed")
        if seed < 0 or seed > _MAX_SEED:
            raise ConfigError(f"seed 需在 [0, {_MAX_SEED}] 之间")
        with self._cond:
            if self._status == "running":
                raise SessionStateError("请先 pause/reset 后再修改种子")
            new_config = MatchConfig.from_dict(self.config.to_dict())
            new_config.seed = seed
            old_engine = self._engine
            engine = self._make_engine(new_config)
            self._engine = engine
            self.config = new_config
            self._human_indices = self._detect_human()
            try:
                snap = engine.reset()
            except Exception as exc:  # noqa: BLE001
                self._engine = old_engine
                self.config = self.config
                raise CoreUnavailableError(f"新种子引擎 reset 失败: {exc}") from exc
            self._snapshot = snap
            self._sim_time = float(getattr(snap, "t", 0.0) or 0.0)
            self._pending_events = []
            self._result = None
            self._replay = None
            self._replay_path = None
            self._replay_error = ""
            self._engine_error = ""
            self._finished = False
            self._status = "ready"
            self._base_sim_time = 0.0
            self._base_wall = time.perf_counter()
            self.updated_at = time.time()
            close = getattr(old_engine, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover
                    pass
        self.broadcast_snapshot(force=True)
        return self.control_result()

    # -- 真人输入 ---------------------------------------------------------

    def set_input(self, vx: Any, vy: Any, wz: Any) -> dict[str, Any]:
        values = (
            _as_float(vx, "vx"),
            _as_float(vy, "vy"),
            _as_float(wz, "wz"),
        )
        with self._cond:
            if not self._human_indices:
                # 没有真人策略：忽略输入（契约返回 ok:true，保持前端简单）
                _LOG.debug("会话 %s 收到真人输入，但本会话没有 ExternalControlStrategy", self.id)
                return {"ok": True}
            if self._finished or self._status == "error":
                raise SessionStateError("对局已结束，无法输入")
            self._human_input = values
            self._human_last_input = time.perf_counter()
            self._human_zeroed = False
            self._apply_external_input_locked(*values)
            self.updated_at = time.time()
        return {"ok": True}

    def _apply_external_input_locked(self, vx: float, vy: float, wz: float) -> None:
        if not self._human_indices:
            return
        try:
            strategies = getattr(self._engine, "strategies", ()) or ()
        except Exception:  # pragma: no cover
            strategies = ()
        for idx in self._human_indices:
            if idx >= len(strategies):
                continue
            strategy = strategies[idx]
            if not isinstance(strategy, ExternalControlStrategy):
                continue
            robot = self.config.agents[idx].robot
            cvx = min(max(vx, float(robot.vx_min)), float(robot.vx_max))
            cvy = min(max(vy, -float(robot.vy_max)), float(robot.vy_max))
            cwz = min(max(wz, -float(robot.wz_max)), float(robot.wz_max))
            try:
                strategy.set_external_input(cvx, cvy, cwz)
            except Exception:  # noqa: BLE001 - 真人策略实现异常不应中断对局
                _LOG.warning("会话 %s 写入真人输入失败", self.id, exc_info=True)

    def _apply_human_watchdog_locked(self, now: float) -> None:
        """看门狗：真人输入断流后自动回零（避免"遥控器断线一直跑"）。"""
        if not self._human_indices or self._human_zeroed:
            return
        if now - self._human_last_input <= HUMAN_INPUT_TIMEOUT_S:
            return
        self._human_zeroed = True
        self._human_input = (0.0, 0.0, 0.0)
        self._apply_external_input_locked(0.0, 0.0, 0.0)

    # -- 结束/失败 --------------------------------------------------------

    def _finish(self) -> None:
        with self._cond:
            self._status = "match_end"
            self._finished = True
            self.updated_at = time.time()
            result = None
            try:
                result = getattr(self._engine, "result", None)
            except Exception:  # pragma: no cover - 防御
                result = None
            self._result = result
            if result is not None:
                elapsed = getattr(result, "elapsed_sim_s", None)
                if elapsed is not None:
                    try:
                        self._sim_time = float(elapsed)
                    except (TypeError, ValueError):  # pragma: no cover
                        pass
        replay = None
        try:
            replay = self._engine.build_replay()
        except Exception as exc:  # noqa: BLE001
            self._replay_error = f"{type(exc).__name__}: {exc}"
            _LOG.warning("会话 %s 生成回放失败: %s", self.id, self._replay_error)
        with self._cond:
            self._replay = replay
        if replay is not None:
            self._save_replay_auto(replay)
        self.broadcast_snapshot(force=True)
        result_dict = None
        if self._result is not None:
            try:
                result_dict = self._result.to_dict()
            except Exception:  # pragma: no cover
                result_dict = None
        self._publish("match_end", {"result": result_dict})

    def _save_replay_auto(self, replay: Any) -> None:
        replay_mod = self.deps.replay
        if replay_mod is None:
            return
        save_auto = getattr(replay_mod, "save_replay_auto", None)
        if not callable(save_auto):
            return
        try:
            path = Path(save_auto(replay))
        except Exception as exc:  # noqa: BLE001 - 自动保存失败不影响对局
            _LOG.warning("会话 %s 自动保存回放失败: %s", self.id, exc)
            return
        self._replay_path = path
        replay_id = str(getattr(replay, "replay_id", "") or path.stem)
        try:
            replay.replay_id = replay_id
        except Exception:  # pragma: no cover - Replay 为普通 dataclass，可赋值
            pass
        if self._result is not None:
            try:
                if not getattr(self._result, "replay_id", None):
                    self._result.replay_id = replay_id
            except Exception:  # pragma: no cover
                pass

    def _fail(self, exc: BaseException) -> None:
        message = f"{type(exc).__name__}: {exc}"
        _LOG.error("会话 %s 引擎异常: %s", self.id, message)
        with self._cond:
            self._status = "error"
            self._engine_error = message
            self._finished = False
            self.updated_at = time.time()
            self._cond.notify_all()
        self._publish("error", {"code": "internal", "message": f"仿真引擎异常: {message}"})
        self.broadcast_snapshot(force=True)

    # -- 订阅 -------------------------------------------------------------

    def subscribe(self, maxsize: int = SSE_QUEUE_SIZE) -> Subscription:
        sub = Subscription(self.id, maxsize=maxsize)
        with self._cond:
            self._subs.add(sub)
            self.updated_at = time.time()
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        sub.close()
        with self._cond:
            self._subs.discard(sub)

    @property
    def subscriber_count(self) -> int:
        with self._cond:
            return len(self._subs)

    # -- 查询 -------------------------------------------------------------

    def _result_dict(self) -> dict[str, Any] | None:
        result = self._result
        if result is None:
            return None
        try:
            return result.to_dict()
        except Exception:  # pragma: no cover
            return None

    def info_dict(self) -> dict[str, Any]:
        """``GET /api/session/<id>`` 的响应体（形状冻结，见 DESIGN §10.2.1）。"""
        with self._cond:
            return {
                "session_id": self.id,
                "status": self._status,
                "speed": self.speed,
                "config": self.config.to_dict(),
                "snapshot": self._snapshot_dict_locked(),
                "finished": bool(self._finished or self._status in ("match_end", "error")),
                "human": bool(self._human_indices),
                "result": self._result_dict(),
            }

    def state_dict(self) -> dict[str, Any]:
        """``GET /api/session/<id>/state`` 的响应体（轻量轮询用）。"""
        with self._cond:
            return {
                "session_id": self.id,
                "status": self._status,
                "snapshot": self._snapshot_dict_locked(),
                "finished": bool(self._finished or self._status in ("match_end", "error")),
                "speed": self.speed,
            }

    def control_result(self) -> dict[str, Any]:
        with self._cond:
            return {"ok": True, "status": self._status, "speed": self.speed}

    def summary(self) -> dict[str, Any]:
        """会话列表用的精简信息。"""
        with self._cond:
            return {
                "session_id": self.id,
                "status": self._status,
                "speed": self.speed,
                "finished": bool(self._finished or self._status in ("match_end", "error")),
                "human": bool(self._human_indices),
                "sim_time": self._sim_time,
                "label": self.config.label,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "subscribers": len(self._subs),
            }

    def result_dict(self) -> dict[str, Any]:
        with self._cond:
            if self._status == "error":
                raise SessionStateError(f"对局异常结束，没有可用结果: {self._engine_error}")
            if not self._finished and self._status != "match_end":
                raise SessionStateError("对局尚未结束，结果不可用")
            result = self._result
        if result is None:
            raise SessionStateError("引擎没有返回对局结果")
        return result.to_dict()

    def replay_dict(self) -> dict[str, Any]:
        with self._cond:
            if self._status == "error":
                raise SessionStateError(f"对局异常结束，没有回放: {self._engine_error}")
            if not self._finished and self._status != "match_end":
                raise SessionStateError("对局尚未结束，回放不可用")
            replay = self._replay
        if replay is None:
            replay = self._ensure_replay()
        try:
            data = replay.to_dict()
        except Exception as exc:  # noqa: BLE001
            raise SessionExportError(f"回放序列化失败: {exc}") from exc
        if isinstance(data, dict):
            if not data.get("replay_id"):
                data["replay_id"] = self.replay_id()
            if not data.get("created_at"):
                data["created_at"] = _iso(self.created_at)
        return data

    def _ensure_replay(self) -> Any:
        with self._cond:
            if self._replay is not None:
                return self._replay
        try:
            replay = self._engine.build_replay()
        except Exception as exc:  # noqa: BLE001
            raise SessionExportError(f"无法生成回放: {type(exc).__name__}: {exc}") from exc
        if replay is None:
            raise SessionExportError("引擎返回了空回放")
        self._save_replay_auto(replay)
        with self._cond:
            self._replay = replay
        return replay

    def replay_id(self) -> str:
        with self._cond:
            replay = self._replay
        rid = str(getattr(replay, "replay_id", "") or "") if replay is not None else ""
        if rid:
            return rid
        if self._replay_path is not None:
            return self._replay_path.stem
        return self.id

    @property
    def engine_error(self) -> str:
        with self._cond:
            return self._engine_error

    # -- 导出 -------------------------------------------------------------

    def export(self, fmt: Any) -> dict[str, Any]:
        """导出回放为 json/gif/html，返回 ``{"ok","url","path"}``。"""
        if not isinstance(fmt, str):
            raise ConfigError("request.format 必须是字符串")
        fmt = fmt.strip().lower()
        if fmt not in ("json", "gif", "html"):
            raise ConfigError(f"request.format 非法: {fmt!r}（可选 json/gif/html）")
        with self._cond:
            if self._status == "error":
                raise SessionStateError(f"对局异常结束，无法导出: {self._engine_error}")
            if not self._finished and self._status != "match_end":
                raise SessionStateError("对局尚未结束，无法导出")
        replay = self._ensure_replay()
        try:
            self.exports_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise SessionExportError(f"无法创建导出目录 {self.exports_dir}: {exc}") from exc
        safe_id = _safe_filename(self.id)
        replay_id = _safe_filename(self.replay_id()) or safe_id
        base = f"session_{safe_id}_{replay_id}"
        try:
            if fmt == "json":
                path = self.exports_dir / f"{base}.json"
                path.write_text(
                    json.dumps(replay.to_dict(), ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            elif fmt == "gif":
                exporter = getattr(self.deps.replay, "export_replay_gif", None)
                if not callable(exporter):
                    raise SessionExportError(
                        "GIF 导出不可用：缺少 core.replay.export_replay_gif（或未安装 Pillow）"
                    )
                path = Path(exporter(replay, self.exports_dir / f"{base}.gif"))
            else:
                exporter = getattr(self.deps.replay, "export_replay_html", None)
                if not callable(exporter):
                    raise SessionExportError(
                        "HTML 导出不可用：缺少 core.replay.export_replay_html"
                    )
                path = Path(exporter(replay, self.exports_dir / f"{base}.html"))
        except SessionExportError:
            raise
        except ImportError as exc:
            raise SessionExportError(f"导出 {fmt} 失败（缺少依赖）: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - 导出实现异常 → 503 可重试
            raise SessionExportError(
                f"导出 {fmt} 失败: {type(exc).__name__}: {exc}"
            ) from exc
        if not path.is_absolute():
            path = path.resolve()
        if not path.exists():
            raise SessionExportError(f"导出器未生成文件: {path}")
        return {"ok": True, "url": f"/exports/{path.name}", "path": str(path)}

    # -- 生命周期 ---------------------------------------------------------

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
            subs = list(self._subs)
            self._subs.clear()
        for sub in subs:
            sub.close()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        close = getattr(self._engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # pragma: no cover
                pass


def _safe_filename(text: str) -> str:
    keep = []
    for ch in str(text):
        if ch.isalnum() or ch in ("-", "_", "."):
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep).strip("._") or "session"


# ---------------------------------------------------------------------------
# 会话管理器
# ---------------------------------------------------------------------------


class SessionManager:
    """管理所有实时对局会话（创建/查询/过期清理/优雅关闭）。"""

    def __init__(
        self,
        deps: CoreDeps,
        *,
        exports_dir: Path | None = None,
        max_sessions: int = MAX_SESSIONS,
        finished_ttl: float = FINISHED_SESSION_TTL_S,
        ready_ttl: float = READY_SESSION_TTL_S,
    ) -> None:
        self.deps = deps
        self.exports_dir = Path(exports_dir) if exports_dir else PROJECT_ROOT / "exports"
        self.max_sessions = int(max_sessions)
        self.finished_ttl = float(finished_ttl)
        self.ready_ttl = float(ready_ttl)
        self._lock = threading.RLock()
        self._sessions: dict[str, MatchSession] = {}
        self._last_sweep = 0.0
        self._closed = False

    # -- 创建/查询 ---------------------------------------------------------

    def create(self, payload: Any) -> MatchSession:
        if self._closed:
            raise CoreUnavailableError("服务正在关闭")
        if not self.deps.sessions_ready:
            missing = ", ".join(self.deps.missing()) or "核心模块"
            raise CoreUnavailableError(
                f"实时对局功能不可用：缺少 {missing}（请等待 CORE/STRATEGIES 模块就绪后重启服务）"
            )
        config, speed = build_match_config(payload, self.deps)
        with self._lock:
            self._sweep_locked()
            if len(self._sessions) >= self.max_sessions:
                raise SessionLimitError(
                    f"同时存在的会话已达上限（{self.max_sessions}），请先关闭旧会话或等待过期清理"
                )
            session_id = f"s_{secrets.token_hex(8)}"
            session = MatchSession(
                session_id, config, speed, self.deps, exports_dir=self.exports_dir
            )
            self._sessions[session_id] = session
        _LOG.info("创建会话 %s: %s @ %s（seed=%s, speed=%s, backend=%s）",
                  session_id, config.label, config.arena.id, config.seed, speed,
                  config.backend)
        return session

    def get(self, session_id: str) -> MatchSession:
        with self._lock:
            self._sweep_locked()
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def remove(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            return False
        session.close()
        _LOG.info("会话 %s 已移除", session_id)
        return True

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            self._sweep_locked()
            sessions = list(self._sessions.values())
        return [s.summary() for s in sessions]

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    # -- 过期清理 ---------------------------------------------------------

    def _sweep_locked(self) -> None:
        now = time.time()
        if now - self._last_sweep < 30.0:
            return
        self._last_sweep = now
        expired: list[str] = []
        for sid, session in self._sessions.items():
            summary = session.summary()
            status = summary["status"]
            idle = now - float(summary["updated_at"] or now)
            if status in ("match_end", "error") and idle > self.finished_ttl:
                expired.append(sid)
            elif status == "ready" and idle > self.ready_ttl:
                expired.append(sid)
        for sid in expired:
            session = self._sessions.pop(sid, None)
            if session is not None:
                session.close()
                _LOG.info("会话 %s 过期，已清理", sid)

    def sweep_now(self) -> int:
        """立即清理过期会话（测试/维护用），返回清理数量。"""
        with self._lock:
            self._last_sweep = 0.0
            before = len(self._sessions)
            self._sweep_locked()
            return before - len(self._sessions)

    # -- 关闭 -------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._closed = True
            sessions = list(self._sessions.values())
            self._sessions.clear()
        for session in sessions:
            try:
                session.close()
            except Exception:  # pragma: no cover - 关闭期兜底
                _LOG.warning("关闭会话失败", exc_info=True)

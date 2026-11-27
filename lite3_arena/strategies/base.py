"""策略基类、参数 schema、注册表与插件加载（冻结契约）。

策略作者只需关心三件事：

1. 继承 :class:`Strategy`，定义类属性 ``id`` / ``name`` / ``description`` / ``params_schema``；
2. 实现 ``act(self, obs) -> Action``，返回机体速度指令 ``(vx, vy, wz)``；
3. 用 ``@register_strategy`` 注册（内置策略）或把文件放进 ``plugins/strategies/``（用户插件）。

最小模板（可直接复制）::

    from lite3_arena.strategies.base import Strategy, register_strategy
    from lite3_arena.core.types import Action, Observation, ParamSpec

    @register_strategy
    class MyStrategy(Strategy):
        id = "my_strategy"
        name = "我的策略"
        description = "始终朝对手前进"
        params_schema = (
            ParamSpec("speed", "前进速度", "float", 0.8, 0.0, 1.2, 0.05),
        )

        def act(self, obs: Observation) -> Action:
            if obs.opponent is None:
                return Action(vx=0.0, vy=0.0, wz=0.6)  # 搜索
            b = obs.bearing_to_opponent()
            return Action(vx=self.params["speed"], vy=0.0, wz=max(-1.5, min(1.5, 2.0 * b)))

约束：
- 策略**不得**导入 ``lite3_arena.core.match`` 等引擎内部模块，也不得试图读取真实状态；
  允许导入 ``lite3_arena.core.types`` 与本模块。
- 同一策略类会被实例化为两只狗，对象内部状态互不共享；``reset()`` 负责清空状态。
- 策略内部随机数请用 :func:`make_rng`（基于 ``ctx.seed``）以保证可复现。
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable

from lite3_arena.strategies.catalog import catalog_for
from lite3_arena.core.types import (
    Action,
    ArenaSpec,
    MatchContext,
    Observation,
    ParamSpec,
    RobotProfile,
    StrategySpec,
    to_dict,
)

logger = logging.getLogger("lite3_arena.strategies")

__all__ = [
    "Strategy",
    "ExternalControlStrategy",
    "register_strategy",
    "list_strategies",
    "create_strategy",
    "strategy_meta",
    "strategy_meta_by_id",
    "resolve_display_name",
    "register_builtin",
    "load_plugins",
    "load_all",
    "ensure_builtins_loaded",
    "make_rng",
    "clamp",
    "ParamSpec",
    "StrategySpec",
]


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def clamp(x: float, lo: float, hi: float) -> float:
    """把 ``x`` 限制到 [lo, hi]。"""
    return lo if x < lo else (hi if x > hi else x)


def make_rng(seed: int, salt: int = 0) -> Any:
    """基于 match seed 生成确定性的 numpy Generator：``make_rng(ctx.seed, salt)``。"""
    import numpy as np

    ss = np.random.SeedSequence([int(seed) & 0x7FFFFFFF, int(salt) & 0x7FFFFFFF])
    return np.random.default_rng(ss)


# ---------------------------------------------------------------------------
# 策略基类
# ---------------------------------------------------------------------------


class Strategy:
    """所有策略的基类。"""

    #: 全局唯一 id（snake_case）
    id: str = ""
    #: 中文显示名
    name: str = ""
    #: 一句话说明（玩法定位）
    description: str = ""
    #: 标签，用于 UI 分组 / 实验筛选
    tags: tuple[str, ...] = ()
    #: 参数 schema
    params_schema: tuple[ParamSpec, ...] = ()

    def __init__(self, **params: Any) -> None:
        self.params: dict[str, Any] = resolve_params(type(self), params)

    # ---- 生命周期 ----
    def reset(self, ctx: MatchContext) -> None:
        """每个回合开始时调用；默认无状态，覆盖此方法清空内部状态。"""

    def act(self, obs: Observation) -> Action:  # pragma: no cover - 抽象
        raise NotImplementedError(f"{type(self).__name__}.act() 未实现")

    def close(self) -> None:
        """释放资源（可选）。"""

    # ---- 便捷 ----
    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<{type(self).__name__} id={self.id!r} params={self.params!r}>"

    def param(self, key: str) -> Any:
        """读取参数（不存在则抛 KeyError）。"""
        return self.params[key]

    def to_spec(self, display_name: str = "") -> StrategySpec:
        return StrategySpec(id=self.id, params=dict(self.params),
                            display_name=display_name or self.name)


class ExternalControlStrategy(Strategy):
    """支持外部实时输入覆盖的策略基类（真人键盘 / 遥控 / 上层程序）。

    Web 后端会检测 ``isinstance(strategy, ExternalControlStrategy)`` 并调用
    :meth:`set_external_input` 把前端输入写进去。
    """

    def set_external_input(self, vx: float, vy: float, wz: float) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------


def _coerce_param(spec: ParamSpec, value: Any) -> Any:
    t = spec.type
    if t == "float":
        v = float(value)
        if spec.min is not None:
            v = max(spec.min, v)
        if spec.max is not None:
            v = min(spec.max, v)
        return v
    if t == "int":
        v = int(round(float(value)))
        if spec.min is not None:
            v = max(int(spec.min), v)
        if spec.max is not None:
            v = min(int(spec.max), v)
        return v
    if t == "bool":
        return bool(value)
    if t == "choice":
        choices = tuple(spec.choices or ())
        if str(value) not in choices:
            raise ValueError(f"参数 {spec.key!r} 取值 {value!r} 不在 {choices!r} 中")
        return str(value)
    raise ValueError(f"未知参数类型 {t!r}")


def resolve_params(cls: type[Strategy], raw: dict[str, Any]) -> dict[str, Any]:
    """按 ``params_schema`` 合并默认值 + 校验/裁剪用户参数。"""
    schema = tuple(getattr(cls, "params_schema", ()))
    by_key = {s.key: s for s in schema}
    if len(by_key) != len(schema):
        raise ValueError(f"{cls.__name__}.params_schema 存在重复 key")
    unknown = set(raw) - set(by_key)
    if unknown:
        raise ValueError(
            f"{cls.__name__} 不认识参数 {sorted(unknown)}；可用参数：{sorted(by_key)}"
        )
    out: dict[str, Any] = {}
    for s in schema:
        out[s.key] = _coerce_param(s, raw.get(s.key, s.default))
    return out


# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, type[Strategy]] = {}
_BUILTINS_LOADED = False
_LOAD_ERRORS: list[str] = []


def register_strategy(cls: type[Strategy]) -> type[Strategy]:
    """类装饰器：注册策略并做静态校验。重复 id 抛 ValueError。"""
    if not isinstance(cls, type) or not issubclass(cls, Strategy):
        raise TypeError("@register_strategy 只能用于 Strategy 子类")
    sid = getattr(cls, "id", "")
    if not sid:
        raise ValueError(f"{cls.__name__} 缺少 id")
    if not getattr(cls, "name", ""):
        raise ValueError(f"{cls.__name__} 缺少 name")
    if sid in _REGISTRY and _REGISTRY[sid] is not cls:
        raise ValueError(f"策略 id 重复: {sid!r}（已注册 {_REGISTRY[sid].__name__}）")
    schema = tuple(getattr(cls, "params_schema", ()))
    keys = [s.key for s in schema]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{cls.__name__}.params_schema 存在重复 key")
    env = getattr(cls, "params_schema", ())
    for s in env:
        if s.type in ("float", "int") and s.min is not None and s.max is not None:
            if float(s.default) < s.min or float(s.default) > s.max:
                raise ValueError(f"{cls.__name__} 参数 {s.key} 默认值超出范围")
    _REGISTRY[sid] = cls
    return cls


# 兼容别名（部分策略作者习惯写法）
register_builtin = register_strategy


def ensure_builtins_loaded() -> None:
    """第一次需要时导入内置策略包，触发 ``@register_strategy``。"""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    try:
        importlib.import_module("lite3_arena.strategies.builtins")
    except Exception:  # pragma: no cover - 开发期允许内置包暂缺
        _LOAD_ERRORS.append("内置策略包加载失败:\n" + traceback.format_exc())


def load_plugins(directory: str | Path, strict: bool = False) -> dict[str, Any]:
    """加载用户插件目录下所有 ``*.py``（按文件名排序，跳过 ``_`` 开头）。

    返回 ``{"loaded": [策略 id...], "errors": [{"file":..., "error":...}]}``。
    """
    result: dict[str, Any] = {"loaded": [], "errors": []}
    root = Path(directory)
    if not root.exists():
        return result
    before = set(_REGISTRY)
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("_"):
            continue
        mod_name = f"lite3arena_plugin_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"无法为 {path} 创建模块 spec")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
        except Exception as exc:
            err = {"file": str(path), "error": f"{type(exc).__name__}: {exc}"}
            result["errors"].append(err)
            if strict:
                raise RuntimeError(f"插件加载失败 {path}: {exc}") from exc
    result["loaded"] = sorted(set(_REGISTRY) - before)
    return result


def load_all(plugin_dir: str | Path | None = None) -> dict[str, Any]:
    """加载内置 + 用户插件（CLI/Web 启动时调用一次）。"""
    ensure_builtins_loaded()
    info: dict[str, Any] = {"loaded": [], "errors": []}
    if plugin_dir is not None:
        info = load_plugins(plugin_dir)
    if _LOAD_ERRORS:
        info["errors"] = list(info.get("errors", [])) + [
            {"file": "<builtins>", "error": e} for e in _LOAD_ERRORS
        ]
    return info


def list_strategies() -> list[type[Strategy]]:
    """返回已注册策略类（按 id 排序）。"""
    ensure_builtins_loaded()
    return [_REGISTRY[k] for k in sorted(_REGISTRY)]


def strategy_meta(cls: type[Strategy]) -> dict[str, Any]:
    """给 Web UI / 报告的策略元数据（含 优秀/陪练/淘汰 分级）。"""
    meta = {
        "id": cls.id,
        "name": cls.name,
        "description": cls.description,
        "tags": list(getattr(cls, "tags", ())),
        "params": [to_dict(p) for p in getattr(cls, "params_schema", ())],
        "module": cls.__module__,
        "doc": (cls.__doc__ or "").strip(),
        "kind": "external" if issubclass(cls, ExternalControlStrategy) else "builtin",
    }
    # 分级目录与策略实现解耦：未登记的插件自动是「未评级」，不抛错。
    meta.update(catalog_for(cls.id))
    return meta


def strategy_meta_by_id(plugin_dir: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """返回 ``{id: meta}``；可选先加载插件目录（运行期/报告补全显示名用）。"""
    if plugin_dir:
        try:
            load_plugins(str(plugin_dir))
        except Exception:  # noqa: BLE001 - 插件坏了不应影响内置策略
            logger.warning("加载插件目录失败：%s", plugin_dir, exc_info=True)
    ensure_builtins_loaded()
    return {cls.id: strategy_meta(cls) for cls in list_strategies()}


def resolve_display_name(strategy_id: str, fallback: str = "") -> str:
    """策略当前显示名（如「陪练15」）；未注册返回 fallback/id。"""
    meta = strategy_meta_by_id().get(str(strategy_id))
    return str(meta.get("name")) if meta else (fallback or str(strategy_id))


def create_strategy(spec: StrategySpec | dict[str, Any]) -> Strategy:
    """按 spec 创建策略实例；未知 id / 非法参数抛 ValueError。"""
    ensure_builtins_loaded()
    if not isinstance(spec, StrategySpec):
        spec = StrategySpec.from_dict(spec)
    cls = _REGISTRY.get(spec.id)
    if cls is None:
        avail = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise ValueError(f"未知策略 id: {spec.id!r}；已注册：{avail}")
    return cls(**dict(spec.params))


def registry_snapshot() -> dict[str, type[Strategy]]:
    """只读快照（测试/调试用）。"""
    ensure_builtins_loaded()
    return dict(_REGISTRY)

"""策略库：基类契约在 :mod:`base`，内置策略在 :mod:`builtins`，用户插件放项目 ``plugins/strategies/``。"""
from lite3_arena.strategies.base import (  # noqa: F401
    ExternalControlStrategy,
    ParamSpec,
    Strategy,
    clamp,
    create_strategy,
    ensure_builtins_loaded,
    list_strategies,
    load_all,
    load_plugins,
    make_rng,
    register_builtin,
    register_strategy,
    strategy_meta,
)

__all__ = [
    "Strategy",
    "ExternalControlStrategy",
    "ParamSpec",
    "register_strategy",
    "register_builtin",
    "create_strategy",
    "list_strategies",
    "strategy_meta",
    "load_plugins",
    "load_all",
    "ensure_builtins_loaded",
    "make_rng",
    "clamp",
]

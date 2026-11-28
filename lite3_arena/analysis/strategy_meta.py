"""统一的策略元数据解析（锦标赛 / 训练赛 / 缺陷搜索共用）。

三个"对练"模式必须用同一套算法与同一套显示名：同一个 ``kimi_guard``
在三个报告里都应是「陪练9 / Kimi·切内守卫」，不能一处显示 id、一处显示显示名。
本模块集中做三件事：

1. 读取策略注册表（内置 + 默认插件目录）并补全 ``display_name``；
2. 给出 ``description / alias / category / tier / note`` 等展示字段；
3. 拒绝把 ``human``（真人遥控接口）放进离线批量任务。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from lite3_arena import PLUGINS_DIR
from lite3_arena.core.types import StrategySpec

#: 离线批量任务不能使用的策略（真人遥控需要实时输入）。
NON_AUTONOMOUS_IDS = frozenset({"human"})

_META_FIELDS = ("description", "category", "category_label", "tier", "alias", "note")


def strategy_meta_map(plugin_dir: str = "") -> dict[str, dict[str, Any]]:
    """策略元数据 ``{id: meta}``；加载默认插件目录，失败时退回已注册集合。"""
    try:
        from lite3_arena.strategies.base import strategy_meta_by_id
        return strategy_meta_by_id(plugin_dir or str(PLUGINS_DIR / "strategies"))
    except Exception:  # noqa: BLE001 - 元数据不可用不应阻断任务
        try:
            from lite3_arena.strategies.base import ensure_builtins_loaded, strategy_meta, list_strategies
            ensure_builtins_loaded()
            return {cls.id: strategy_meta(cls) for cls in list_strategies()}
        except Exception:  # pragma: no cover - 策略库完全不可用
            return {}


def enrich_specs(specs: Sequence[StrategySpec],
                 meta: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[StrategySpec, ...]:
    """把 ``display_name=id`` 的 spec 补成策略当前显示名（如「陪练15」）。"""
    meta = meta if meta is not None else strategy_meta_map()
    out: list[StrategySpec] = []
    for spec in specs:
        entry = meta.get(spec.id) or {}
        name = spec.display_name
        if (not name or name == spec.id) and entry.get("name"):
            name = str(entry["name"])
        out.append(StrategySpec(id=spec.id, params=dict(spec.params),
                                display_name=name or spec.id))
    return tuple(out)


def spec_extra(meta: Mapping[str, Mapping[str, Any]], strategy_id: str) -> dict[str, Any]:
    """策略的展示字段（用于 config/report/CSV，不修改 StrategySpec 契约）。"""
    entry = meta.get(str(strategy_id)) or {}
    return {key: entry[key] for key in _META_FIELDS if entry.get(key)}


def ensure_autonomous(specs: Sequence[StrategySpec], role: str) -> None:
    """拒绝 ``human`` 进入离线批量任务，并给出可读错误。"""
    bad = sorted({spec.id for spec in specs if spec.id in NON_AUTONOMOUS_IDS})
    if bad:
        raise ValueError(
            f"{role}不能使用真人遥控接口 {', '.join(bad)}："
            "批量任务没有实时键盘输入，请选择自主策略。"
        )


__all__ = [
    "NON_AUTONOMOUS_IDS",
    "strategy_meta_map",
    "enrich_specs",
    "spec_extra",
    "ensure_autonomous",
]

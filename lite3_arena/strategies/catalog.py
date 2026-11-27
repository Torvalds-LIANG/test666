"""策略分级目录（优秀 / 陪练 / 淘汰）。

把「算法能力分级」从策略实现中解耦出来，集中维护在这里：

* 策略类只管 ``act()`` 与参数，不关心自己属于哪个梯队；
* ``strategy_meta()`` 会把本目录的 ``category`` / ``tier`` / ``note`` 合并进
  Web/CLI 的策略元数据，前端与报告据此显示彩色徽章、筛选与说明；
* 第三方插件默认 ``unrated``，不会因为没登记而报错。

分级依据见 ``docs/策略分级说明.md``（2026-11-27 复核：816 场强强验证赛 +
基线/固定套件/训练赛历史数据）。修改分级只需改本文件。
"""
from __future__ import annotations

from typing import Any, Mapping

#: 分类定义：order 用于 UI 排序，tone 对应前端徽章配色。
CATEGORY_META: dict[str, dict[str, Any]] = {
    "elite": {"label": "优秀", "short": "优", "tone": "elite", "order": 0,
              "desc": "第一集团：可参赛/可作主力，强强赛期望得分前 10。"},
    "sparring": {"label": "陪练", "short": "练", "tone": "sparring", "order": 1,
                 "desc": "不参赛，但拥有独特行为族，用于训练新算法。"},
    "retired": {"label": "淘汰", "short": "汰", "tone": "retired", "order": 2,
                "desc": "同族被支配 / 测试桩 / 历史失败方案，不再投入。"},
    "tool": {"label": "工具", "short": "具", "tone": "tool", "order": 3,
             "desc": "真人遥控等非自主算法接口。"},
    "example": {"label": "示例", "short": "例", "tone": "example", "order": 4,
                "desc": "插件示例/模板，不参与能力分级。"},
    "unrated": {"label": "未评级", "short": "?", "tone": "unrated", "order": 5,
                "desc": "第三方插件或尚未登记分级的策略。"},
}

#: 内置策略分级目录。key 必须与策略类的 ``id`` 完全一致。
STRATEGY_CATALOG: dict[str, dict[str, str]] = {
    # ---------------- 优秀（10）----------------
    "qoder_adapt": {"category": "elite", "tier": "S",
                    "note": "峰值冠军：官方固定套件 60.0%，强强赛 60.4%；适合冲胜场。"},
    "learned_game2_herd": {"category": "elite", "tier": "S",
                           "note": "保分冠军：强强赛期望得分 62.0%，训练赛 840 场 0 负。"},
    "kimi_guard": {"category": "elite", "tier": "A",
                   "note": "最强守门员：固定套件 53.3%，零负零自出；怕被耐心磨。"},
    "qoder_adapt_balanced": {"category": "elite", "tier": "A",
                             "note": "跨基稳健冠军：跨 4 基 44.2/45.0，碰撞最低；首选主力。"},
    "qoder_patient": {"category": "elite", "tier": "A",
                      "note": "零负零自出：强强赛 17-0-79，全程 0 自出；几乎无法破局。"},
    "herd_edge": {"category": "elite", "tier": "A",
                  "note": "基线压迫第一：2730 场 BT 第 2，强强赛 57.8%；lshape 是软肋。"},
    "qoder_adapt_hyst": {"category": "elite", "tier": "A",
                         "note": "最安全冠军：跨 4 基仅 5 负 5 自出，lshape 自出 16→3。"},
    "bulldoze": {"category": "elite", "tier": "B",
                 "note": "高压奇兵：基线 BT 第 3、强强赛 56.8% 零负，但碰撞 47.9%。"},
    "edge_guard": {"category": "elite", "tier": "B",
                   "note": "最稳基线：2730 场 BT 第 1、四场地全部 56.2%；上限不高。"},
    "learned_game2_herd_v2": {"category": "elite", "tier": "B",
                              "note": "第二代学习型：强强赛 55.2%，训练赛 0 负；转化略低。"},
    # ---------------- 陪练（10）----------------
    "kimi_pincer": {"category": "sparring", "tier": "高",
                    "note": "截线封堵（特化）：强强赛 52.6%，对真实 Qoder 7-0-53。"},
    "kimi_adapt_counter": {"category": "sparring", "tier": "高",
                           "note": "快压反制（lure）：固定套件 50.0%，专练防冒进。"},
    "feint_bait": {"category": "sparring", "tier": "高",
                   "note": "诱骗/节奏：假突进急退，练防过冲；注意 UI 顺序 Elo 假象。"},
    "fsm_bait": {"category": "sparring", "tier": "高",
                 "note": "状态机诱骗：五状态机，练识破佯攻与状态切换。"},
    "tail_chase": {"category": "sparring", "tier": "中",
                   "note": "绕后盲区：练盲区意识与防绕后（基线期望 44.1%）。"},
    "orbit": {"category": "sparring", "tier": "中",
              "note": "环绕/切内：练防绕圈、防对手切内圈施压。"},
    "pid_chaser": {"category": "sparring", "tier": "中",
                   "note": "经典 PID 基线：教科书追踪，练基础追击与防甩尾。"},
    "hold_center": {"category": "sparring", "tier": "中",
                    "note": "中心龟缩：强强赛 0 胜 28 负，但“破龟缩”题型只有它。"},
    "qoder_hybrid": {"category": "sparring", "tier": "中",
                     "note": "驱赶+风筝：后撤+贴边侧闪诱 overshoot，练防风筝。"},
    "keep_distance": {"category": "sparring", "tier": "低",
                      "note": "控距风筝：强度最低（25.5%），用于练追击/防风筝。"},
    # ---------------- 淘汰（8）----------------
    "qoder_herd": {"category": "retired", "tier": "",
                   "note": "早期强化驱赶：与 herd_edge 同机制更弱，Qoder 列为历史。"},
    "qoder_herd2": {"category": "retired", "tier": "",
                    "note": "自适应间距：0.233 被否决，中央间距太被动。"},
    "qoder_herd3": {"category": "retired", "tier": "",
                    "note": "定向推进轴：0.300 被否决，碰撞 0.90/场。"},
    "qoder_adapt_grad": {"category": "retired", "tier": "",
                         "note": "净空梯度逃逸：实测 wash，与 balanced 同核无改进。"},
    "qoder_adapt_safe": {"category": "retired", "tier": "",
                         "note": "保守 dash 门控：安全性被 hyst、碰撞被 balanced 超越。"},
    "random_walk": {"category": "retired", "tier": "",
                    "note": "随机弱基线：规则/裁判/复现测试桩，不是训练对手。"},
    "panic_evader": {"category": "retired", "tier": "",
                     "note": "bug 靶子：97.6% 回合自出界，不提供真实对抗信号。"},
    "mirror": {"category": "retired", "tier": "",
               "note": "镜像/跟随诊断工具：不是一种可训练的对抗风格。"},
    # ---------------- 非算法 ----------------
    "human": {"category": "tool", "tier": "",
              "note": "真人键盘/手柄遥控接口，不参与算法分级。"},
    "example_shadow": {"category": "example", "tier": "",
                       "note": "插件示例模板（16.7% 胜），不参与算法分级。"},
}


#: 原名称（发布版显示名统一成「陪练N」后，保留原名称便于识别）。
STRATEGY_ALIASES: dict[str, str] = {
    "bulldoze": "直线压迫",
    "edge_guard": "边界安全",
    "feint_bait": "佯攻诱骗",
    "fsm_bait": "状态机诱骗",
    "herd_edge": "驱赶出界",
    "hold_center": "中心守位",
    "keep_distance": "控距游走",
    "kimi_adapt_counter": "Kimi·快压反制",
    "kimi_guard": "Kimi·切内守卫",
    "kimi_pincer": "Kimi·截线攻守",
    "mirror": "镜像跟随",
    "orbit": "环绕压迫",
    "panic_evader": "过度反应",
    "pid_chaser": "PID追踪",
    "qoder_adapt": "Qoder·自适应驱赶",
    "qoder_adapt_balanced": "Qoder·自适应驱赶 BALANCED",
    "qoder_adapt_grad": "Qoder·自适应驱赶 GRAD",
    "qoder_adapt_hyst": "Qoder·自适应驱赶 HYST",
    "qoder_adapt_safe": "Qoder·自适应驱赶 SAFE",
    "qoder_herd": "Qoder·强化驱赶",
    "qoder_herd2": "Qoder·自适应驱赶 V2",
    "qoder_herd3": "Qoder·定向驱赶",
    "qoder_hybrid": "Qoder·驱赶风筝混合",
    "qoder_patient": "Qoder·耐心驱赶",
    "random_walk": "随机游走",
    "tail_chase": "绕后偷袭",
    "learned_game2_herd": "学习·卡位驱赶",
    "learned_game2_herd_v2": "学习·卡位驱赶 v2",
    "human": "真机键盘",
    "example_shadow": "示例·影子跟随",
}

_ORDER = {key: i for i, key in enumerate(STRATEGY_CATALOG)}


def catalog_for(strategy_id: str) -> dict[str, Any]:
    """返回策略分级信息；未登记返回 ``unrated``（不抛错）。"""
    entry = STRATEGY_CATALOG.get(str(strategy_id)) or {}
    category = str(entry.get("category") or "unrated")
    meta = CATEGORY_META.get(category) or CATEGORY_META["unrated"]
    return {
        "category": category,
        "category_label": meta["label"],
        "category_short": meta["short"],
        "category_tone": meta["tone"],
        "category_desc": meta["desc"],
        "tier": str(entry.get("tier") or ""),
        "alias": str(STRATEGY_ALIASES.get(str(strategy_id)) or ""),
        "note": str(entry.get("note") or ""),
        "category_order": int(meta["order"]),
    }


def category_label(category: str) -> str:
    return (CATEGORY_META.get(str(category)) or CATEGORY_META["unrated"])["label"]


def category_order(category: str) -> int:
    return int((CATEGORY_META.get(str(category)) or CATEGORY_META["unrated"])["order"])


def category_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in STRATEGY_CATALOG.values():
        cat = item.get("category") or "unrated"
        counts[cat] = counts.get(cat, 0) + 1
    return counts


def sorted_strategy_ids() -> list[str]:
    """按 分级 → 目录顺序 返回已登记策略 id（UI 分组用）。"""
    return sorted(STRATEGY_CATALOG, key=lambda sid: (
        category_order(STRATEGY_CATALOG[sid].get("category", "unrated")), _ORDER[sid]))


__all__ = [
    "CATEGORY_META",
    "STRATEGY_CATALOG",
    "STRATEGY_ALIASES",
    "catalog_for",
    "category_label",
    "category_order",
    "category_counts",
    "sorted_strategy_ids",
]

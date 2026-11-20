"""对局指标聚合（DESIGN §7）。

本模块只依赖标准库 + :mod:`lite3_arena.core.types` 的公开数据契约，负责把
``MatchResult.stats``（引擎给出）或锦标赛的"单场摘要 dict"（analysis 层给出）
转换成报告 / Web 可以直接使用的聚合结构。

数据流::

    MatchResult.stats ──extract_match_metrics──> {"a": {...}, "b": {...}, "common": {...}}
                                                  │
    每场摘要 dict（tournament 写回）──?───────────┘
                                                  │
                        aggregate_metrics(matches, keys) ──> per_strategy {key: {...}}

约定
----
- 每只狗的行为指标键见 :data:`DOG_METRIC_KEYS`（单位与 DESIGN §7 一致）。
- 引擎 ``stats`` 的具体组织方式允许灵活：本模块会依次尝试
  ``stats["dogs"][i]``、``stats["a"]/["b"]``、``stats["dog0"]/["dog1"]``、
  ``stats["p0"]/["p1"]`` 以及"指标名 -> [dog0值, dog1值]"的扁平写法，
  以兼容 CORE 引擎的实现细节（切换真实引擎时只需改 :func:`extract_dog_stats`）。
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "DOG_METRIC_KEYS",
    "DOG_METRIC_LABELS_ZH",
    "MATCH_OUTCOMES",
    "extract_dog_stats",
    "extract_common_stats",
    "extract_match_metrics",
    "normalize_outcome",
    "normalize_rounds",
    "overall_outcome_distribution",
    "aggregate_metrics",
    "pair_aggregates",
    "sensor_robustness",
    "mean_metric",
]

#: DESIGN §7 中每只狗的行为指标（顺序即报告/CSV 列顺序）。
DOG_METRIC_KEYS: tuple[str, ...] = (
    "distance_traveled_m",
    "avg_speed",
    "max_speed",
    "time_moving_ratio",
    "min_boundary_clearance_m",
    "time_in_danger_s",
    "danger_entries",
    "near_miss_count",
    "closest_approach_m",
    "collision_count",
    "yaw_reversals_per_s",
    "cmd_smoothness",
    "idle_time_s",
)

#: 指标中文标签（报告 / Web 展示用）。
DOG_METRIC_LABELS_ZH: dict[str, str] = {
    "distance_traveled_m": "移动距离(m)",
    "avg_speed": "平均速度(m/s)",
    "max_speed": "最大速度(m/s)",
    "time_moving_ratio": "移动时间占比",
    "min_boundary_clearance_m": "最小边界净空(m)",
    "time_in_danger_s": "危险区时间(s)",
    "danger_entries": "进入危险区次数",
    "near_miss_count": "近碰撞次数",
    "closest_approach_m": "最近距离(m)",
    "collision_count": "接触次数",
    "yaw_reversals_per_s": "偏航反向频率(1/s)",
    "cmd_smoothness": "指令平滑度(m/s²)",
    "idle_time_s": "空转时间(s)",
}

#: 引擎 stats 字段别名（CORE 实际实现用 ``avg_speed_mps`` / ``max_speed_mps``）。
DOG_METRIC_ALIASES: dict[str, str] = {
    "avg_speed_mps": "avg_speed",
    "max_speed_mps": "max_speed",
    "distance_m": "distance_traveled_m",
    "moving_ratio": "time_moving_ratio",
    "danger_time_s": "time_in_danger_s",
}

#: 可从双方共享 stats 回填到单狗指标的字段（引擎只给一份共享值时使用）。
COMMON_FALLBACK_METRICS: tuple[str, ...] = (
    "closest_approach_m",
    "collision_count",
    "near_miss_count",
)


def _normalize_dog_metrics(raw: Mapping[str, Any], common: Mapping[str, Any]) -> dict[str, Any]:
    """单狗指标归一化：别名映射 + 共享指标回填。"""
    out = dict(raw)
    for source, target in DOG_METRIC_ALIASES.items():
        if target not in out and source in out:
            out[target] = out[source]
    for key in COMMON_FALLBACK_METRICS:
        if _to_float(out.get(key)) is None and _to_float(common.get(key)) is not None:
            out[key] = common[key]
    return out


#: 引擎可能给出的回合结局（DESIGN §3.3 / §1.2）。
MATCH_OUTCOMES: tuple[str, ...] = (
    "a_out",
    "b_out",
    "collision",
    "both_out",
    "a_fell",
    "b_fell",
    "timeout_draw",
    "timeout_judge_a",
    "timeout_judge_b",
)

#: 回合结局中文名。
OUTCOME_LABELS_ZH: dict[str, str] = {
    "a_out": "A 出界",
    "b_out": "B 出界",
    "collision": "碰撞（双方 0 分）",
    "both_out": "双方同时出界",
    "a_fell": "A 移动失效/摔倒",
    "b_fell": "B 移动失效/摔倒",
    "timeout_draw": "超时平局",
    "timeout_judge_a": "超时判 A 胜",
    "timeout_judge_b": "超时判 B 胜",
    "other": "其它",
}

#: 面向"某一只狗"归一化后的回合结局。
ROLE_OUTCOMES: tuple[str, ...] = (
    "self_out",
    "opp_out",
    "collision",
    "both_out",
    "self_fell",
    "opp_fell",
    "timeout_self_win",
    "timeout_opp_win",
    "timeout_draw",
    "round_other",
)

ROLE_OUTCOME_LABELS_ZH: dict[str, str] = {
    "self_out": "自己出界",
    "opp_out": "对手出界（自己得分）",
    "collision": "碰撞",
    "both_out": "双方同时出界",
    "self_fell": "自己摔倒/移动失效",
    "opp_fell": "对手摔倒",
    "timeout_self_win": "超时判自己胜",
    "timeout_opp_win": "超时判对手胜",
    "timeout_draw": "超时平局",
    "round_other": "其它",
}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _to_float(value: Any) -> float | None:
    """尽力转 float；失败或 NaN 返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or v in (float("inf"), float("-inf")):  # NaN / inf
        return None
    return v


def _mean(values: Iterable[Any]) -> float | None:
    vals = [_to_float(v) for v in values]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return round(sum(vals) / len(vals), 6)


def _round_or_none(value: float | None, ndigits: int = 6) -> float | None:
    return None if value is None else round(value, ndigits)


def mean_metric(records: Sequence[Mapping[str, Any]], key: str) -> float | None:
    """对若干只狗指标 dict 取 ``key`` 的均值（缺失自动跳过）。"""
    return _mean(rec.get(key) for rec in records)


# ---------------------------------------------------------------------------
# 从引擎 stats 中抽取每狗指标
# ---------------------------------------------------------------------------
#: 列表型容器：``stats["dogs"][i]`` / ``stats["per_dog"][i]`` ...
_LIST_CONTAINER_KEYS: tuple[str, ...] = ("dogs", "per_dog", "dog_stats", "agents")

#: 命名容器：``stats["a"]``/``stats["b"]``、``stats["dog0"]``/``stats["dog1"]`` ...
_PAIR_CONTAINER_KEYS: tuple[tuple[str, str], ...] = (
    ("a", "b"),
    ("dog0", "dog1"),
    ("p0", "p1"),
    ("agent_a", "agent_b"),
    ("self", "opponent"),
    ("0", "1"),
)


def _as_dog_dict(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return {str(k): v for k, v in obj.items() if _to_float(v) is not None or v is None}
    return {}


def _extract_dog_stats_raw(stats: Mapping[str, Any] | None, index: int) -> dict[str, Any]:
    """从单场 ``stats`` 中抽取第 ``index`` 只狗（0/1）的指标 dict。

    返回 dict 只保留数值/None 字段；找不到返回空 dict（聚合时按缺失处理）。
    兼容多种引擎写法（见模块 docstring），真实引擎接入时只需调整本函数。
    """
    if not isinstance(stats, Mapping):
        return {}
    idx = 0 if int(index) <= 0 else 1
    # 1) 列表型容器
    for key in _LIST_CONTAINER_KEYS:
        value = stats.get(key)
        if isinstance(value, (list, tuple)) and len(value) >= 2:
            d = _as_dog_dict(value[idx])
            if d:
                return d
    # 2) 命名容器
    for pair in _PAIR_CONTAINER_KEYS:
        value = stats.get(pair[idx])
        if isinstance(value, Mapping):
            d = _as_dog_dict(value)
            if d:
                return d
    # 3) 嵌套写法 {"metrics": {"a": {...}, "b": {...}}}
    nested = stats.get("metrics")
    if isinstance(nested, Mapping):
        d = extract_dog_stats(nested, idx)
        if d:
            return d
    # 4) 扁平写法：{"distance_traveled_m": [v0, v1], ...}
    flat: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, (list, tuple)) and len(value) >= 2 and _to_float(value[idx]) is not None:
            flat[str(key)] = value[idx]
    return flat


def extract_dog_stats(stats: Mapping[str, Any] | None, index: int) -> dict[str, Any]:
    """从单场 ``stats`` 中抽取第 ``index`` 只狗（0/1）的指标 dict（含字段别名归一化）。

    返回 dict 只保留数值/None 字段；找不到返回空 dict（聚合时按缺失处理）。
    兼容多种引擎写法（见模块 docstring），真实引擎接入时只需调整本函数。
    """
    raw = _extract_dog_stats_raw(stats, index)
    if not raw:
        return raw
    out = dict(raw)
    for source, target in DOG_METRIC_ALIASES.items():
        if target not in out and source in out:
            out[target] = out[source]
    return out


def extract_common_stats(stats: Mapping[str, Any] | None) -> dict[str, Any]:
    """抽取双方共享的指标（最近距离、总仿真时长等）。"""
    if not isinstance(stats, Mapping):
        return {}
    common: dict[str, Any] = {}
    for key in ("common", "shared", "match"):
        value = stats.get(key)
        if isinstance(value, Mapping):
            common.update({str(k): v for k, v in value.items() if _to_float(v) is not None})
    for key in ("closest_approach_m", "collision_count", "near_miss_count", "contact_steps",
                "total_sim_s", "elapsed_sim_s", "sim_time_s"):
        if key in stats and key not in common:
            v = _to_float(stats[key])
            if v is not None:
                common[key] = v
    return common


def extract_match_metrics(stats: Mapping[str, Any] | None) -> dict[str, Any]:
    """把单场 ``stats`` 归一化为报告可用的结构。

    返回::

        {"a": {指标...}, "b": {指标...}, "common": {...}}
    """
    common = extract_common_stats(stats)
    return {
        "a": _normalize_dog_metrics(extract_dog_stats(stats, 0), common),
        "b": _normalize_dog_metrics(extract_dog_stats(stats, 1), common),
        "common": common,
    }


# ---------------------------------------------------------------------------
# 回合结局归一化
# ---------------------------------------------------------------------------
_OUTCOME_SIDE_MAP: dict[str, tuple[str, str, int | None]] = {
    # outcome: (side0 视角, side1 视角, winner)
    "a_out": ("self_out", "opp_out", 1),
    "b_out": ("opp_out", "self_out", 0),
    "collision": ("collision", "collision", None),
    "both_out": ("both_out", "both_out", None),
    "a_fell": ("self_fell", "opp_fell", 1),
    "b_fell": ("opp_fell", "self_fell", 0),
    "timeout_draw": ("timeout_draw", "timeout_draw", None),
    "timeout_judge_a": ("timeout_self_win", "timeout_opp_win", 0),
    "timeout_judge_b": ("timeout_opp_win", "timeout_self_win", 1),
}


def normalize_outcome(outcome: str, side: int) -> str:
    """把引擎 outcome 转成"从第 ``side`` 只狗视角"的结局名。"""
    entry = _OUTCOME_SIDE_MAP.get(str(outcome))
    if entry is not None:
        return entry[0] if int(side) == 0 else entry[1]
    return "round_other"


def normalize_rounds(rounds: Sequence[Mapping[str, Any]] | None, side: int) -> list[dict[str, Any]]:
    """把回合列表归一化到某一侧视角。

    每项: ``{"index","outcome","role_outcome","winner","points","duration","reason"}``
    """
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rounds or ()):
        if not isinstance(r, Mapping):
            continue
        outcome = str(r.get("outcome", "other"))
        winner = r.get("winner")
        try:
            winner = None if winner is None else int(winner)
        except (TypeError, ValueError):
            winner = None
        points = r.get("points")
        try:
            pts = [float(points[0]), float(points[1])] if points is not None else [0.0, 0.0]
        except (TypeError, ValueError, IndexError):
            pts = [0.0, 0.0]
        out.append(
            {
                "index": int(r.get("index", i)),
                "outcome": outcome,
                "role_outcome": normalize_outcome(outcome, side),
                "winner": winner,
                "points": pts,
                "duration": _round_or_none(_to_float(r.get("duration")), 4) or 0.0,
                "reason": str(r.get("reason", "")),
            }
        )
    return out


#: 原始结局 -> 汇总类别（报告堆叠图用）。
OUTCOME_FAMILY: dict[str, str] = {
    "a_out": "out",
    "b_out": "out",
    "collision": "collision",
    "both_out": "both_out",
    "a_fell": "fell",
    "b_fell": "fell",
    "timeout_draw": "timeout",
    "timeout_judge_a": "timeout",
    "timeout_judge_b": "timeout",
}

OUTCOME_FAMILY_LABELS_ZH: dict[str, str] = {
    "out": "出界",
    "collision": "碰撞",
    "both_out": "同时出界",
    "fell": "摔倒/失效",
    "timeout": "超时",
    "other": "其它",
}


def overall_outcome_distribution(matches: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """统计所有有效对局的回合结局分布。

    返回 ``{outcome: {"count": int, "ratio": float, "label": 中文}}``，
    并额外给出按大类聚合的 ``families`` 字段。
    """
    counts: dict[str, int] = {}
    total = 0
    for match in matches:
        if match.get("error"):
            continue
        for r in match.get("rounds") or ():
            if not isinstance(r, Mapping):
                continue
            outcome = str(r.get("outcome", "other"))
            counts[outcome] = counts.get(outcome, 0) + 1
            total += 1
    result: dict[str, dict[str, Any]] = {}
    for outcome, count in counts.items():
        result[outcome] = {
            "count": count,
            "ratio": round(count / total, 6) if total else 0.0,
            "label": OUTCOME_LABELS_ZH.get(outcome, outcome),
        }
    families: dict[str, dict[str, Any]] = {}
    for outcome, count in counts.items():
        fam = OUTCOME_FAMILY.get(outcome, "other")
        item = families.setdefault(fam, {"count": 0, "ratio": 0.0,
                                         "label": OUTCOME_FAMILY_LABELS_ZH.get(fam, fam)})
        item["count"] += count
    for item in families.values():
        item["ratio"] = round(item["count"] / total, 6) if total else 0.0
    result["families"] = families  # type: ignore[assignment]
    return result


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------
def _sensor_id(match: Mapping[str, Any], side: int) -> str:
    key = "sensor_a" if side == 0 else "sensor_b"
    return str(match.get(key) or "unknown")


def _iter_ok_matches(matches: Iterable[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    for m in matches:
        if m.get("error"):
            continue
        yield m


def _match_sides(match: Mapping[str, Any], key: str) -> int | None:
    if match.get("a_key") == key:
        return 0
    if match.get("b_key") == key:
        return 1
    return None


def _winner_of(match: Mapping[str, Any]) -> int | None:
    w = match.get("winner")
    if w is None:
        return None
    try:
        return int(w)
    except (TypeError, ValueError):
        return None


def _score_of(match: Mapping[str, Any]) -> tuple[float, float]:
    score = match.get("score") or (0.0, 0.0)
    try:
        return float(score[0]), float(score[1])
    except (TypeError, ValueError, IndexError):
        return 0.0, 0.0


def _match_metrics(match: Mapping[str, Any]) -> dict[str, Any]:
    metrics = match.get("metrics")
    if isinstance(metrics, Mapping) and ("a" in metrics or "b" in metrics):
        out = {side: dict(metrics.get(side) or {}) for side in ("a", "b")}
        common = metrics.get("common")
        out["common"] = dict(common) if isinstance(common, Mapping) else {}
        return out
    return extract_match_metrics(match.get("stats"))


def _new_bucket() -> dict[str, Any]:
    return {
        "matches": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "errors": 0,
        "rounds": 0,
        "round_wins": 0,
        "round_losses": 0,
        "round_draws": 0,
        "score_for": 0.0,
        "score_against": 0.0,
        "round_durations": [],
        "outcome_counts": {},
        "role_outcome_counts": {},
        "metric_values": {k: [] for k in DOG_METRIC_KEYS},
    }


def _finalize_bucket(bucket: Mapping[str, Any], display_name: str) -> dict[str, Any]:
    played = bucket["matches"]
    rounds = bucket["rounds"]
    metric_values: Mapping[str, list[float]] = bucket["metric_values"]  # type: ignore[assignment]
    metrics: dict[str, Any] = {}
    for key in DOG_METRIC_KEYS:
        metrics[key] = _mean(metric_values.get(key, ()))
    return {
        "display_name": display_name,
        "matches": played,
        "wins": bucket["wins"],
        "losses": bucket["losses"],
        "draws": bucket["draws"],
        "errors": bucket["errors"],
        "win_rate": round(bucket["wins"] / played, 6) if played else 0.0,
        "rounds": rounds,
        "round_wins": bucket["round_wins"],
        "round_losses": bucket["round_losses"],
        "round_draws": bucket["round_draws"],
        "round_win_rate": round(bucket["round_wins"] / rounds, 6) if rounds else 0.0,
        "score_for": round(bucket["score_for"], 6),
        "score_against": round(bucket["score_against"], 6),
        "avg_score_for": round(bucket["score_for"] / played, 6) if played else 0.0,
        "avg_score_against": round(bucket["score_against"] / played, 6) if played else 0.0,
        "avg_score_diff": (
            round((bucket["score_for"] - bucket["score_against"]) / played, 6) if played else 0.0
        ),
        "avg_round_duration_s": _mean(bucket["round_durations"]),
        "metric_means": metrics,
        "outcome_counts": dict(bucket["outcome_counts"]),
        "role_outcome_counts": dict(bucket["role_outcome_counts"]),
        "by_sensor": {},
    }


def aggregate_metrics(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    display_names: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """把多场摘要聚合成每策略统计（DESIGN §7 聚合指标）。

    ``matches`` 是 :func:`lite3_arena.analysis.tournament._summarize_result` 产出的
    单场摘要 dict 序列；``keys`` 是策略唯一键序列；返回同序 dict。
    """
    names = dict(display_names or {})
    buckets: dict[str, dict[str, Any]] = {k: _new_bucket() for k in keys}
    order = {k: i for i, k in enumerate(keys)}

    for match in matches:
        keys_in_match = [k for k in (match.get("a_key"), match.get("b_key")) if k in buckets]
        if not keys_in_match:
            continue
        if match.get("error"):
            for k in keys_in_match:
                buckets[k]["errors"] += 1
            continue
        metrics = _match_metrics(match)
        winner = _winner_of(match)
        score = _score_of(match)
        rounds = list(match.get("rounds") or ())
        for side in (0, 1):
            key = match.get("a_key") if side == 0 else match.get("b_key")
            if key not in buckets:
                continue
            bucket = buckets[key]
            bucket["matches"] += 1
            if winner is None:
                bucket["draws"] += 1
            elif winner == side:
                bucket["wins"] += 1
            else:
                bucket["losses"] += 1
            bucket["score_for"] += score[side]
            bucket["score_against"] += score[1 - side]
            # 行为指标
            dog_stats = metrics.get("a" if side == 0 else "b") or {}
            for metric_key in DOG_METRIC_KEYS:
                value = _to_float(dog_stats.get(metric_key))
                if value is not None:
                    bucket["metric_values"][metric_key].append(value)  # type: ignore[index]
            # 回合级统计
            for r in normalize_rounds(rounds, side):
                bucket["rounds"] += 1
                bucket["round_durations"].append(r["duration"])
                outcome = r["outcome"]
                bucket["outcome_counts"][outcome] = bucket["outcome_counts"].get(outcome, 0) + 1
                role = r["role_outcome"]
                bucket["role_outcome_counts"][role] = bucket["role_outcome_counts"].get(role, 0) + 1
                w = r["winner"]
                if w is None:
                    bucket["round_draws"] += 1
                elif w == side:
                    bucket["round_wins"] += 1
                else:
                    bucket["round_losses"] += 1

    result: dict[str, dict[str, Any]] = {}
    for key in keys:
        result[key] = _finalize_bucket(buckets[key], names.get(key, key))

    # 感知难度鲁棒性（按该策略自己的传感器 id 分组）
    by_sensor: dict[str, dict[str, dict[str, Any]]] = {k: {} for k in keys}
    for match in _iter_ok_matches(matches):
        winner = _winner_of(match)
        score = _score_of(match)
        for side in (0, 1):
            key = match.get("a_key") if side == 0 else match.get("b_key")
            if key not in buckets:
                continue
            sid = _sensor_id(match, side)
            entry = by_sensor[key].setdefault(
                sid, {"sensor": sid, "matches": 0, "wins": 0, "losses": 0, "draws": 0,
                      "score_for": 0.0, "score_against": 0.0}
            )
            entry["matches"] += 1
            entry["score_for"] += score[side]
            entry["score_against"] += score[1 - side]
            if winner is None:
                entry["draws"] += 1
            elif winner == side:
                entry["wins"] += 1
            else:
                entry["losses"] += 1
    for key, sensors in by_sensor.items():
        for sid, entry in sensors.items():
            n = entry["matches"]
            entry["win_rate"] = round(entry["wins"] / n, 6) if n else 0.0
            entry["avg_score_for"] = round(entry["score_for"] / n, 6) if n else 0.0
            entry["avg_score_against"] = round(entry["score_against"] / n, 6) if n else 0.0
        result[key]["by_sensor"] = dict(sorted(sensors.items()))
    return result


# ---------------------------------------------------------------------------
# 两两汇总 / 感知鲁棒性表
# ---------------------------------------------------------------------------
def pair_aggregates(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    display_names: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """生成两两对阵汇总表（报告"每对详细表"用）。

    只统计 ``keys`` 中下标 ``i < j`` 的无序对；胜负数以较低下标策略为基准。
    """
    names = dict(display_names or {})
    order = {k: i for i, k in enumerate(keys)}
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    for match in _iter_ok_matches(matches):
        a_key, b_key = match.get("a_key"), match.get("b_key")
        if a_key not in order or b_key not in order:
            continue
        i, j = order[a_key], order[b_key]
        if i == j:
            continue
        base, other = (a_key, b_key) if i < j else (b_key, a_key)
        base_side = 0 if base == a_key else 1
        entry = stats.setdefault(
            (base, other),
            {"pair": [base, other], "a_key": base, "b_key": other,
             "matches": 0, "a_wins": 0, "b_wins": 0, "draws": 0,
             "a_score": 0.0, "b_score": 0.0, "round_durations": [], "outcomes": {}},
        )
        entry["matches"] += 1
        winner = _winner_of(match)
        if winner is None:
            entry["draws"] += 1
        elif winner == base_side:
            entry["a_wins"] += 1
        else:
            entry["b_wins"] += 1
        score = _score_of(match)
        entry["a_score"] += score[base_side]
        entry["b_score"] += score[1 - base_side]
        for r in match.get("rounds") or ():
            if not isinstance(r, Mapping):
                continue
            outcome = str(r.get("outcome", "other"))
            entry["outcomes"][outcome] = entry["outcomes"].get(outcome, 0) + 1
            d = _to_float(r.get("duration"))
            if d is not None:
                entry["round_durations"].append(d)
    rows: list[dict[str, Any]] = []
    for (base, other), entry in stats.items():
        n = entry["matches"]
        rows.append(
            {
                "a_key": base,
                "b_key": other,
                "a_name": names.get(base, base),
                "b_name": names.get(other, other),
                "matches": n,
                "a_wins": entry["a_wins"],
                "b_wins": entry["b_wins"],
                "draws": entry["draws"],
                "a_win_rate": round(entry["a_wins"] / n, 6) if n else 0.0,
                "a_avg_score": round(entry["a_score"] / n, 6) if n else 0.0,
                "b_avg_score": round(entry["b_score"] / n, 6) if n else 0.0,
                "avg_round_duration_s": _mean(entry["round_durations"]),
                "outcomes": dict(entry["outcomes"]),
            }
        )
    rows.sort(key=lambda r: (order.get(r["a_key"], 0), order.get(r["b_key"], 0)))
    return rows


def sensor_robustness(per_strategy: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """从聚合结果生成感知难度鲁棒性曲线表（**只返回出现 ≥2 种难度的策略**）。"""
    rows: list[dict[str, Any]] = []
    for key, stats in per_strategy.items():
        by_sensor = stats.get("by_sensor") or {}
        if len(by_sensor) < 2:
            continue
        for sid, entry in by_sensor.items():
            rows.append(
                {
                    "strategy": key,
                    "display_name": stats.get("display_name", key),
                    "sensor": sid,
                    "matches": entry.get("matches", 0),
                    "win_rate": entry.get("win_rate", 0.0),
                    "avg_score_for": entry.get("avg_score_for", 0.0),
                    "avg_score_against": entry.get("avg_score_against", 0.0),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# 缺陷（问题事件）判定：bugfinder 与单场回放条件共用
# ---------------------------------------------------------------------------
#: 问题事件类型（与 bugfinder 报告字段一致）。
#:
#: 注意：这些是**事件**而非"输/赢"——一次碰撞回合双方各得 0 分（平局），
#: victim 并没有丢分；因此 bugfinder 的主指标是"未获胜率"，本列表只用于
#: 说明"被什么场景卡住/骗出界/送分"。一场比赛可同时触发多个事件。
FAILURE_TYPES: tuple[str, ...] = (
    "loss",
    "self_out",
    "both_out",
    "collision",
    "fell",
    "timeout_loss",
    "timeout_draw",
    "error",
)

FAILURE_TYPE_LABELS_ZH: dict[str, str] = {
    "loss": "输掉比赛（对手得分更多）",
    "self_out": "自己出界丢分",
    "both_out": "双方同时出界",
    "collision": "碰撞回合（双方 0 分）",
    "fell": "自己摔倒/移动失效",
    "timeout_loss": "超时判负",
    "timeout_draw": "超时平局",
    "error": "运行错误",
}

#: 从 victim 视角看属于"问题事件"的回合结局。
_ROLE_FAILURE_OUTCOMES: dict[str, str] = {
    "self_out": "self_out",
    "both_out": "both_out",
    "collision": "collision",
    "self_fell": "fell",
    "timeout_draw": "timeout_draw",
    "timeout_opp_win": "timeout_loss",
}


def victim_result(match: Mapping[str, Any], victim_side: int) -> str:
    """victim 的比赛结果：``"win" | "loss" | "draw" | "error"``。"""
    side = 1 if int(victim_side) else 0
    if match.get("error"):
        return "error"
    winner = match.get("winner")
    try:
        winner = None if winner is None else int(winner)
    except (TypeError, ValueError):
        winner = None
    if winner is None:
        return "draw"
    return "win" if winner == side else "loss"


def victim_expected_score(match: Mapping[str, Any], victim_side: int) -> float | None:
    """victim 的期望得分：胜=1、平=0.5、负=0；错误场次返回 None。"""
    result = victim_result(match, victim_side)
    if result == "error":
        return None
    return {"win": 1.0, "draw": 0.5, "loss": 0.0}[result]


def victim_failure_types(match: Mapping[str, Any], victim_side: int) -> list[str]:
    """判定一场摘要中 victim 遭遇的"问题事件"类型（稳定顺序，去重）。

    问题事件（服务"卡对方 bug"玩法）：
    - ``error``：对局执行异常；
    - ``loss``：victim 输掉整场比赛（对手得分更多）；
    - ``self_out``：victim 某回合出界丢分；
    - ``both_out``：某回合双方同时出界；
    - ``collision``：某回合发生碰撞（双方 0 分，属规则性平局/无效回合）；
    - ``fell``：victim 摔倒/移动失效；
    - ``timeout_loss`` / ``timeout_draw``：超时判负 / 超时平局。

    注意：碰撞/超时平局属于"平局"而不是"输"，它们不减少 victim 得分，
    但会拉低未获胜率与期望得分，是 bug 搜索关注的问题场景。
    """
    side = 1 if int(victim_side) else 0
    types: set[str] = set()
    if match.get("error"):
        types.add("error")
    else:
        for round_info in normalize_rounds(match.get("rounds") or (), side):
            fam = _ROLE_FAILURE_OUTCOMES.get(round_info["role_outcome"])
            if fam:
                types.add(fam)
        if victim_result(match, victim_side) == "loss":
            types.add("loss")
    return [t for t in FAILURE_TYPES if t in types]

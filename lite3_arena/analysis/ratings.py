"""打分与排名：Elo、Bradley-Terry（补充）、胜率矩阵、置信区间。

只依赖标准库 + numpy（numpy 仅用于 bootstrap 的可复现随机流，缺失时退化为
纯 Python ``random.Random`` 实现，但本工程环境一定有 numpy）。

Elo 约定（DESIGN §7）
---------------------
- 初始分 1200，K=24，平局记 0.5 分；
- 按对局时间顺序（``match["index"]`` 升序）逐场更新；
- 只统计无 ``error`` 的对局；出错场次单独计数，不影响评分；
- 期望得分 ``E_a = 1 / (1 + 10 ** ((R_b - R_a) / 400))``，``R_a += K*(s_a - E_a)``。
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

__all__ = [
    "DEFAULT_ELO",
    "DEFAULT_K",
    "bradley_terry_ratings",
    "build_win_matrix",
    "compute_ratings",
    "elo_update",
    "expected_score",
    "rank_strategies",
]

DEFAULT_ELO = 1200.0
DEFAULT_K = 24.0
_ELO_SCALE = 400.0


# ---------------------------------------------------------------------------
# 基础数学
# ---------------------------------------------------------------------------
def expected_score(rating_a: float, rating_b: float) -> float:
    """两支队伍的期望得分（A 视角，0~1）。"""
    return 1.0 / (1.0 + 10.0 ** ((float(rating_b) - float(rating_a)) / _ELO_SCALE))


def elo_update(
    rating_a: float,
    rating_b: float,
    score_a: float,
    k: float = DEFAULT_K,
) -> tuple[float, float]:
    """单场 Elo 更新，返回 ``(new_a, new_b)``（零和）。"""
    ea = expected_score(rating_a, rating_b)
    delta = float(k) * (float(score_a) - ea)
    return rating_a + delta, rating_b - delta


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------
def _winner_of(match: Mapping[str, Any]) -> int | None:
    w = match.get("winner")
    if w is None:
        return None
    try:
        return int(w)
    except (TypeError, ValueError):
        return None


def _ok_matches(matches: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    out = [m for m in matches if not m.get("error") and m.get("a_key") and m.get("b_key")]
    out.sort(key=lambda m: (int(m.get("index", 0)), str(m.get("a_key")), int(m.get("seed_index", 0))))
    return out


def _match_player_keys(match: Mapping[str, Any]) -> tuple[str, str]:
    return str(match["a_key"]), str(match["b_key"])


def _display_name(match: Mapping[str, Any], side: int) -> str:
    key = "a_display_name" if side == 0 else "b_display_name"
    return str(match.get(key) or "") or _match_player_keys(match)[side]


# ---------------------------------------------------------------------------
# Elo / Bradley-Terry
# ---------------------------------------------------------------------------
def _elo_pass(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    k: float,
    initial: float,
) -> dict[str, float]:
    ratings = {key: float(initial) for key in keys}
    for match in matches:
        a_key, b_key = _match_player_keys(match)
        if a_key not in ratings or b_key not in ratings:
            continue
        winner = _winner_of(match)
        if winner is None:
            score_a = 0.5
        elif winner == 0:
            score_a = 1.0
        else:
            score_a = 0.0
        ra, rb = ratings[a_key], ratings[b_key]
        ratings[a_key], ratings[b_key] = elo_update(ra, rb, score_a, k)
    return ratings


def bradley_terry_ratings(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    *,
    iterations: int = 200,
    tolerance: float = 1e-9,
) -> dict[str, float]:
    """Bradley-Terry 强度（MM 算法，平局按双方各 0.5 胜处理）。

    返回 Elo 量纲的分数（初始 1200 为基准，400 分对应自然对数底 10 的倍数）：
    ``rating_i = 1200 + 400 / ln(10) * ln(strength_i / geom_mean)``。
    场次不足时退化所有人为 1200。
    """
    keys = list(keys)
    index = {key: i for i, key in enumerate(keys)}
    n = len(keys)
    wins = [[0.0] * n for _ in range(n)]
    counts = [[0.0] * n for _ in range(n)]
    for match in _ok_matches(matches):
        a_key, b_key = _match_player_keys(match)
        if a_key not in index or b_key not in index:
            continue
        i, j = index[a_key], index[b_key]
        winner = _winner_of(match)
        counts[i][j] += 1.0
        counts[j][i] += 1.0
        if winner is None:
            wins[i][j] += 0.5
            wins[j][i] += 0.5
        elif winner == 0:
            wins[i][j] += 1.0
        else:
            wins[j][i] += 1.0
    strengths = [1.0] * n
    for _ in range(int(iterations)):
        max_delta = 0.0
        new_strengths = strengths[:]
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i == j or counts[i][j] <= 0:
                    continue
                denom += counts[i][j] / (strengths[i] + strengths[j])
            if denom <= 1e-12:
                new_strengths[i] = 1.0
            else:
                new_strengths[i] = _row_sum(wins[i]) / denom
            max_delta = max(max_delta, abs(new_strengths[i] - strengths[i]))
        # 归一化：几何平均 = 1，避免整体漂移
        log_mean = sum(math.log(max(s, 1e-12)) for s in new_strengths) / n
        factor = math.exp(-log_mean)
        strengths = [s * factor for s in new_strengths]
        if max_delta < tolerance:
            break
    log_mean = sum(math.log(max(s, 1e-12)) for s in strengths) / n
    base = math.log(10.0)
    return {
        key: round(DEFAULT_ELO + (_ELO_SCALE / base) * (math.log(max(strengths[index[key]], 1e-12)) - log_mean), 2)
        for key in keys
    }


def _row_sum(row: Sequence[float]) -> float:
    return float(sum(row))


# ---------------------------------------------------------------------------
# 胜率矩阵
# ---------------------------------------------------------------------------
def build_win_matrix(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
) -> dict[str, dict[str, dict[str, Any]]]:
    """构造两两胜率矩阵 ``{a: {b: {wins, losses, draws, matches, win_rate}}}``。

    约定：``matrix[a][b]["wins"]`` = a 战胜 b 的场次；``matrix[a][b]["losses"]``
    = a 输给 b 的场次；``matrix[b][a]`` 由镜像计数得到（不是"再打一遍"）。
    对角线全为 0（不与自己比赛）。
    """
    keys = list(keys)
    matrix: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in keys}
    for a in keys:
        for b in keys:
            matrix[a][b] = {"wins": 0, "losses": 0, "draws": 0, "matches": 0, "win_rate": 0.0}
    for match in _ok_matches(matches):
        a_key, b_key = _match_player_keys(match)
        if a_key not in matrix or b_key not in matrix or a_key == b_key:
            continue
        winner = _winner_of(match)
        matrix[a_key][b_key]["matches"] += 1
        matrix[b_key][a_key]["matches"] += 1
        if winner is None:
            matrix[a_key][b_key]["draws"] += 1
            matrix[b_key][a_key]["draws"] += 1
        elif winner == 0:
            matrix[a_key][b_key]["wins"] += 1
            matrix[b_key][a_key]["losses"] += 1
        else:
            matrix[a_key][b_key]["losses"] += 1
            matrix[b_key][a_key]["wins"] += 1
    for a in keys:
        for b in keys:
            entry = matrix[a][b]
            played = entry["wins"] + entry["losses"] + entry["draws"]
            entry["win_rate"] = round(entry["wins"] / played, 6) if played else 0.0
            entry["matches"] = played
    return matrix


# ---------------------------------------------------------------------------
# 综合评分
# ---------------------------------------------------------------------------
def _rank_order(entries: Mapping[str, Mapping[str, Any]], keys: Sequence[str]) -> dict[str, int]:
    sorted_keys = sorted(
        keys,
        key=lambda k: (
            -float(entries[k].get("elo", 0.0)),
            -int(entries[k].get("wins", 0)),
            str(k),
        ),
    )
    return {key: i + 1 for i, key in enumerate(sorted_keys)}


def compute_ratings(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    display_names: Mapping[str, str] | None = None,
    *,
    k: float = DEFAULT_K,
    initial: float = DEFAULT_ELO,
    include_bradley_terry: bool = True,
    include_confidence: bool = True,
    bootstrap_rounds: int = 200,
    bootstrap_seed: int = 12345,
) -> dict[str, dict[str, Any]]:
    """计算每策略 Elo / 战绩 / 排名 / 置信区间 / BT 补充分。

    返回 ``{strategy_key: {...}}``，字段至少包含
    ``elo / wins / losses / draws / matches / display_name``（Web 与 CLI 依赖）。
    """
    keys = list(keys)
    names = dict(display_names or {})
    ok = _ok_matches(matches)
    ratings = _elo_pass(ok, keys, k, initial)

    # 战绩统计（只算有效场次；errors 单独计）
    stats: dict[str, dict[str, Any]] = {
        key: {"wins": 0, "losses": 0, "draws": 0, "matches": 0, "errors": 0,
              "score_for": 0.0, "score_against": 0.0}
        for key in keys
    }
    for match in matches:
        a_key, b_key = match.get("a_key"), match.get("b_key")
        if a_key in stats:
            stats[a_key]["errors"] += 1 if match.get("error") else 0
        if b_key in stats:
            stats[b_key]["errors"] += 1 if match.get("error") else 0
        if match.get("error"):
            continue
        if a_key not in stats or b_key not in stats:
            continue
        winner = _winner_of(match)
        score = match.get("score") or (0.0, 0.0)
        try:
            score = (float(score[0]), float(score[1]))
        except (TypeError, ValueError, IndexError):
            score = (0.0, 0.0)
        for side, key in ((0, a_key), (1, b_key)):
            s = stats[key]
            s["matches"] += 1
            s["score_for"] += score[side]
            s["score_against"] += score[1 - side]
            if winner is None:
                s["draws"] += 1
            elif winner == side:
                s["wins"] += 1
            else:
                s["losses"] += 1

    entries: dict[str, dict[str, Any]] = {}
    for key in keys:
        s = stats[key]
        played = s["matches"]
        entries[key] = {
            "display_name": names.get(key, key),
            "elo": round(float(ratings.get(key, initial)), 2),
            "wins": s["wins"],
            "losses": s["losses"],
            "draws": s["draws"],
            "matches": played,
            "errors": s["errors"],
            "win_rate": round(s["wins"] / played, 6) if played else 0.0,
            "score_for": round(s["score_for"], 6),
            "score_against": round(s["score_against"], 6),
            # 0~1 的每场期望得分：(胜 + 0.5×平) / 场次；报告"平均得分"用这个。
            "expected_score": round((s["wins"] + 0.5 * s["draws"]) / played, 6) if played else 0.0,
            # 场均回合得分（满分=规则回合数，默认 3 回合制为 0~3）；不是 0~1 的期望得分。
            "avg_score": round(s["score_for"] / played, 6) if played else 0.0,
            "avg_score_against": round(s["score_against"] / played, 6) if played else 0.0,
        }

    if include_bradley_terry:
        bt = bradley_terry_ratings(ok, keys)
        for key in keys:
            entries[key]["bt_rating"] = bt.get(key, initial)

    if include_confidence and len(ok) >= 3:
        ci = _bootstrap_elo_ci(ok, keys, k=k, initial=initial,
                               rounds=bootstrap_rounds, seed=bootstrap_seed)
        for key in keys:
            lo, hi = ci.get(key, (initial, initial))
            entries[key]["elo_ci95"] = [round(lo, 2), round(hi, 2)]
    else:
        for key in keys:
            entries[key]["elo_ci95"] = None

    ranks = _rank_order(entries, keys)
    for key in keys:
        entries[key]["rank"] = ranks[key]
    return entries


def _bootstrap_elo_ci(
    matches: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    *,
    k: float,
    initial: float,
    rounds: int = 200,
    seed: int = 12345,
) -> dict[str, tuple[float, float]]:
    """对有效对局做 bootstrap 重采样，返回各策略 Elo 的 95% 置信区间。

    重采样后按原始 ``match.index`` 排序再重放，保持赛程顺序；这样 CI 才是
    报告里"按赛程顺序逐场更新"的 Elo 的区间，而不是随机顺序下的 BT 稳态。
    """
    if not matches:
        return {key: (initial, initial) for key in keys}
    try:
        import numpy as np

        rng = np.random.default_rng(int(seed))
        indices_choices = rng.integers(0, len(matches), size=(int(rounds), len(matches)))
        # 关键：按原始 match.index 排序后再重放 Elo。否则随机顺序会让 Elo
        # 收敛到 Bradley-Terry 稳态，CI 会围绕 BT 而不是围绕报告里的 Elo。
        samples = [[matches[int(i)] for i in sorted(row)] for row in indices_choices]
    except Exception:  # pragma: no cover - numpy 不可用时的退化路径
        import random

        rnd = random.Random(seed)
        samples = [[matches[rnd.randrange(len(matches))] for _ in matches] for _ in range(int(rounds))]

    values: dict[str, list[float]] = {key: [] for key in keys}
    for sample in samples:
        ratings = _elo_pass(sample, keys, k, initial)
        for key in keys:
            values[key].append(ratings[key])
    out: dict[str, tuple[float, float]] = {}
    for key, vals in values.items():
        vals.sort()
        lo = vals[int(0.025 * (len(vals) - 1))]
        hi = vals[int(0.975 * (len(vals) - 1))]
        out[key] = (min(lo, hi), max(lo, hi))
    return out


def rank_strategies(ratings: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """按 Elo 排名返回排序列表（附带 rank 字段）。"""
    rows = []
    for key, entry in ratings.items():
        row = dict(entry)
        row["key"] = key
        rows.append(row)
    rows.sort(key=lambda r: (int(r.get("rank", 10**9)), -float(r.get("elo", 0.0)), str(r["key"])))
    return rows

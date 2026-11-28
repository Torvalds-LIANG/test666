"""Elo / 胜率矩阵 / Bradley-Terry 的数学与排序合理性测试。"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis.ratings import (
    DEFAULT_ELO,
    DEFAULT_K,
    bradley_terry_ratings,
    build_win_matrix,
    compute_ratings,
    elo_update,
    expected_score,
    rank_strategies,
)


def _match(index: int, a: str, b: str, winner: int | None,
           score: tuple[float, float] = (1.0, 0.0), error: str | None = None) -> dict:
    return {
        "index": index,
        "a_key": a,
        "b_key": b,
        "winner": winner,
        "score": [float(score[0]), float(score[1])],
        "seed_index": 0,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Elo 基础数学
# ---------------------------------------------------------------------------
def test_expected_score_symmetry():
    assert expected_score(1200, 1200) == pytest.approx(0.5)
    assert expected_score(1400, 1200) > 0.5
    assert expected_score(1200, 1400) < 0.5
    assert expected_score(1400, 1200) + expected_score(1200, 1400) == pytest.approx(1.0)


def test_elo_update_zero_sum_and_direction():
    new_a, new_b = elo_update(1200.0, 1200.0, 1.0)
    assert new_a == pytest.approx(1200.0 + DEFAULT_K / 2.0)
    assert new_b == pytest.approx(1200.0 - DEFAULT_K / 2.0)
    assert new_a + new_b == pytest.approx(2400.0)

    draw_a, draw_b = elo_update(1300.0, 1100.0, 0.5)
    assert draw_a < 1300.0 and draw_b > 1100.0  # 强者平局掉分、弱者平局涨分
    assert draw_a + draw_b == pytest.approx(2400.0)

    win_a, win_b = elo_update(1200.0, 1200.0, 1.0, k=32.0)
    assert win_a == pytest.approx(1216.0)
    assert win_b == pytest.approx(1184.0)


# ---------------------------------------------------------------------------
# 排名合理性
# ---------------------------------------------------------------------------
def _strong_beats_weak(n: int = 8) -> list[dict]:
    matches = []
    index = 0
    for _ in range(n):
        matches.append(_match(index, "strong", "weak", 0, (3.0, 0.0)))
        index += 1
    # 中策略与弱策略互有胜负（3:3）：偶数场 mid 先手胜、奇数场 weak 先手胜
    for i in range(n):
        a, b = ("mid", "weak") if i % 2 == 0 else ("weak", "mid")
        matches.append(_match(index, a, b, 0))
        index += 1
    return matches


def test_compute_ratings_orders_strong_above_weak():
    matches = _strong_beats_weak()
    keys = ["strong", "mid", "weak"]
    ratings = compute_ratings(matches, keys)
    assert set(ratings) == set(keys)
    assert ratings["strong"]["elo"] > ratings["weak"]["elo"]
    assert ratings["strong"]["elo"] > 1200.0
    assert ratings["weak"]["elo"] < 1200.0
    assert ratings["strong"]["rank"] == 1
    assert ratings["weak"]["rank"] == 3
    for entry in ratings.values():
        # CLI/Web 依赖的最小字段
        for field in ("elo", "wins", "losses", "draws", "matches", "display_name"):
            assert field in entry
        assert entry["wins"] + entry["losses"] + entry["draws"] == entry["matches"]
    assert ratings["strong"]["display_name"] == "strong"


def test_compute_ratings_ignores_error_matches_and_counts_them():
    matches = [
        _match(0, "a", "b", 0),
        _match(1, "a", "b", 0, error="RuntimeError: boom"),
        _match(2, "b", "a", 1),  # a 胜（b 为 A 方但 winner=1 表示 b 胜）
    ]
    ratings = compute_ratings(matches, ["a", "b"], {"a": "甲", "b": "乙"})
    assert ratings["a"]["matches"] == 2
    assert ratings["a"]["wins"] == 2
    assert ratings["a"]["errors"] == 1
    assert ratings["b"]["losses"] == 2
    assert ratings["a"]["display_name"] == "甲"


def test_draws_and_confidence_interval():
    matches = [_match(i, "a", "b", None, (0.0, 0.0)) for i in range(6)]
    ratings = compute_ratings(matches, ["a", "b"])
    assert ratings["a"]["draws"] == 6
    assert ratings["a"]["elo"] == pytest.approx(1200.0)
    assert ratings["b"]["elo"] == pytest.approx(1200.0)
    ci = ratings["a"]["elo_ci95"]
    assert ci is not None and len(ci) == 2 and ci[0] <= ci[1]
    assert ratings["a"]["bt_rating"] is not None


def test_bradley_terry_orders_strength():
    matches = _strong_beats_weak(6)
    bt = bradley_terry_ratings(matches, ["strong", "mid", "weak"])
    assert bt["strong"] > bt["weak"]
    assert bt["strong"] > bt["mid"] > bt["weak"]
    for value in bt.values():
        assert math.isfinite(value)


# ---------------------------------------------------------------------------
# 胜率矩阵
# ---------------------------------------------------------------------------
def test_win_matrix_symmetry_and_counts():
    matches = [
        _match(0, "a", "b", 0),
        _match(1, "b", "a", 1),   # b 胜（winner=1 => 实际 b? 这里 A=b,B=a, winner=1 => a 胜）
        _match(2, "a", "b", None),
    ]
    keys = ["a", "b", "c"]
    matrix = build_win_matrix(matches, keys)
    # 三策略两两都存在（含 0 场的 c）
    for a in keys:
        for b in keys:
            entry = matrix[a][b]
            for field in ("wins", "losses", "draws", "win_rate"):
                assert field in entry
    # 对称性：a 胜 b == b 负 a
    assert matrix["a"]["b"]["wins"] == matrix["b"]["a"]["losses"]
    assert matrix["a"]["b"]["losses"] == matrix["b"]["a"]["wins"]
    assert matrix["a"]["b"]["draws"] == matrix["b"]["a"]["draws"]
    # 场次：a-b 共 3 场；其中 a 胜 2（第 0 场、第 1 场），平 1
    assert matrix["a"]["b"]["wins"] == 2
    assert matrix["a"]["b"]["draws"] == 1
    assert matrix["a"]["b"]["win_rate"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    # 对角线为 0
    for a in keys:
        assert matrix[a][a]["matches"] == 0
    # 没有交集的 c
    assert matrix["a"]["c"]["matches"] == 0
    assert matrix["a"]["c"]["win_rate"] == 0.0


def test_win_matrix_rate_is_fraction_of_played():
    matches = [_match(i, "a", "b", 0) for i in range(2)] + [_match(2, "a", "b", None)]
    matrix = build_win_matrix(matches, ["a", "b"])
    assert matrix["a"]["b"]["matches"] == 3
    assert matrix["a"]["b"]["win_rate"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert matrix["b"]["a"]["win_rate"] == pytest.approx(0.0)
    assert matrix["b"]["a"]["matches"] == 3


def test_rank_strategies_sorted():
    matches = _strong_beats_weak(4)
    keys = ["strong", "mid", "weak"]
    ratings = compute_ratings(matches, keys)
    rows = rank_strategies(ratings)
    assert [row["key"] for row in rows] == ["strong", "mid", "weak"]
    assert [row["rank"] for row in rows] == [1, 2, 3]


def test_ratings_json_serializable():
    matches = _strong_beats_weak(3)
    ratings = compute_ratings(matches, ["strong", "mid", "weak"])
    text = json.dumps(ratings, ensure_ascii=False)
    assert json.loads(text)["strong"]["elo"] == ratings["strong"]["elo"]


def test_expected_score_formula_and_elo_ci_brackets_point():
    matches = []
    for i in range(4):
        matches.append(_match(i, "a", "b", 0))
    for i in range(2):
        matches.append(_match(10 + i, "a", "b", None))
    for i in range(4):
        matches.append(_match(20 + i, "a", "b", 1))
    ratings = compute_ratings(matches, ["a", "b"])
    entry = ratings["a"]
    assert entry["matches"] == 10
    assert entry["wins"] == 4 and entry["draws"] == 2 and entry["losses"] == 4
    # 报告“平均得分”必须与战绩自洽，而不是场均回合得分
    assert entry["expected_score"] == pytest.approx(0.5)
    lo, hi = entry["elo_ci95"]
    assert lo <= entry["elo"] <= hi
    # BT 只是补充强度，不等于 Elo 的 CI 中点
    assert entry["bt_rating"] == pytest.approx(1200.0, abs=1.0)

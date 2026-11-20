"""指标聚合（DESIGN §7）测试：stats 抽取、聚合、结局分布、两两表、缺陷判定。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis import metrics as M


# ---------------------------------------------------------------------------
# 构造测试数据
# ---------------------------------------------------------------------------
def _dog(distance: float = 10.0, avg_speed: float = 0.5, clearance: float = 0.4,
         danger: float = 2.0, near_miss: int = 1, smoothness: float = 0.2,
         idle: float = 0.5, reversals: float = 0.8) -> dict:
    return {
        "distance_traveled_m": distance,
        "avg_speed_mps": avg_speed,
        "max_speed_mps": avg_speed * 2.0,
        "time_moving_ratio": 0.8,
        "min_boundary_clearance_m": clearance,
        "time_in_danger_s": danger,
        "danger_entries": 3,
        "near_miss_count": near_miss,
        "idle_time_s": idle,
        "yaw_reversals_per_s": reversals,
        "cmd_smoothness": smoothness,
    }


def _engine_stats(clearance: float = 0.4) -> dict:
    """模拟 CORE 引擎的 stats 结构（dogs 列表 + 共享字段）。"""
    return {
        "dogs": [_dog(clearance=0.4), _dog(distance=20.0, avg_speed=0.8, clearance=clearance)],
        "closest_approach_m": 0.35,
        "collision_count": 1,
        "near_miss_count": 2,
        "active_sim_s": 30.0,
        "elapsed_sim_s": 33.0,
        "rounds": [],
    }


def _round(outcome: str, winner: int | None, duration: float = 5.0) -> dict:
    points = (0.0, 0.0)
    if winner == 0:
        points = (1.0, 0.0)
    elif winner == 1:
        points = (0.0, 1.0)
    return {"index": 0, "outcome": outcome, "winner": winner,
            "points": list(points), "duration": duration, "reason": ""}


def _summary(index: int, a: str, b: str, winner: int | None,
             rounds: list[dict], score: tuple[float, float],
             sensor_a: str = "realistic", sensor_b: str = "realistic",
             stats: dict | None = None, error: str | None = None) -> dict:
    stats = stats if stats is not None else _engine_stats()
    return {
        "index": index,
        "a_key": a,
        "b_key": b,
        "a_name": a,
        "b_name": b,
        "winner": winner,
        "score": [float(score[0]), float(score[1])],
        "rounds": rounds,
        "stats": stats,
        "metrics": M.extract_match_metrics(stats),
        "sensor_a": sensor_a,
        "sensor_b": sensor_b,
        "seed": 1,
        "error": error,
        "elapsed_s": 0.1,
    }


# ---------------------------------------------------------------------------
# stats 抽取与别名
# ---------------------------------------------------------------------------
def test_extract_match_metrics_from_core_like_stats():
    extracted = M.extract_match_metrics(_engine_stats(clearance=0.2))
    a, b = extracted["a"], extracted["b"]
    # avg_speed_mps -> avg_speed 别名
    assert a["avg_speed"] == pytest.approx(0.5)
    assert b["avg_speed"] == pytest.approx(0.8)
    assert a["max_speed"] == pytest.approx(1.0)
    assert a["distance_traveled_m"] == pytest.approx(10.0)
    assert b["min_boundary_clearance_m"] == pytest.approx(0.2)
    # 共享字段回填到单狗
    assert a["closest_approach_m"] == pytest.approx(0.35)
    assert a["collision_count"] == pytest.approx(1.0)
    # 引擎已在单狗 dict 里给出 near_miss_count（1），不会被共享值覆盖
    assert a["near_miss_count"] == 1
    assert extracted["common"]["closest_approach_m"] == pytest.approx(0.35)


def test_extract_dog_stats_flexible_layouts():
    layouts = {
        "dogs": {"dogs": [
            {"distance_traveled_m": 1.0, "avg_speed_mps": 0.1},
            {"distance_traveled_m": 2.0, "avg_speed_mps": 0.2},
        ]},
        "ab": {"a": {"distance_traveled_m": 1.0, "avg_speed_mps": 0.1},
               "b": {"distance_traveled_m": 2.0, "avg_speed_mps": 0.2}},
        "dog01": {"dog0": {"distance_traveled_m": 1.0, "avg_speed_mps": 0.1},
                  "dog1": {"distance_traveled_m": 2.0, "avg_speed_mps": 0.2}},
        "flat": {"distance_traveled_m": [1.0, 2.0], "avg_speed_mps": [0.1, 0.2]},
    }
    for name, stats in layouts.items():
        first = M.extract_dog_stats(stats, 0)
        second = M.extract_dog_stats(stats, 1)
        assert first["distance_traveled_m"] == pytest.approx(1.0), name
        assert second["distance_traveled_m"] == pytest.approx(2.0), name
        assert first["avg_speed"] == pytest.approx(0.1), name


# ---------------------------------------------------------------------------
# 结局归一化
# ---------------------------------------------------------------------------
def test_normalize_outcome_roles():
    assert M.normalize_outcome("a_out", 0) == "self_out"
    assert M.normalize_outcome("a_out", 1) == "opp_out"
    assert M.normalize_outcome("b_out", 0) == "opp_out"
    assert M.normalize_outcome("b_fell", 0) == "opp_fell"
    assert M.normalize_outcome("timeout_judge_b", 0) == "timeout_opp_win"
    assert M.normalize_outcome("unknown", 0) == "round_other"


# ---------------------------------------------------------------------------
# 聚合
# ---------------------------------------------------------------------------
def test_aggregate_metrics_counts_and_means():
    matches = [
        _summary(0, "a", "b", 0, [_round("b_out", 0, 4.0), _round("b_out", 0, 6.0)], (2.0, 0.0)),
        _summary(1, "b", "a", 1, [_round("a_out", 1, 5.0)], (0.0, 1.0)),   # a 为 B 方并获胜
        _summary(2, "a", "b", None, [_round("collision", None, 3.0)], (0.0, 0.0)),
    ]
    per = M.aggregate_metrics(matches, ["a", "b"], {"a": "甲", "b": "乙"})
    a = per["a"]
    b = per["b"]
    assert a["matches"] == 3 and b["matches"] == 3
    assert a["wins"] == 2 and a["draws"] == 1 and a["losses"] == 0
    assert b["wins"] == 0 and b["losses"] == 2 and b["draws"] == 1
    assert a["score_for"] == pytest.approx(3.0)
    assert a["avg_score_for"] == pytest.approx(1.0)
    assert a["win_rate"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    # 回合统计：a 参与 4 回合（index0 两回合 + index1/2 各一）
    assert a["rounds"] == 4
    assert a["round_wins"] == 3
    assert a["round_win_rate"] == pytest.approx(3.0 / 4.0)
    assert a["outcome_counts"]["b_out"] == 2
    assert a["outcome_counts"]["a_out"] == 1
    assert a["role_outcome_counts"]["opp_out"] == 3
    assert a["role_outcome_counts"]["collision"] == 1
    assert a["avg_round_duration_s"] == pytest.approx((4 + 6 + 5 + 3) / 4.0, abs=1e-6)
    # 指标均值：a 在 index0/index2 为 A 方狗（10m），index1 为 B 方狗（20m）
    means = a["metric_means"]
    assert means["distance_traveled_m"] == pytest.approx(40.0 / 3.0, abs=1e-6)
    assert means["avg_speed"] == pytest.approx((0.5 + 0.8 + 0.5) / 3.0, abs=1e-6)
    assert means["min_boundary_clearance_m"] == pytest.approx(0.4)
    assert b["metric_means"]["distance_traveled_m"] == pytest.approx(50.0 / 3.0, abs=1e-6)
    assert per["a"]["display_name"] == "甲"


def test_aggregate_metrics_ignores_error_matches_but_counts_errors():
    matches = [
        _summary(0, "a", "b", 0, [_round("b_out", 0)], (1.0, 0.0)),
        _summary(1, "a", "b", None, [], (0.0, 0.0), error="RuntimeError: boom"),
    ]
    per = M.aggregate_metrics(matches, ["a", "b"])
    assert per["a"]["matches"] == 1
    assert per["a"]["wins"] == 1
    assert per["a"]["errors"] == 1
    assert per["b"]["errors"] == 1


def test_aggregate_metrics_by_sensor_robustness():
    matches = [
        _summary(0, "a", "b", 0, [_round("b_out", 0)], (1.0, 0.0), sensor_a="ideal"),
        _summary(1, "a", "b", 1, [_round("a_out", 1)], (0.0, 1.0), sensor_a="harsh"),
        _summary(2, "a", "b", 0, [_round("b_out", 0)], (1.0, 0.0), sensor_a="ideal"),
    ]
    per = M.aggregate_metrics(matches, ["a", "b"])
    by_sensor = per["a"]["by_sensor"]
    assert set(by_sensor) == {"ideal", "harsh"}
    assert by_sensor["ideal"]["matches"] == 2
    assert by_sensor["ideal"]["win_rate"] == pytest.approx(1.0)
    assert by_sensor["harsh"]["win_rate"] == pytest.approx(0.0)
    rows = M.sensor_robustness(per)
    assert any(row["strategy"] == "a" and row["sensor"] == "ideal" for row in rows)


def test_overall_outcome_distribution():
    matches = [
        _summary(0, "a", "b", 0, [_round("b_out", 0), _round("collision", None)], (1.0, 0.0)),
        _summary(1, "a", "b", None, [_round("timeout_draw", None), _round("a_out", 1)], (0.0, 0.0)),
    ]
    dist = M.overall_outcome_distribution(matches)
    assert dist["b_out"]["count"] == 1
    assert dist["collision"]["count"] == 1
    assert dist["a_out"]["count"] == 1
    assert dist["families"]["out"]["count"] == 2
    assert dist["families"]["collision"]["count"] == 1
    assert dist["families"]["timeout"]["count"] == 1
    total = sum(v["count"] for k, v in dist.items() if k != "families")
    assert total == 4
    assert sum(v["ratio"] for k, v in dist.items() if k != "families") == pytest.approx(1.0)


def test_pair_aggregates():
    matches = [
        _summary(0, "a", "b", 0, [_round("b_out", 0)], (1.0, 0.0)),
        _summary(1, "b", "a", 1, [_round("b_out", 1)], (0.0, 1.0)),  # a 胜
        _summary(2, "a", "b", None, [_round("collision", None)], (0.0, 0.0)),
    ]
    rows = M.pair_aggregates(matches, ["a", "b"], {"a": "甲", "b": "乙"})
    assert len(rows) == 1
    row = rows[0]
    assert row["a_key"] == "a" and row["b_key"] == "b"
    assert row["matches"] == 3
    assert row["a_wins"] == 2 and row["b_wins"] == 0 and row["draws"] == 1
    assert row["a_win_rate"] == pytest.approx(2.0 / 3.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 缺陷判定（bugfinder 使用）
# ---------------------------------------------------------------------------
def test_victim_result_and_expected_score():
    assert M.victim_result(_summary(0, "a", "b", 0, [], (1.0, 0.0)), 0) == "win"
    assert M.victim_result(_summary(1, "a", "b", 1, [], (0.0, 1.0)), 0) == "loss"
    assert M.victim_result(_summary(2, "a", "b", None, [], (0.0, 0.0)), 0) == "draw"
    assert M.victim_result(_summary(3, "a", "b", None, [], (0.0, 0.0), error="x"), 0) == "error"
    assert M.victim_expected_score(_summary(0, "a", "b", 0, [], (1.0, 0.0)), 0) == 1.0
    assert M.victim_expected_score(_summary(1, "a", "b", 1, [], (0.0, 1.0)), 0) == 0.0
    assert M.victim_expected_score(_summary(2, "a", "b", None, [], (0.0, 0.0)), 0) == 0.5
    assert M.victim_expected_score(_summary(3, "a", "b", None, [], (0.0, 0.0), error="x"), 0) is None
    # victim 在 B 方时语义反转
    assert M.victim_result(_summary(4, "b", "a", 1, [], (0.0, 1.0)), 1) == "win"


def test_victim_failure_types():
    # victim = side0：b_out 是对手出界（victim 得分），不是问题事件
    m = _summary(0, "a", "b", 0, [_round("b_out", 0)], (1.0, 0.0))
    assert M.victim_failure_types(m, 0) == []
    # victim 输比赛 + 自己出界
    m = _summary(1, "a", "b", 1, [_round("a_out", 1)], (0.0, 1.0))
    assert M.victim_failure_types(m, 0) == ["loss", "self_out"]
    # victim = side1 时 a_out 是对手出界（victim 赢）
    m = _summary(2, "a", "b", 1, [_round("a_out", 1)], (0.0, 1.0))
    assert M.victim_failure_types(m, 1) == []
    # 碰撞 / 超时平局 / 摔倒：属于问题事件但比赛是平局（不产生 loss）
    m = _summary(3, "a", "b", None, [_round("collision", None), _round("timeout_draw", None),
                                     _round("a_fell", 1)], (0.0, 0.0))
    types = M.victim_failure_types(m, 0)
    assert types == ["collision", "fell", "timeout_draw"]
    # 超时判负：loss + timeout_loss
    m_timeout_loss = _summary(4, "a", "b", 1, [_round("timeout_judge_b", 1)], (0.0, 1.0))
    assert M.victim_failure_types(m_timeout_loss, 0) == ["loss", "timeout_loss"]
    # 双方同时出界
    m_both = _summary(5, "a", "b", None, [_round("both_out", None)], (0.0, 0.0))
    assert M.victim_failure_types(m_both, 0) == ["both_out"]
    # 错误场次只记 error
    m = _summary(6, "a", "b", None, [], (0.0, 0.0), error="RuntimeError: boom")
    assert M.victim_failure_types(m, 0) == ["error"]
    # 问题事件顺序稳定
    m = _summary(7, "a", "b", 1, [_round("a_out", 1), _round("a_fell", 1)], (0.0, 2.0))
    assert M.victim_failure_types(m, 0) == ["loss", "self_out", "fell"]

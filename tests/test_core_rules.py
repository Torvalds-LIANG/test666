"""CORE 规则判定测试：固定优先级（碰撞→移动失效→越界→超时）与边界三种模式。"""
from __future__ import annotations

import math

import pytest

from lite3_arena.core import arenas, profiles
from lite3_arena.core.rules import (
    OUTCOME_POINTS,
    boundary_clearance,
    judge_round_step,
    outcome_text,
    points_for,
    timeout_decision,
    winner_for,
)
from lite3_arena.core.types import ArenaSpec, DogState, RulesConfig
from test_core_support import fast_rules

ARENA = ArenaSpec(id="test_square_4m", name="规则测试方场 4×4",
                  polygon=((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)))
ROBOT_A = profiles.get_robot("lite3_pro")
ROBOT_B = profiles.get_robot("lite3_pro")
ROBOTS = (ROBOT_A, ROBOT_B)


def _dog(dog_id: int, pos: tuple[float, float], heading: float = 0.0,
         vel: tuple[float, float] = (0.0, 0.0), mobility_ok: bool = True) -> DogState:
    return DogState(id=dog_id, pos=pos, heading=heading, vel_body=vel, yaw_rate=0.0,
                    mobility_ok=mobility_ok)


def _evaluate(t: float = 1.0, round_t: float = 1.0,
              dogs: tuple[DogState, DogState] | None = None,
              rules: RulesConfig | None = None,
              contacts: tuple[tuple[int, int], ...] = (),
              mobility_ok: tuple[bool, bool] | None = None,
              force_timeout: bool = False):
    rules = rules or fast_rules(round_seconds=10.0)
    if dogs is None:
        dogs = (_dog(0, (0.0, 0.0)), _dog(1, (1.0, 0.0), math.pi))
    return judge_round_step(
        t=t, round_t=round_t, dogs=dogs, robots=ROBOTS, rules=rules,
        arena=ARENA, contact_pairs=contacts, mobility_ok=mobility_ok,
        force_timeout=force_timeout,
    )


class TestBoundaryModes:
    def test_clearance_center_mode(self) -> None:
        rules = fast_rules(boundary_mode="center")
        dog = _dog(0, (1.9, 0.0))  # 中心仍在场内（内切 2.0）
        assert boundary_clearance(dog, ROBOT_A, ARENA, rules) == pytest.approx(0.1)

    def test_body_mode_catches_body_over_line(self) -> None:
        rules = fast_rules(boundary_mode="body")
        dog = _dog(0, (1.9, 0.0), heading=0.0)  # 中心距边界 0.1 < 胶囊半径 0.185
        clearance = boundary_clearance(dog, ROBOT_A, ARENA, rules)
        assert clearance < 0.0
        # 同样位置在 center 模式下不算越界
        center_rules = fast_rules(boundary_mode="center")
        assert boundary_clearance(dog, ROBOT_A, ARENA, center_rules) > 0.0

    def test_margin_mode(self) -> None:
        rules = fast_rules(boundary_mode="margin", boundary_margin_m=0.3)
        dog = _dog(0, (1.8, 0.0))  # 中心距边界 0.2 < margin 0.3
        assert boundary_clearance(dog, ROBOT_A, ARENA, rules) == pytest.approx(-0.1)

    def test_boundary_mode_order(self) -> None:
        """同一位置：body 先出界、margin 次之、center 最后（与 Lead QA 一致）。"""
        pos = (1.75, 0.0)
        dog = _dog(0, pos, heading=0.0)
        clearances = {
            "body": boundary_clearance(dog, ROBOT_A, ARENA, fast_rules(boundary_mode="body")),
            "margin": boundary_clearance(dog, ROBOT_A, ARENA,
                                         fast_rules(boundary_mode="margin", boundary_margin_m=0.3)),
            "center": boundary_clearance(dog, ROBOT_A, ARENA, fast_rules(boundary_mode="center")),
        }
        assert clearances["body"] < 0.0
        assert clearances["margin"] < 0.0
        assert clearances["center"] > 0.0


class TestOutcomes:
    def test_a_out(self) -> None:
        dogs = (_dog(0, (2.5, 0.0)), _dog(1, (0.0, 0.0), math.pi))
        evaluation = _evaluate(dogs=dogs)
        assert evaluation.decision is not None
        d = evaluation.decision
        assert d.outcome == "a_out"
        assert d.winner == 1
        assert d.points == (0.0, 1.0)
        assert d.events and d.events[0]["type"] == "out"

    def test_b_out(self) -> None:
        dogs = (_dog(0, (0.0, 0.0)), _dog(1, (-2.5, 0.0), math.pi))
        d = _evaluate(dogs=dogs).decision
        assert d is not None and d.outcome == "b_out" and d.winner == 0
        assert d.points == (1.0, 0.0)

    def test_both_out(self) -> None:
        dogs = (_dog(0, (2.5, 0.0)), _dog(1, (-2.5, 0.0)))
        d = _evaluate(dogs=dogs).decision
        assert d is not None and d.outcome == "both_out"
        assert d.winner is None and d.points == (0.0, 0.0)
        assert d.events[0]["type"] == "both_out"

    def test_continue_when_inside(self) -> None:
        evaluation = _evaluate()
        assert evaluation.decision is None
        assert evaluation.clearances[0] > 0 and evaluation.clearances[1] > 0


class TestPriority:
    def test_collision_beats_out(self) -> None:
        dogs = (_dog(0, (2.5, 0.0)), _dog(1, (-2.5, 0.0)))
        d = _evaluate(dogs=dogs, contacts=((0, 1),)).decision
        assert d is not None and d.outcome == "collision"
        assert d.events[0]["type"] == "contact"

    def test_collision_beats_mobility(self) -> None:
        dogs = (_dog(0, (0.0, 0.0), mobility_ok=False), _dog(1, (1.0, 0.0)))
        d = _evaluate(dogs=dogs, contacts=((0, 1),)).decision
        assert d is not None and d.outcome == "collision"

    def test_mobility_beats_out(self) -> None:
        dogs = (_dog(0, (0.0, 0.0), mobility_ok=False), _dog(1, (-2.5, 0.0)))
        d = _evaluate(dogs=dogs).decision
        assert d is not None and d.outcome == "a_fell"
        assert d.points == (0.0, 1.0)

    def test_mobility_b_fell(self) -> None:
        dogs = (_dog(0, (0.0, 0.0)), _dog(1, (0.0, 1.0), mobility_ok=False))
        d = _evaluate(dogs=dogs).decision
        assert d is not None and d.outcome == "b_fell"
        assert d.winner == 0 and d.points == (1.0, 0.0)
        assert d.events[0]["type"] == "mobility_failure"

    def test_both_mobility_fail_draw(self) -> None:
        dogs = (_dog(0, (0.0, 0.0), mobility_ok=False),
                _dog(1, (1.0, 1.0), mobility_ok=False))
        d = _evaluate(dogs=dogs).decision
        assert d is not None and d.winner is None and d.points == (0.0, 0.0)

    def test_mobility_override(self) -> None:
        """mobility_ok 覆盖参数（引擎注入策略连续异常故障用）。"""
        d = _evaluate(mobility_ok=(False, True)).decision
        assert d is not None and d.outcome == "a_fell"


class TestTimeout:
    def test_timeout_draw(self) -> None:
        rules = fast_rules(round_seconds=2.0, timeout_outcome="draw")
        d = _evaluate(round_t=2.0, rules=rules).decision
        assert d is not None and d.outcome == "timeout_draw"
        assert d.points == (0.0, 0.0) and d.winner is None
        assert d.events[0]["type"] == "timeout"

    def test_timeout_not_yet(self) -> None:
        rules = fast_rules(round_seconds=2.0)
        assert _evaluate(round_t=1.99, rules=rules).decision is None

    def test_timeout_judge_center_a(self) -> None:
        rules = fast_rules(round_seconds=2.0, timeout_outcome="judge_center")
        dogs = (_dog(0, (0.1, 0.0)), _dog(1, (1.5, 0.0)))
        d = _evaluate(round_t=2.0, dogs=dogs, rules=rules).decision
        assert d is not None and d.outcome == "timeout_judge_a"
        assert d.winner == 0 and d.points == (1.0, 0.0)

    def test_timeout_judge_center_b(self) -> None:
        rules = fast_rules(round_seconds=2.0, timeout_outcome="judge_center")
        dogs = (_dog(0, (1.5, 0.0)), _dog(1, (-0.1, 0.0)))
        d = _evaluate(round_t=2.0, dogs=dogs, rules=rules).decision
        assert d is not None and d.outcome == "timeout_judge_b"
        assert d.winner == 1 and d.points == (0.0, 1.0)

    def test_force_timeout(self) -> None:
        d = _evaluate(round_t=0.1, force_timeout=True).decision
        assert d is not None and d.outcome.startswith("timeout")

    def test_timeout_decision_reason(self) -> None:
        decision = timeout_decision(
            t=5.0, round_t=5.0, dogs=(_dog(0, (0, 0)), _dog(1, (1, 0))),
            robots=ROBOTS, rules=fast_rules(round_seconds=5.0), arena=ARENA,
            reason="测试原因",
        )
        assert "测试原因" in decision.reason


class TestPushMode:
    def test_low_speed_contact_continues(self) -> None:
        rules = fast_rules(contact_mode="push", round_seconds=10.0)
        dogs = (_dog(0, (-0.1, 0.0), 0.0, vel=(0.05, 0.0)),
                _dog(1, (0.1, 0.0), math.pi, vel=(-0.05, 0.0)))
        evaluation = _evaluate(dogs=dogs, contacts=((0, 1),), rules=rules)
        assert evaluation.decision is None
        assert evaluation.clearances  # 仍给出净空

    def test_high_speed_contact_is_collision(self) -> None:
        rules = fast_rules(contact_mode="push", push_collision_speed_mps=0.8)
        # 两狗世界系速度相向（B 朝 +x 但机体后退），法向接近速度 = 2 m/s
        dogs = (_dog(0, (-0.1, 0.0), 0.0, vel=(1.0, 0.0)),
                _dog(1, (0.1, 0.0), 0.0, vel=(-1.0, 0.0)))
        d = _evaluate(dogs=dogs, contacts=((0, 1),), rules=rules).decision
        assert d is not None and d.outcome == "collision"

    def test_fault_mode_contact_always_collision(self) -> None:
        rules = fast_rules(contact_mode="fault")
        dogs = (_dog(0, (-0.1, 0.0), 0.0, vel=(0.01, 0.0)),
                _dog(1, (0.1, 0.0), math.pi, vel=(-0.01, 0.0)))
        d = _evaluate(dogs=dogs, contacts=((0, 1),), rules=rules).decision
        assert d is not None and d.outcome == "collision"


class TestScoreTables:
    def test_points_and_winner_tables(self) -> None:
        assert points_for("a_out") == (0.0, 1.0)
        assert points_for("b_out") == (1.0, 0.0)
        assert points_for("collision") == (0.0, 0.0)
        assert points_for("unknown_outcome") == (0.0, 0.0)
        assert winner_for("a_fell") == 1
        assert winner_for("b_fell") == 0
        assert winner_for("timeout_draw") is None
        assert winner_for("nonsense") is None

    def test_all_outcomes_covered(self) -> None:
        expected = {
            "a_out", "b_out", "collision", "both_out", "a_fell", "b_fell",
            "timeout_draw", "timeout_judge_a", "timeout_judge_b",
        }
        assert set(OUTCOME_POINTS) == expected
        for outcome in expected:
            assert outcome_text(outcome)

    def test_event_structure(self) -> None:
        dogs = (_dog(0, (2.5, 0.0)), _dog(1, (0.0, 0.0)))
        d = _evaluate(t=3.5, dogs=dogs).decision
        assert d is not None
        event = d.events[0]
        assert set(event) >= {"t", "type", "dogs", "text", "data"}
        assert event["t"] == pytest.approx(3.5)
        assert event["dogs"] == [0]
        assert isinstance(event["text"], str) and event["text"]

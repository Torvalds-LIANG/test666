"""策略 2.0 / 3.0（learned_game2_herd / learned_game2_herd_v2）内置化测试。"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.core.types import (
    ArenaSpec, MatchContext, Observation, OpponentObservation, RobotProfile, StrategySpec,
)
from lite3_arena.strategies import create_strategy, list_strategies

NEW_IDS = ("learned_game2_herd", "learned_game2_herd_v2")
ARENA = ArenaSpec(id="t", name="t", polygon=((-2, -2), (2, -2), (2, 2), (-2, 2)))


def _obs(pos=(0.0, 0.0), opponent=None, round_time_left=45.0):
    return Observation(
        t=1.0, round_index=0, round_time_left=round_time_left, self_id=0,
        pos=pos, heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0,
        opponent=opponent, arena=ARENA, own_score=0.0, opp_score=0.0, dt=0.02,
    )


def _opp(x=1.0, y=0.0, age=0.05):
    return OpponentObservation(pos=(x, y), vel=(0.0, 0.0), heading=0.0,
                               age=age, visible=True)


def test_new_presets_are_registered_and_named():
    registry = {cls.id: cls for cls in list_strategies()}
    for sid, version in zip(NEW_IDS, ("策略2.0", "策略3.0")):
        assert sid in registry, f"未注册预制策略 {sid}"
        cls = registry[sid]
        assert version in cls.name, f"{sid} 显示名未标注 {version}: {cls.name}"
        assert cls.description
        assert cls.params_schema
        assert {"standoff", "push_speed", "gap", "attack"} <= {
            p.key for p in cls.params_schema
        }
    # 3.0 额外有堵口开关
    assert "block" in {p.key for p in registry["learned_game2_herd_v2"].params_schema}


@pytest.mark.parametrize("sid", NEW_IDS)
def test_new_preset_actions_finite_and_robot_limited(sid: str):
    robot = RobotProfile(vx_max=0.70, vx_min=-0.40, vy_max=0.30, wz_max=1.20)
    strategy = create_strategy(StrategySpec(id=sid))
    strategy.reset(MatchContext(
        self_id=0, arena=ARENA, robot=robot, seed=42,
        round_index=0, control_hz=50.0,
    ))
    scenarios = [
        _obs(opponent=_opp(1.0, 0.2)),
        _obs(pos=(1.9, 0.0), opponent=_opp(1.2, 0.1)),
        _obs(opponent=None),
        _obs(round_time_left=150.0, opponent=_opp(0.8, 0.3)),
    ]
    for observation in scenarios:
        act = strategy.act(observation)
        for value in (act.vx, act.vy, act.wz):
            assert math.isfinite(value)
        assert -0.40 - 1e-9 <= act.vx <= 0.70 + 1e-9
        assert abs(act.vy) <= 0.30 + 1e-9
        assert abs(act.wz) <= 1.20 + 1e-9


def test_new_presets_are_deterministic_with_same_reset():
    for sid in NEW_IDS:
        seqs = []
        for _ in range(2):
            strategy = create_strategy(StrategySpec(id=sid))
            strategy.reset(MatchContext(
                self_id=0, arena=ARENA, robot=RobotProfile(), seed=7,
                round_index=0, control_hz=50.0,
            ))
            actions = []
            for i in range(5):
                act = strategy.act(_obs(opponent=_opp(1.0 + 0.02 * i, 0.2)))
                actions.append((round(act.vx, 6), round(act.vy, 6), round(act.wz, 6)))
            seqs.append(actions)
        assert seqs[0] == seqs[1], f"{sid} 同 seed/reset 行为不确定"

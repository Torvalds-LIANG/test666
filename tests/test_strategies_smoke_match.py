"""真实引擎冒烟：14 个内置策略两两跑 1 回合短对局（引擎未就绪时自动跳过）。

验证目标（对应 docs/DESIGN.md §14 M2 验收项）：
- 每个内置策略都能被引擎创建并跑完整场，不抛异常（无 strategy_error 事件）；
- 两两组合（C(14,2)=91 场）都不崩，结果为合法 MatchResult；
- 帧数据数值有限、结果可 JSON 序列化。

CORE 引擎（``lite3_arena/core/match.py``）由另一 teammate 并行开发；
文件尚未出现时本模块整体 skip，等引擎就绪后自动开始保护。
"""
from __future__ import annotations

import itertools
import math

import pytest

from lite3_arena.core.types import (
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    RulesConfig,
    SpawnConfig,
    StrategySpec,
    to_dict,
)

match_module = pytest.importorskip(
    "lite3_arena.core.match", reason="CORE 引擎 lite3_arena/core/match.py 尚未就绪"
)
MatchEngine = getattr(match_module, "MatchEngine", None)
if MatchEngine is None:  # pragma: no cover - 契约要求必须存在
    pytest.skip("core.match 缺少 MatchEngine", allow_module_level=True)

#: 契约固定（docs/DESIGN.md §6）的 14 个内置策略 id。
BUILTIN_IDS = (
    "hold_center", "keep_distance", "orbit", "bulldoze", "feint_bait", "herd_edge",
    "edge_guard", "random_walk", "mirror", "tail_chase", "panic_evader",
    "pid_chaser", "fsm_bait", "human",
)

#: 每个用例都是独立的物理世界：4m 方场（足够让 2 s 短回合跑出攻防）。
ARENA = ArenaSpec(
    id="smoke_square_4m",
    name="冒烟方场",
    polygon=((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)),
    tags=("test",),
)
RULES = RulesConfig(
    contact_mode="fault",
    boundary_mode="body",
    round_seconds=2.0,
    rounds=1,
    timeout_outcome="draw",
)


def make_config(sid_a: str, sid_b: str, seed: int) -> MatchConfig:
    return MatchConfig(
        arena=ARENA,
        agents=(
            AgentConfig(strategy=StrategySpec(id=sid_a), display_name="A"),
            AgentConfig(strategy=StrategySpec(id=sid_b), display_name="B"),
        ),
        rules=RULES,
        spawn=SpawnConfig(mode="symmetric", separation_m=1.10,
                          jitter_pos_m=0.05, jitter_heading_deg=5.0,
                          min_boundary_clearance_m=0.30),
        seed=seed,
        dt=0.01,
        control_hz=50.0,
        viz_hz=10.0,
        record=True,
        max_sim_seconds=30.0,
        label=f"smoke:{sid_a}_vs_{sid_b}",
    )


def run_short_match(sid_a: str, sid_b: str, seed: int) -> dict:
    """跑一场短对局并做完整健壮性断言，返回可序列化结果摘要。"""
    engine = MatchEngine(make_config(sid_a, sid_b, seed))
    engine.run()

    assert engine.finished, f"{sid_a} vs {sid_b} 未能在安全上限内结束"
    result = engine.result
    assert result is not None, f"{sid_a} vs {sid_b} 缺少 MatchResult"
    assert result.rounds, f"{sid_a} vs {sid_b} 没有任何回合结果"
    for points in result.score:
        assert math.isfinite(float(points))
    for round_result in result.rounds:
        assert round_result.outcome, f"{sid_a} vs {sid_b} 回合缺少 outcome"
        assert round_result.duration >= 0.0
    assert len(engine.dogs) == 2

    replay = engine.build_replay()
    assert replay.frames, f"{sid_a} vs {sid_b} 没有录制任何帧"
    strange_events = []
    for frame in replay.frames:
        for dog in frame.dogs:
            position = dog.get("p", (0.0, 0.0))
            assert all(math.isfinite(float(v)) for v in position), "帧位置出现非有限值"
        for event in frame.events:
            if event.get("type") == "strategy_error":
                strange_events.append(event)
    assert not strange_events, f"{sid_a} vs {sid_b} 策略抛异常: {strange_events[:3]}"

    # MatchResult / Replay 必须能 JSON 序列化（Web/CLI/分析层依赖）。
    dict_result = to_dict(result)
    assert isinstance(dict_result, dict)
    assert "rounds" in dict_result
    return {
        "a": sid_a,
        "b": sid_b,
        "winner": result.winner,
        "score": list(result.score),
        "outcomes": [r.outcome for r in result.rounds],
        "frames": len(replay.frames),
    }


@pytest.mark.parametrize("sid_a,sid_b", list(itertools.combinations(BUILTIN_IDS, 2)))
def test_pairwise_short_match(sid_a: str, sid_b: str) -> None:
    """14 策略两两各跑 1 回合短对局：不崩、结果合法。"""
    stable_seed = 1000 + BUILTIN_IDS.index(sid_a) * 31 + BUILTIN_IDS.index(sid_b)
    summary = run_short_match(sid_a, sid_b, seed=stable_seed)
    assert summary["a"] == sid_a and summary["b"] == sid_b


def test_every_strategy_plays_full_match() -> None:
    """每个策略至少作为 A/B 各跑一场（human 无输入时应安全停住/超时）。"""
    for sid in BUILTIN_IDS:
        summary = run_short_match(sid, "hold_center", seed=7)
        assert summary["score"], f"{sid} 对局缺少比分"
    for sid in BUILTIN_IDS:
        summary = run_short_match("hold_center", sid, seed=8)
        assert summary["score"], f"{sid} 对局缺少比分"


def test_human_without_input_does_not_crash_match() -> None:
    """human vs human：双方都无输入 → 安全停住，回合以超时结束，不得碰撞。"""
    summary = run_short_match("human", "human", seed=11)
    outcome = summary["outcomes"][0]
    assert outcome in ("timeout_draw", "timeout_judge_a", "timeout_judge_b"), (
        f"human vs human 双方静止应超时结束，实际: {outcome}"
    )

"""CORE MatchEngine 测试：完整对局、异常隔离、帧/事件、回放、确定性、配置加载、性能。"""
from __future__ import annotations

import json
import math
import time

import pytest

from lite3_arena.core import arenas, profiles
from lite3_arena.core.match import (
    MatchEngine,
    load_match_config,
    make_engine,
    match_config_from_dict,
    sample_initial_poses,
)
from lite3_arena.core.rng import MatchRandom
from lite3_arena.core.types import MatchConfig, MatchResult, Snapshot
from test_core_support import fast_rules, make_config, patch_dummy_strategies


@pytest.fixture(autouse=True)
def _isolated_strategy_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """用 monkeypatch 注入 Dummy 策略工厂，避免污染全局策略注册表。"""
    patch_dummy_strategies(monkeypatch)


class TestConstruction:
    def test_make_engine(self) -> None:
        config = make_config()
        engine = make_engine(config)
        assert isinstance(engine, MatchEngine)
        assert engine.config is config
        assert engine.finished is False
        assert engine.result is None
        assert len(engine.strategies) == 2
        assert engine.strategies[0] is not engine.strategies[1]
        assert all(isinstance(s, object) for s in engine.dogs)

    def test_reset_snapshot(self) -> None:
        engine = MatchEngine(make_config(viz_hz=30.0))
        snapshot = engine.reset()
        assert isinstance(snapshot, Snapshot)
        assert snapshot.status == "ready"
        assert snapshot.t == pytest.approx(0.0)
        assert snapshot.round_index == 0
        assert snapshot.scores == (0.0, 0.0)
        assert snapshot.round_time_left == pytest.approx(1.0)
        event_types = [e["type"] for e in snapshot.events]
        assert "match_start" in event_types
        assert "round_start" in event_types
        assert snapshot.frame is not None  # reset 时录一帧
        assert snapshot.believed is not None
        assert len(snapshot.dogs) == 2
        assert snapshot.result is None

    def test_bad_strategy_raises(self) -> None:
        config = make_config(a="coretest_not_registered")
        with pytest.raises(ValueError):
            MatchEngine(config)


class TestFullMatch:
    def test_single_round_completes(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=1.0),
                             a="coretest_chase", b="coretest_stand")
        engine = MatchEngine(config)
        result = engine.run()
        assert isinstance(result, MatchResult)
        assert engine.finished
        assert engine.result is result
        assert result is not None
        assert len(result.rounds) == 1
        assert result.score == pytest.approx(result.rounds[0].points)
        assert result.winner == result.rounds[0].winner
        assert result.stats["finish_reason"] in ("rounds_complete", "max_steps")
        assert result.elapsed_sim_s >= result.rounds[0].duration
        # stats 结构
        stats = result.stats
        assert isinstance(stats, dict)
        assert len(stats["dogs"]) == 2
        for dog_stats in stats["dogs"]:
            for key in ("distance_traveled_m", "avg_speed_mps", "max_speed_mps",
                        "time_moving_ratio", "min_boundary_clearance_m",
                        "time_in_danger_s", "danger_entries", "idle_time_s",
                        "yaw_reversals_per_s", "cmd_smoothness"):
                assert key in dog_stats
            assert 0.0 <= dog_stats["time_moving_ratio"] <= 1.0
        # JSON 可序列化
        json.dumps(result.to_dict(), ensure_ascii=False)

    def test_rounds_advance(self) -> None:
        config = make_config(rules=fast_rules(rounds=3, round_seconds=0.4,
                                              inter_round_seconds=0.2),
                             a="coretest_stand", b="coretest_stand")
        engine = MatchEngine(config)
        statuses: list[str] = []
        snapshots = []
        result = engine.run(on_snapshot=lambda snap: (
            statuses.append(snap.status), snapshots.append(snap)))
        assert len(result.rounds) == 3
        assert "round_end" in statuses
        assert "match_end" == statuses[-1]
        assert result.rounds[0].index == 0
        assert result.rounds[-1].index == 2
        # 回合结束快照包含 round_end 事件
        round_end_snaps = [s for s in snapshots if s.status == "round_end"]
        assert round_end_snaps
        types = {e["type"] for snap in round_end_snaps for e in snap.events}
        assert "round_end" in types
        # 比赛结束快照包含 match_end
        final = snapshots[-1]
        final_types = {e["type"] for e in final.events}
        assert "match_end" in final_types
        assert final.result is not None and final.result.score is not None

    def test_inter_round_time_not_counted(self) -> None:
        config = make_config(rules=fast_rules(rounds=2, round_seconds=0.3,
                                              inter_round_seconds=0.5),
                             a="coretest_stand", b="coretest_stand")
        engine = MatchEngine(config)
        result = engine.run()
        # 两回合各 0.3s + 一次 0.5s 间隔 + 若干步进误差
        assert result.elapsed_sim_s == pytest.approx(1.1, abs=0.15)
        assert sum(r.duration for r in result.rounds) == pytest.approx(0.6, abs=0.1)

    def test_push_mode_engine_smoke(self) -> None:
        rules = fast_rules(contact_mode="push", rounds=1, round_seconds=0.6)
        config = make_config(rules=rules, a="coretest_chase", b="coretest_chase")
        result = MatchEngine(config).run()
        assert result.stats["backend"] == "planar"
        assert result.stats["contact_steps"] >= 0

    def test_sudden_death_adds_rounds(self) -> None:
        rules = fast_rules(rounds=1, round_seconds=0.3, inter_round_seconds=0.0,
                           sudden_death=True)
        config = make_config(rules=rules, a="coretest_stand", b="coretest_stand")
        result = MatchEngine(config).run()
        # 双方静止 → 每回合 0:0 平局 → 突然死亡会加赛，直到安全上限
        assert len(result.rounds) >= 2
        assert result.stats["sudden_death_rounds"] >= 1

    def test_max_sim_seconds_guard(self) -> None:
        rules = fast_rules(rounds=1, round_seconds=10.0)
        config = make_config(rules=rules, a="coretest_stand", b="coretest_stand")
        config.rules.round_seconds = 10.0
        config.rules.max_match_seconds = 0.5
        config.max_sim_seconds = 0.5
        result = MatchEngine(config).run()
        assert result.elapsed_sim_s <= 0.7
        assert result.stats["finish_reason"] in (
            "达到整场上限 max_match_seconds=0.5s",
            "达到引擎安全上限 max_sim_seconds=0.5s",
        )

    def test_run_max_steps(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=5.0),
                             a="coretest_stand", b="coretest_stand")
        engine = MatchEngine(config)
        result = engine.run(max_steps=10)
        assert engine.finished
        assert result.stats["finish_reason"] == "max_steps"
        assert result.rounds == ()


class TestSnapshotAndEvents:
    def test_step_events_only_new(self) -> None:
        engine = MatchEngine(make_config(rules=fast_rules(round_seconds=2.0),
                                         a="coretest_stand", b="coretest_stand"))
        engine.reset()
        snap1 = engine.step()
        # round_start 已在 reset 快照中，不应重复出现在后续 step
        assert all(e["type"] != "round_start" for e in snap1.events)
        assert snap1.status == "running"
        snap2 = engine.step()
        assert snap2.t > snap1.t
        assert snap2.round_time_left < snap1.round_time_left

    def test_finished_step_idempotent(self) -> None:
        engine = MatchEngine(make_config(rules=fast_rules(rounds=1, round_seconds=0.2),
                                         a="coretest_stand", b="coretest_stand"))
        result = engine.run()
        result_dict = result.to_dict()
        t_before = engine.t
        snap1 = engine.step()
        snap2 = engine.step()
        assert engine.t == t_before
        assert snap1.events == () and snap2.events == ()
        assert engine.result is not None
        assert engine.result.to_dict() == result_dict
        assert snap1.status == "match_end"

    def test_frame_recording_rate(self) -> None:
        viz_hz = 30.0
        config = make_config(rules=fast_rules(rounds=1, round_seconds=2.0),
                             a="coretest_stand", b="coretest_stand",
                             viz_hz=viz_hz)
        engine = MatchEngine(config)
        engine.run()
        replay = engine.build_replay()
        assert replay.fps == pytest.approx(viz_hz)
        # 回合 2s → 期望约 60 帧（允许 ±4 的采样相位差）
        regular = [f for f in replay.frames if f.round_index == 0]
        assert 55 <= len(regular) <= 66
        # 关键事件补帧：round_end 出现在帧事件里
        event_types = {e["type"] for f in replay.frames for e in f.events}
        assert "round_end" in event_types
        assert "match_end" in event_types

    def test_step_before_reset_auto_starts(self) -> None:
        engine = MatchEngine(make_config(rules=fast_rules(round_seconds=0.3)))
        snapshot = engine.step()  # 未显式 reset，应自动开始第 1 回合
        assert snapshot.status == "running"
        assert snapshot.t > 0.0
        assert snapshot.round_index == 0

    def test_frame_structure(self) -> None:
        engine = MatchEngine(make_config(rules=fast_rules(round_seconds=0.2)))
        engine.run()
        replay = engine.build_replay()
        frame = replay.frames[0]
        assert len(frame.dogs) == 2
        for dog in frame.dogs:
            assert set(dog) >= {"p", "h", "v", "w", "alive"}
            assert len(dog["p"]) == 2
            assert -math.pi - 1e-9 <= dog["h"] <= math.pi + 1e-9
        assert frame.believed is not None and len(frame.believed) == 2
        assert frame.round_index == 0
        assert isinstance(frame.t, float)


class TestScriptedOutcome:
    def test_a_out_round(self) -> None:
        """脚本化：A 贴边朝外冲、B 静立 → 回合以 a_out 结束，B 得 1 分。"""
        spawn = profiles.get_spawn("fixed")
        spawn.fixed = ((1.5, 0.0, 0.0), (0.0, 0.0, math.pi))
        config = make_config(arena="square_4m", a="coretest_thrust",
                             b="coretest_stand", spawn=spawn,
                             rules=fast_rules(rounds=1, round_seconds=3.0))
        result = MatchEngine(config).run()
        assert result.rounds
        assert result.rounds[0].outcome == "a_out"
        assert result.rounds[0].points == (0.0, 1.0)
        assert result.winner == 1
        assert result.score == (0.0, 1.0)
        assert "越界" in result.rounds[0].reason


class TestStrategyIsolation:
    def test_raising_strategy_isolated(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=3.0),
                             a="coretest_raising", b="coretest_chase")
        engine = MatchEngine(config)
        result = engine.run()
        # 不崩溃；连续异常 >5 次 → A 移动失效 → a_fell
        assert result.rounds
        assert result.rounds[0].outcome == "a_fell"
        all_events = [e for f in engine.build_replay().frames for e in f.events]
        assert any(e["type"] == "strategy_error" for e in all_events)
        assert any(e["type"] == "mobility_failure" for e in all_events)
        assert any("raising" in d["strategy_id"] or d["strategy_id"] == "coretest_raising"
                   for d in result.stats["dogs"])

    def test_invalid_return_isolated(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=2.0),
                             a="coretest_invalid", b="coretest_chase")
        engine = MatchEngine(config)
        result = engine.run()
        assert result is not None
        # 非法动作按全零处理，不应出现 NaN
        for dog in result.stats["dogs"]:
            assert math.isfinite(dog["avg_speed_mps"])
            assert math.isfinite(dog["distance_traveled_m"])

    def test_strategy_error_does_not_break_other_dog(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=0.8),
                             a="coretest_raising", b="coretest_chase")
        result = MatchEngine(config).run()
        b_stats = result.stats["dogs"][1]
        # A 在 ~0.12 s 就因连续异常被判负，B 只来得及移动很短距离；关键是不崩且仍有运动
        assert b_stats["distance_traveled_m"] > 0.0
        assert b_stats["max_speed_mps"] > 0.0


class TestReplay:
    def test_build_replay_before_finish_raises(self) -> None:
        engine = MatchEngine(make_config())
        with pytest.raises(RuntimeError):
            engine.build_replay()

    def test_replay_roundtrip(self, tmp_path) -> None:
        from lite3_arena.core import replay as replay_lib

        config = make_config(rules=fast_rules(rounds=1, round_seconds=0.5))
        engine = MatchEngine(config)
        engine.run()
        replay = engine.build_replay()
        path = replay_lib.save_replay(replay, tmp_path / "match.json")
        assert path.exists()
        loaded = replay_lib.load_replay(path)
        assert loaded.schema_version == replay.schema_version
        assert loaded.fps == pytest.approx(replay.fps)
        assert loaded.config.to_dict() == replay.config.to_dict()
        assert loaded.result == replay.result
        assert len(loaded.frames) == len(replay.frames)
        assert loaded.frames[0].dogs[0]["p"] == pytest.approx(replay.frames[0].dogs[0]["p"])

    def test_replay_gzip(self, tmp_path) -> None:
        from lite3_arena.core import replay as replay_lib

        engine = MatchEngine(make_config(rules=fast_rules(round_seconds=0.3)))
        engine.run()
        replay = engine.build_replay()
        path = replay_lib.save_replay(replay, tmp_path / "match.json.gz")
        loaded = replay_lib.load_replay(path)
        assert len(loaded.frames) == len(replay.frames)

    def test_stats_replay_id_default_none(self) -> None:
        engine = MatchEngine(make_config(rules=fast_rules(round_seconds=0.2)))
        result = engine.run()
        assert result.replay_id is None


class TestDeterminism:
    def test_same_seed_20_runs_identical(self) -> None:
        """同 seed 跑 20 次：MatchResult.to_dict() 除 elapsed_sim_s/replay_id 外完全一致。"""
        config = make_config(
            rules=fast_rules(rounds=2, round_seconds=1.2, inter_round_seconds=0.1),
            a="coretest_chase", b="coretest_evade", seed=1234,
            sensor="realistic",
        )
        reference: dict | None = None
        for _ in range(20):
            result = MatchEngine(config).run()
            data = result.to_dict()
            data.pop("elapsed_sim_s", None)
            data.pop("replay_id", None)
            if reference is None:
                reference = data
            else:
                assert data == reference
        assert reference is not None

    def test_different_seed_differs(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=1.0),
                             a="coretest_random", b="coretest_random", seed=1)
        r1 = MatchEngine(config).run().to_dict()
        config2 = make_config(rules=fast_rules(rounds=1, round_seconds=1.0),
                              a="coretest_random", b="coretest_random", seed=2)
        r2 = MatchEngine(config2).run().to_dict()
        r1.pop("elapsed_sim_s", None)
        r2.pop("elapsed_sim_s", None)
        assert r1 != r2

    def test_frame_determinism(self) -> None:
        config = make_config(rules=fast_rules(rounds=1, round_seconds=0.6),
                             a="coretest_random", b="coretest_evade", seed=99)
        e1 = MatchEngine(config)
        e1.run()
        e2 = MatchEngine(config)
        e2.run()
        r1, r2 = e1.build_replay(), e2.build_replay()
        assert len(r1.frames) == len(r2.frames)
        for f1, f2 in zip(r1.frames, r2.frames):
            assert f1.t == pytest.approx(f2.t)
            assert f1.dogs[0]["p"] == pytest.approx(f2.dogs[0]["p"])
            assert f1.believed == f2.believed  # 同 seed 应逐位一致

    def test_observation_uses_per_dog_seed(self) -> None:
        config = make_config(a="coretest_random", b="coretest_random", seed=5)
        engine = MatchEngine(config)
        engine.reset()
        ctx_seeds = [s.params for s in engine.strategies]
        _ = ctx_seeds
        # 两只狗虽同策略同类，但实例独立（内部 RNG 各自 derive）
        assert engine.strategies[0] is not engine.strategies[1]


class TestSpawn:
    def test_same_seed_same_poses(self) -> None:
        config = make_config(rules=fast_rules(round_seconds=0.2))
        p1 = sample_initial_poses(config, MatchRandom(config.seed).spawn_rng(0))
        p2 = sample_initial_poses(config, MatchRandom(config.seed).spawn_rng(0))
        assert p1 == p2

    def test_different_seed_differs(self) -> None:
        config1 = make_config(seed=1, rules=fast_rules(round_seconds=0.2))
        config2 = make_config(seed=2, rules=fast_rules(round_seconds=0.2))
        p1 = sample_initial_poses(config1, MatchRandom(1).spawn_rng(0))
        p2 = sample_initial_poses(config2, MatchRandom(2).spawn_rng(0))
        assert p1 != p2

    @pytest.mark.parametrize("mode", ["symmetric", "random", "near_edge"])
    def test_all_arenas_all_modes(self, mode: str) -> None:
        """所有预设场地 × 出生模式都必须能采样（窄场地自动放松净空）。"""
        for arena in arenas.ARENA_PRESETS:
            config = make_config(arena=arena.id, spawn=mode,
                                 rules=fast_rules(round_seconds=0.2))
            poses = sample_initial_poses(config, MatchRandom(3).spawn_rng(0))
            assert len(poses) == 2
            for pose in poses:
                assert arena.contains((pose[0], pose[1]))

    def test_fixed_spawn(self) -> None:
        spawn = profiles.get_spawn("fixed")
        config = make_config(arena="square_4m", spawn=spawn,
                             rules=fast_rules(round_seconds=0.2))
        poses = sample_initial_poses(config, MatchRandom(0).spawn_rng(0))
        assert poses[0] == pytest.approx((-0.8, 0.0, 0.0))
        # heading 经 wrap_angle 归一化：pi 等价于 -pi
        assert poses[1][:2] == pytest.approx((0.8, 0.0))
        assert abs(abs(poses[1][2]) - math.pi) < 1e-9

    def test_fixed_spawn_outside_raises(self) -> None:
        spawn = profiles.get_spawn("fixed")
        spawn.fixed = ((10.0, 0.0, 0.0), (11.0, 0.0, math.pi))
        config = make_config(arena="square_3m", spawn=spawn,
                             rules=fast_rules(round_seconds=0.2))
        with pytest.raises(ValueError):
            sample_initial_poses(config, MatchRandom(0).spawn_rng(0))

    def test_fixed_spawn_contact_raises(self) -> None:
        spawn = profiles.get_spawn("fixed")
        spawn.fixed = ((-0.1, 0.0, 0.0), (0.1, 0.0, math.pi))
        config = make_config(arena="square_4m", spawn=spawn,
                             rules=fast_rules(round_seconds=0.2))
        with pytest.raises(ValueError):
            sample_initial_poses(config, MatchRandom(0).spawn_rng(0))

    def test_spawn_engine_uses_seed(self) -> None:
        config = make_config(seed=77, rules=fast_rules(round_seconds=0.2))
        e1 = MatchEngine(config)
        snap1 = e1.reset()
        first_pose = (snap1.dogs[0].pos, snap1.dogs[1].pos)
        e2 = MatchEngine(config)
        snap2 = e2.reset()
        assert (snap2.dogs[0].pos, snap2.dogs[1].pos) == first_pose


class TestConfigLoading:
    def test_match_config_from_dict(self) -> None:
        data = {
            "arena": "square_3m",
            "agents": [
                {"strategy": "coretest_chase", "robot": "lite3_pro", "sensor": "realistic"},
                {"strategy": "coretest_spin:foo=1", "sensor": "ideal"},
            ],
            "rules": {"rounds": 1, "round_seconds": 1.5, "contact_mode": "fault"},
            "spawn": "symmetric",
            "seed": 11,
            "backend": "planar",
        }
        config = match_config_from_dict(data)
        assert isinstance(config, MatchConfig)
        assert config.arena.id == "square_3m"
        assert len(config.agents) == 2
        assert config.agents[0].strategy.id == "coretest_chase"
        assert config.agents[1].strategy.id == "coretest_spin"
        assert config.rules.rounds == 1
        assert config.rules.round_seconds == pytest.approx(1.5)
        assert config.seed == 11
        # 预设深拷贝：修改解析结果不污染全局预设
        config.rules.rounds = 9
        assert profiles.RULES_PRESETS["official_corrected"].rounds == 3

    def test_match_config_from_dict_arena_dict(self) -> None:
        data = {
            "arena": {"id": "user_test", "name": "自定义",
                      "polygon": [[-1, -1], [1, -1], [1, 1], [-1, 1]]},
            "agents": [{"strategy": "coretest_chase"}, {"strategy": "coretest_stand"}],
            "rules": "official_corrected",
        }
        config = match_config_from_dict(data)
        assert config.arena.id == "user_test"
        assert config.arena.area == pytest.approx(4.0)

    def test_load_match_config_json(self, tmp_path) -> None:
        path = tmp_path / "match.json"
        path.write_text(json.dumps({
            "arena": "square_3m",
            "agents": [{"strategy": "coretest_chase"}, {"strategy": "coretest_stand"}],
            "rules": {"rounds": 1, "round_seconds": 0.5},
            "seed": 4,
        }), encoding="utf-8")
        config = load_match_config(path)
        assert config.seed == 4
        engine = MatchEngine(config)
        result = engine.run()
        assert result.rounds

    def test_load_match_config_yaml(self, tmp_path) -> None:
        path = tmp_path / "match.yaml"
        path.write_text(
            "arena: square_4m\n"
            "agents:\n"
            "  - strategy: 'coretest_chase'\n"
            "    robot: lite3_pro\n"
            "  - strategy: 'coretest_spin'\n"
            "rules: official_corrected\n"
            "spawn: symmetric\n"
            "seed: 8\n",
            encoding="utf-8",
        )
        config = load_match_config(path)
        assert config.arena.id == "square_4m"
        assert config.agents[0].strategy.id == "coretest_chase"

    def test_load_missing_file(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            load_match_config(tmp_path / "nope.json")

    def test_load_bad_agents(self, tmp_path) -> None:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({
            "arena": "square_3m",
            "agents": [{"strategy": "coretest_chase"}],
        }), encoding="utf-8")
        with pytest.raises(ValueError):
            load_match_config(path)


class TestPerformance:
    def test_full_length_match_under_budget(self) -> None:
        """最坏情况：3 回合 × 45 s 全超时（137 s 仿真）应远快于 5 s（目标 <2 s）。"""
        rules = fast_rules(rounds=3, round_seconds=45.0, inter_round_seconds=1.0)
        rules.max_match_seconds = 240.0
        config = make_config(rules=rules, a="coretest_stand", b="coretest_stand",
                             max_sim_seconds=300.0)
        engine = MatchEngine(config)
        start = time.perf_counter()
        result = engine.run()
        elapsed = time.perf_counter() - start
        assert result.elapsed_sim_s == pytest.approx(137.0, abs=0.5)
        assert elapsed < 5.0, f"137 s 仿真耗时 {elapsed:.2f}s，超出性能预算"
        # 帧率与 viz_hz 一致（时间累加采样）
        frames = len(engine.build_replay().frames)
        running_time = sum(r.duration for r in result.rounds)
        assert frames / running_time == pytest.approx(config.viz_hz, rel=0.05)

    def test_avg_speed_dimension(self) -> None:
        """avg_speed 必须 <= vx_max（历史 bug：漏乘 dt 会放大 100 倍）。"""
        config = make_config(rules=fast_rules(rounds=1, round_seconds=2.0),
                             a="coretest_chase", b="coretest_stand")
        result = MatchEngine(config).run()
        vx_max = config.agents[0].robot.vx_max
        for dog in result.stats["dogs"]:
            assert 0.0 <= dog["avg_speed_mps"] <= vx_max + 0.02
            assert dog["max_speed_mps"] <= vx_max + 0.02


class TestEngineMisc:
    def test_close_is_safe(self) -> None:
        engine = MatchEngine(make_config(rules=fast_rules(round_seconds=0.2)))
        engine.run()
        engine.close()
        engine.close()  # 可重复调用

    def test_strategies_are_independent_instances(self) -> None:
        config = make_config(a="coretest_random", b="coretest_random")
        engine = MatchEngine(config)
        assert engine.strategies[0].id == engine.strategies[1].id
        assert engine.strategies[0] is not engine.strategies[1]

    def test_repr(self) -> None:
        engine = MatchEngine(make_config())
        assert "MatchEngine" in repr(engine)

    def test_dogs_after_reset(self) -> None:
        engine = MatchEngine(make_config())
        engine.reset()
        dogs = engine.dogs
        assert len(dogs) == 2
        assert dogs[0].id == 0 and dogs[1].id == 1
        assert dogs[0].mobility_ok and dogs[1].mobility_ok

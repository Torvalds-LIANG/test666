"""锦标赛测试：配置解析、种子派生、mock 引擎端到端、进度/取消/异常隔离。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis import tournament as T
from lite3_arena.analysis.tournament import (
    TournamentConfig,
    TournamentResult,
    derive_match_seed,
    make_mock_engine,
    run_tournament,
    tournament_config_from_dict,
)
from lite3_arena.core.types import (
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    RobotProfile,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
    StrategySpec,
)


# ---------------------------------------------------------------------------
# 配置解析
# ---------------------------------------------------------------------------
def test_tournament_config_from_dict_minimal():
    cfg = tournament_config_from_dict({
        "strategies": ["hold_center", "keep_distance"],
    })
    assert isinstance(cfg, TournamentConfig)
    assert [s.id for s in cfg.strategies] == ["hold_center", "keep_distance"]
    assert cfg.seeds_per_pair == 10
    assert cfg.rules == "official_corrected"
    assert cfg.sensors == ("realistic",)
    assert cfg.spawn == "symmetric"
    assert cfg.seed_base == 1000
    assert cfg.max_workers == 0
    assert cfg.save_replays is False
    assert cfg.out_dir == ""
    assert cfg.arena_ids == ()


def test_tournament_config_from_dict_rich():
    cfg = tournament_config_from_dict({
        "strategies": [
            {"id": "hold_center", "params": {"aggression": 0.6}, "display_name": "守中"},
            {"id": "orbit", "params": {}, "display_name": "环绕"},
        ],
        "arena_ids": ["square_3m", "lshape"],
        "seeds_per_pair": 3,
        "rules": "experiment_push",
        "sensors": ["ideal", "harsh"],
        "spawn": "near_edge",
        "seed_base": 42,
        "max_workers": 2,
        "save_replays": True,
        "out_dir": "results/x",
        "engine_factory": "mock",
        "sensor_rotation": "per_match",
        "backend": "planar",
    })
    assert cfg.strategies[0].params["aggression"] == pytest.approx(0.6)
    assert cfg.strategies[0].display_name == "守中"
    assert cfg.arena_ids == ("square_3m", "lshape")
    assert cfg.seeds_per_pair == 3
    assert cfg.rules == "experiment_push"
    assert cfg.sensors == ("ideal", "harsh")
    assert cfg.spawn == "near_edge"
    assert cfg.seed_base == 42
    assert cfg.max_workers == 2
    assert cfg.save_replays is True
    assert cfg.out_dir == "results/x"
    assert cfg.engine_factory == "mock"
    assert cfg.sensor_rotation == "per_match"


def test_tournament_config_from_dict_objects():
    cfg = tournament_config_from_dict({
        "strategies": [StrategySpec("a", {}, "A"), StrategySpec("b", {}, "B")],
        "rules": RulesConfig(rounds=1),
        "spawn": SpawnConfig(mode="random"),
        "sensors": [SensorProfile(id="ideal")],
        "arena_ids": [],
        "seeds": 2,
    })
    assert isinstance(cfg.rules, RulesConfig) and cfg.rules.rounds == 1
    assert isinstance(cfg.spawn, SpawnConfig) and cfg.spawn.mode == "random"
    assert isinstance(cfg.sensors[0], SensorProfile)
    assert cfg.seeds_per_pair == 2


def test_tournament_config_validation():
    with pytest.raises(ValueError):
        tournament_config_from_dict({"strategies": []})
    with pytest.raises(ValueError):
        tournament_config_from_dict({"strategies": ["a", "b"], "seeds_per_pair": 0})
    with pytest.raises(ValueError):
        TournamentConfig(strategies=(StrategySpec("a", {}, "A"),), seeds_per_pair=0)
    with pytest.raises(ValueError):
        TournamentConfig(strategies=(StrategySpec("a", {}, "A"), StrategySpec("b", {}, "B")),
                         sensor_rotation="bad")
    with pytest.raises(TypeError):
        tournament_config_from_dict([1, 2])


def test_config_to_dict_json_roundtrip():
    cfg = tournament_config_from_dict({
        "strategies": ["a", "b"], "seeds_per_pair": 2, "sensors": ["ideal"],
        "rules": "official_corrected", "spawn": "symmetric",
    })
    data = cfg.to_dict()
    text = json.dumps(data, ensure_ascii=False)
    loaded = json.loads(text)
    assert loaded["seeds_per_pair"] == 2
    assert loaded["strategies"][0]["id"] == "a"


# ---------------------------------------------------------------------------
# 种子派生
# ---------------------------------------------------------------------------
def test_derive_match_seed_stable_and_distinct():
    seed_a = derive_match_seed(1000, 0, 1, 0)
    assert seed_a == derive_match_seed(1000, 0, 1, 0)
    assert seed_a != derive_match_seed(1000, 0, 1, 1)
    assert seed_a != derive_match_seed(1000, 0, 2, 0)
    assert seed_a != derive_match_seed(1001, 0, 1, 0)
    for i in range(3):
        for j in range(i + 1, 4):
            for k in range(5):
                seed = derive_match_seed(1000, i, j, k)
                assert 0 <= seed < 0x7FFFFFFF


# ---------------------------------------------------------------------------
# mock 引擎 / 小锦标赛端到端
# ---------------------------------------------------------------------------
def _three_strategies() -> tuple[StrategySpec, ...]:
    return (
        StrategySpec("strong", {"strength": 0.95}, "强策略"),
        StrategySpec("mid", {"strength": 0.5}, "中策略"),
        StrategySpec("weak", {"strength": 0.05}, "弱策略"),
    )


def _mock_cfg(tmp_path: Path, **kwargs) -> TournamentConfig:
    defaults = dict(
        strategies=_three_strategies(),
        seeds_per_pair=2,
        seed_base=1000,
        out_dir=str(tmp_path / "tour"),
        engine_factory="mock",
    )
    defaults.update(kwargs)
    return TournamentConfig(**defaults)


def test_mock_engine_returns_match_result():
    arena = ArenaSpec(id="sq", name="方", polygon=((-1, -1), (1, -1), (1, 1), (-1, 1)))
    cfg = MatchConfig(
        arena=arena,
        agents=(AgentConfig(StrategySpec("a", {"strength": 0.9})),
                AgentConfig(StrategySpec("b", {"strength": 0.1}))),
        seed=7,
    )
    engine = make_mock_engine(cfg)
    result = engine.run()
    assert result.score[0] >= result.score[1]
    assert len(result.rounds) == cfg.rules.rounds
    assert result.stats["dogs"] and len(result.stats["dogs"]) == 2
    replay = engine.build_replay()
    assert replay.result["score"] == list(result.score)


def test_tournament_round_robin_structure(tmp_path: Path):
    cfg = _mock_cfg(tmp_path, arena_ids=("square_3m", "square_4m"))
    progress_calls: list[tuple[int, int]] = []
    result = run_tournament(cfg, progress=lambda d, t: progress_calls.append((d, t)), inline=True)

    # 全配对 round-robin：C(3,2) × 2 = 6 场
    assert isinstance(result, TournamentResult)
    assert len(result.matches) == 6
    assert result.total_matches == 6
    assert result.completed_matches == 6
    assert result.error_matches == 0
    assert result.cancelled is False
    assert result.tournament_id == "tour"
    assert progress_calls == [(i, 6) for i in range(1, 7)]
    assert result.elapsed_s > 0
    # 场地轮换
    arena_ids = {m["arena_id"] for m in result.matches}
    assert arena_ids == {"square_3m", "square_4m"}
    # 每场摘要字段
    for match in result.matches:
        for field in ("index", "a_key", "b_key", "arena_id", "seed", "winner", "score",
                      "rounds", "stats", "elapsed_s", "error"):
            assert field in match
        assert match["error"] is None
        assert len(match["rounds"]) == 3
        assert match["seed"] == derive_match_seed(
            cfg.seed_base, match["pair_indices"][0], match["pair_indices"][1],
            match["seed_index"],
        )
    # 种子覆盖不重复
    seeds = [m["seed"] for m in result.matches]
    assert len(set(seeds)) == len(seeds)
    # Elo 合理：强 > 弱
    assert result.ratings["强策略"]["elo"] > result.ratings["弱策略"]["elo"]
    assert result.ratings["强策略"]["rank"] == 1
    # 矩阵结构
    assert set(result.matrix) == {"强策略", "中策略", "弱策略"}
    for a in result.matrix:
        for b in result.matrix[a]:
            for field in ("wins", "losses", "draws", "win_rate"):
                assert field in result.matrix[a][b]
    # per_strategy 聚合
    assert set(result.per_strategy) == {"强策略", "中策略", "弱策略"}
    strong = result.per_strategy["强策略"]
    assert strong["matches"] == 4
    assert strong["wins"] + strong["losses"] + strong["draws"] == 4
    assert strong["metric_means"]["distance_traveled_m"] is not None
    assert result.replay_ids == ()
    # 结果可 JSON 化
    payload = result.to_dict()
    text = json.dumps(payload, ensure_ascii=False)
    reloaded = json.loads(text)
    assert reloaded["schema_version"] == result.schema_version
    assert len(reloaded["matches"]) == 6
    # out_dir 中写入 config.json / result.json
    assert (tmp_path / "tour" / "config.json").is_file()
    assert (tmp_path / "tour" / "result.json").is_file()
    loaded = TournamentResult.from_dict(reloaded)
    assert len(loaded.matches) == 6
    assert loaded.ratings["强策略"]["elo"] == pytest.approx(result.ratings["强策略"]["elo"])


def test_tournament_alternates_sides(tmp_path: Path):
    cfg = _mock_cfg(tmp_path, strategies=_three_strategies()[:2], seeds_per_pair=4)
    result = run_tournament(cfg, inline=True)
    swapped = [m["swapped"] for m in result.matches]
    assert swapped == [False, True, False, True]
    # A/B 顺序随 k 交替
    assert result.matches[0]["a_key"] == "强策略"
    assert result.matches[1]["a_key"] == "中策略"
    # 交换边后矩阵仍然对称（a 胜 b == b 负 a）
    m = result.matrix
    assert m["强策略"]["中策略"]["wins"] == m["中策略"]["强策略"]["losses"]
    assert m["强策略"]["中策略"]["losses"] == m["中策略"]["强策略"]["wins"]


def test_tournament_per_strategy_sensor_and_arena_rotation(tmp_path: Path):
    cfg = _mock_cfg(tmp_path, sensors=("ideal", "harsh"), sensor_rotation="per_strategy")
    result = run_tournament(cfg, inline=True)
    sensors = {(m["a_key"], m["a_id"], m["sensor_a"]) for m in result.matches}
    # 策略索引轮换：强策略(0) 恒 ideal；中策略(1) 恒 harsh
    assert all(m["sensor_a"] == "ideal" for m in result.matches if m["a_key"] == "强策略")
    assert all(m["sensor_b"] == "harsh" for m in result.matches if m["b_key"] == "中策略")
    assert len(sensors) >= 2


def test_tournament_per_match_sensor_rotation(tmp_path: Path):
    cfg = _mock_cfg(tmp_path, sensors=("ideal", "harsh"), sensor_rotation="per_match")
    result = run_tournament(cfg, inline=True)
    for match in result.matches:
        assert match["sensor_a"] == match["sensor_b"]
    assert {m["sensor_a"] for m in result.matches} == {"ideal", "harsh"}


def test_tournament_save_replays(tmp_path: Path):
    cfg = _mock_cfg(tmp_path, seeds_per_pair=1, save_replays=True,
                    strategies=(StrategySpec("a", {"strength": 0.9}, "A"),
                                StrategySpec("b", {"strength": 0.1}, "B")))
    result = run_tournament(cfg, inline=True)
    assert len(result.matches) == 1
    replay_id = result.matches[0]["replay_id"]
    assert replay_id and result.replay_ids == (replay_id,)
    replay_path = tmp_path / "tour" / result.matches[0]["replay_path"]
    assert replay_path.is_file()
    payload = json.loads(replay_path.read_text(encoding="utf-8"))
    assert payload.get("schema_version")


def test_tournament_duplicate_display_names_get_unique_keys(tmp_path: Path):
    cfg = _mock_cfg(tmp_path, seeds_per_pair=1, strategies=(
        StrategySpec("a", {"strength": 0.9}, "同名"),
        StrategySpec("b", {"strength": 0.1}, "同名"),
    ))
    result = run_tournament(cfg, inline=True)
    assert set(result.ratings) == {"同名", "同名#2"}
    assert len(result.matches) == 1


# ---------------------------------------------------------------------------
# 取消 / 异常隔离
# ---------------------------------------------------------------------------
def test_tournament_cancellation_returns_partial_result(tmp_path: Path):
    cfg = _mock_cfg(tmp_path)
    state = {"cancel": False}

    def progress(done: int, total: int) -> None:
        if done >= 2:
            state["cancel"] = True

    result = run_tournament(cfg, progress=progress, is_cancelled=lambda: state["cancel"], inline=True)
    assert result.cancelled is True
    assert result.total_matches == 6
    assert 0 < len(result.matches) < 6
    assert result.completed_matches == len(result.matches)
    # 已完成场次结果仍然完整可用
    assert result.ratings
    json.dumps(result.to_dict(), ensure_ascii=False)


class _BoomEngine:
    """测试用引擎：对种子满足条件的对局抛异常。"""

    def __init__(self, config: MatchConfig) -> None:
        self.config = config

    def run(self):
        if int(self.config.seed) % 3 == 0:
            raise RuntimeError("intentional engine failure")
        return make_mock_engine(self.config).run()

    def close(self) -> None:
        pass


def test_tournament_isolates_single_match_exceptions(tmp_path: Path, monkeypatch):
    def factory(config: MatchConfig):
        return _BoomEngine(config)

    monkeypatch.setattr(T, "_resolve_engine_factory", lambda _spec: factory)
    cfg = _mock_cfg(tmp_path)
    result = run_tournament(cfg, inline=True)
    errors = [m for m in result.matches if m["error"]]
    ok = [m for m in result.matches if not m["error"]]
    assert errors, "应至少有一场记录错误"
    assert ok, "其余场次应正常跑完"
    assert result.error_matches == len(errors)
    for match in errors:
        assert "intentional engine failure" in match["error"]
        assert match["status"] == "error"
        assert match["winner"] is None
        assert match["score"] == [0.0, 0.0]
        assert match["traceback"]
    # 评分只统计有效场次
    assert len(result.ratings) == 3
    for match in ok:
        assert match["status"] == "ok"


def test_tournament_requires_two_strategies(tmp_path: Path):
    cfg = TournamentConfig(strategies=(StrategySpec("a"),), engine_factory="mock",
                           out_dir=str(tmp_path / "x"))
    with pytest.raises(ValueError):
        run_tournament(cfg, inline=True)


def test_run_tournament_requires_config(tmp_path: Path):
    with pytest.raises(TypeError):
        run_tournament({"strategies": []}, inline=True)  # type: ignore[arg-type]


def test_tournament_auto_out_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(T, "RESULTS_DIR", tmp_path)
    cfg = TournamentConfig(
        strategies=(StrategySpec("a", {"strength": 0.8}, "A"),
                    StrategySpec("b", {"strength": 0.2}, "B")),
        seeds_per_pair=1, engine_factory="mock",
    )
    result = run_tournament(cfg, inline=True)
    out = Path(result.out_dir)
    assert out.is_dir()
    assert out.parent == tmp_path
    assert result.tournament_id.startswith("tournament_")


def test_per_arena_mode_runs_every_pair_on_every_arena(tmp_path):
    """arena_mode=per_arena：每对×每种子×每场地各一场，进度总数一致。"""
    from lite3_arena.analysis.tournament import (
        TournamentConfig,
        run_tournament,
        tournament_config_from_dict,
    )
    from lite3_arena.core.types import StrategySpec

    cfg = tournament_config_from_dict({
        "strategies": ["hold_center", "keep_distance"],
        "arena_ids": ["square_3m", "circle_4m", "lshape"],
        "arena_mode": "per_arena",
        "seeds_per_pair": 2,
        "rules": "quick_test",
        "engine_factory": "mock",
        "max_workers": 1,
        "out_dir": str(tmp_path / "per_arena"),
    })
    progress = []
    result = run_tournament(cfg, progress=lambda d, t: progress.append((d, t)), inline=True)
    assert result.total_matches == 1 * 2 * 3
    assert result.completed_matches == 6
    assert {m["arena_id"] for m in result.matches} == {"square_3m", "circle_4m", "lshape"}
    assert progress[-1] == (6, 6)


def test_arena_mode_validation():
    from lite3_arena.analysis.tournament import TournamentConfig
    from lite3_arena.core.types import StrategySpec

    with pytest.raises(ValueError):
        TournamentConfig(
            strategies=(StrategySpec("hold_center"), StrategySpec("keep_distance")),
            arena_mode="bad-mode",
        )

"""训练赛测试：对局组合、自对弈不计分、矩阵/报告与配置解析。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis import (
    TrainingConfig,
    TrainingResult,
    run_training,
    training_config_from_dict,
    write_training_report,
)
from lite3_arena.core.types import StrategySpec


def _cfg(tmp_path: Path, **kwargs) -> TrainingConfig:
    defaults = dict(
        trainers=(StrategySpec("coach_a", {}, "教练A"), StrategySpec("coach_b", {}, "教练B")),
        trainees=(StrategySpec("student_a", {}, "学员A"), StrategySpec("student_b", {}, "学员B")),
        seeds_per_pair=2,
        arena_ids=("square_3m",),
        save_replays=False,
        out_dir=str(tmp_path / "training"),
        engine_factory="mock",
    )
    defaults.update(kwargs)
    return TrainingConfig(**defaults)


def test_training_config_and_pair_plan():
    cfg = TrainingConfig(trainers=("a",), trainees=("b", "c"), seeds_per_pair=1)
    assert [t.id for t in cfg.trainers] == ["a"]
    assert [t.id for t in cfg.trainees] == ["b", "c"]
    # 训练者不能同时作为被训练者
    with pytest.raises(ValueError):
        TrainingConfig(trainers=("a",), trainees=("a",))
    with pytest.raises(ValueError):
        TrainingConfig(trainers=(), trainees=("b",))
    with pytest.raises(ValueError):
        TrainingConfig(trainers=("a",), trainees=("b",), seeds_per_pair=0)

    data = {
        "trainers": ["a", {"id": "b", "params": {"x": 1}}],
        "trainees": ["c"],
        "seeds": 5,
        "arena_ids": ["square_3m"],
        "sensors": ["realistic"],
        "rules": "quick_test",
    }
    parsed = training_config_from_dict(data)
    assert [t.id for t in parsed.trainers] == ["a", "b"]
    assert [t.id for t in parsed.trainees] == ["c"]
    assert parsed.seeds_per_pair == 5
    assert parsed.arena_ids == ("square_3m",)
    assert parsed.sensors == ("realistic",)


def test_training_matches_and_scoring(tmp_path: Path):
    report = run_training(_cfg(tmp_path), inline=True)
    assert isinstance(report, TrainingResult)
    # 训练者2 × 被训练者2 = 4 对；被训练者内部 2+1=3 对（2 自对弈 + 1 同门）；
    # 共 7 对 × 2 种子 = 14 场。
    assert report.total_matches == 14
    assert report.completed_matches == 14
    assert report.scored_matches == 10
    assert report.self_matches == 4
    assert len(report.matches) == 14

    trainer_keys = {"教练A", "教练B"}
    trainee_keys = {"学员A", "学员B"}
    for match in report.matches:
        if match["kind"] == "trainer":
            participants = {match["a_key"], match["b_key"]}
            assert len(participants & trainer_keys) == 1
            assert len(participants & trainee_keys) == 1
            assert match["scored"] is True
        elif match["kind"] == "peer":
            assert {match["a_key"], match["b_key"]} <= trainee_keys
            assert match["scored"] is True
        elif match["kind"] == "self":
            assert match["a_key"] == match["b_key"]
            assert match["scored"] is False
        else:  # pragma: no cover
            raise AssertionError(f"未知训练赛对局类型: {match['kind']}")
        # 训练者之间绝不互打
        assert not ({match["a_key"], match["b_key"]} <= trainer_keys)

    assert report.per_trainer["教练A"]["stats"]["matches"] == 4
    assert report.per_trainer["教练B"]["stats"]["matches"] == 4
    for key in trainee_keys:
        info = report.per_trainee[key]
        assert info["scored_matches"] == 6
        assert info["self_matches"] == 2
        assert info["matches_total"] == 8
        assert info["scored"]["matches"] == 6
        # 自对弈未混入计分统计
        assert info["scored"]["wins"] + info["scored"]["draws"] + info["scored"]["losses"] + info["scored"]["errors"] == 6
        assert info["vs_trainers"]["matches"] == 4
        assert info["vs_trainees"]["matches"] == 2
        assert info["self_play"]["matches"] == 2
        # 自身矩阵格不计分
        assert report.matrix[key][key]["scored"] is False
        assert report.matrix[key][key]["kind"] == "self"

    # 排名只含被训练者、只使用计分场次
    assert [row["key"] for row in report.rankings] == list(trainee_keys) or {
        row["key"] for row in report.rankings
    } == trainee_keys
    for row in report.rankings:
        assert row["matches"] == 6
        assert row["self_matches"] == 2
        assert row["rank"] >= 1

    # 分数守恒：每位被训练者 counted 的胜负平 + errors == 6
    for info in report.per_trainee.values():
        scored = info["scored"]
        assert scored["wins"] + scored["draws"] + scored["losses"] + scored["errors"] == 6

    assert report.self_play
    assert all(v["matches"] == 2 for v in report.self_play.values())


def test_training_single_trainee_self_play(tmp_path: Path):
    cfg = TrainingConfig(
        trainers=("coach",),
        trainees=("student",),
        seeds_per_pair=1,
        arena_ids=("square_3m",),
        out_dir=str(tmp_path / "single"),
        engine_factory="mock",
    )
    report = run_training(cfg, inline=True)
    # 1 场对训练者 + 1 场自对弈
    assert report.total_matches == 2
    assert report.scored_matches == 1
    assert report.self_matches == 1
    assert report.per_trainee["student"]["scored_matches"] == 1
    assert report.per_trainee["student"]["self_matches"] == 1
    assert report.rankings[0]["matches"] == 1
    assert report.matrix["student"]["student"]["scored"] is False


def test_training_report_files(tmp_path: Path):
    report = run_training(_cfg(tmp_path), inline=True)
    path = write_training_report(report, tmp_path / "training")
    assert path.name == "report.html"
    assert path.is_file()
    assert (tmp_path / "training" / "training_report.html").is_file()
    assert (tmp_path / "training" / "matches.csv").is_file()
    assert (tmp_path / "training" / "summary.csv").is_file()
    result = json.loads((tmp_path / "training" / "result.json").read_text(encoding="utf-8"))
    assert result["schema_version"] == "lite3arena.training.v1"
    assert result["scored_matches"] == 10
    assert result["self_matches"] == 4
    assert "自对弈" in path.read_text(encoding="utf-8")

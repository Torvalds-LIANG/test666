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


def test_trainer_stats_split_by_trainee(tmp_path: Path):
    report = run_training(_cfg(tmp_path), inline=True)
    for trainer_key in ("教练A", "教练B"):
        entry = report.per_trainer[trainer_key]
        assert set(entry["by_trainee"]) == {"学员A", "学员B"}
        assert sum(sub["stats"]["matches"] for sub in entry["by_trainee"].values()) == entry["stats"]["matches"]
        for sub in entry["by_trainee"].values():
            assert sub["stats"]["matches"] == 2  # 2 seeds
    # 旧字段保留（总表），新字段按被训练者拆分
    assert report.per_trainer["教练A"]["stats"]["matches"] == 4


def test_builtin_training_uses_display_names_and_descriptions(tmp_path: Path):
    cfg = TrainingConfig(
        trainers=(StrategySpec("edge_guard"), StrategySpec("kimi_guard")),
        trainees=(StrategySpec("qoder_patient"),),
        seeds_per_pair=1,
        arena_ids=("square_3m",),
        out_dir=str(tmp_path / "builtin"),
        engine_factory="mock",
    )
    report = run_training(cfg, inline=True)
    trainer = report.config["trainers"][0]
    assert trainer["display_name"] == "陪练2"
    assert trainer["alias"] == "边界安全"
    assert trainer["category"] == "elite"
    assert trainer["tier"] == "B"
    assert trainer["description"].startswith("始终与边界保持安全距离")
    trainee = report.config["trainees"][0]
    assert trainee["display_name"] == "陪练24"
    assert trainee["alias"] == "Qoder·耐心驱赶"
    assert trainee["description"]

    path = write_training_report(report, tmp_path / "builtin")
    html = path.read_text(encoding="utf-8")
    # 名称与选择列表一致（显示名 + 原名称 + id），描述与分级徽章都在
    assert "陪练2" in html and "边界安全" in html and "edge_guard" in html
    assert "陪练24" in html and "Qoder·耐心驱赶" in html
    assert "优秀" in html and "cat-badge" in html
    assert "按被训练者拆分" in html and "trainer-breakdown" in html
    assert "训练者策略清单与描述" in html
    # 宽表都套了滚动容器，避免表格把页面撑歪
    assert html.count('class="table-wrap"') >= 3
    assert (tmp_path / "builtin" / "trainers_by_trainee.csv").is_file()
    rows = (tmp_path / "builtin" / "trainers_by_trainee.csv").read_text(encoding="utf-8-sig")
    assert "trainee_expected" in rows and "陪练24" in rows


def test_training_accepts_custom_rules(tmp_path: Path):
    data = {
        "trainers": ["edge_guard"],
        "trainees": ["qoder_patient"],
        "seeds_per_pair": 1,
        "arena_ids": ["square_3m"],
        "rules": {
            "contact_mode": "fault", "boundary_mode": "body",
            "rounds": 2, "round_seconds": 30, "timeout_outcome": "draw",
            "max_match_seconds": 120,
        },
        "out_dir": str(tmp_path / "rules"),
        "engine_factory": "mock",
    }
    cfg = training_config_from_dict(data)
    assert cfg.rules["rounds"] == 2
    assert cfg.rules["round_seconds"] == 30
    report = run_training(cfg, inline=True)
    assert report.config["rules"]["rounds"] == 2
    assert report.config["rules"]["round_seconds"] == 30
    path = write_training_report(report, tmp_path / "rules")
    html = path.read_text(encoding="utf-8")
    assert "回合数=2" in html
    assert "每回合=30" in html

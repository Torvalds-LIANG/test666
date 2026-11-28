"""跨模式算法同步：锦标赛 / 训练赛 / 缺陷搜索使用同一套策略与显示名。

回归背景：三个"对练"模式各写各的策略元数据，曾出现
- 同一策略在报告里一处显示 id、一处显示「陪练N」；
- 锦标赛选择列表包含 human（真人遥控），训练赛/缺陷搜索却排除；
- CLI/API 只传 id 时报告名称丢失。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis import (
    TournamentConfig,
    run_tournament,
    run_training,
    training_config_from_dict,
)
from lite3_arena.analysis.bugfinder import BugFindConfig, find_bugs
from lite3_arena.core.types import StrategySpec
from lite3_arena.web.tournaments import (
    TaskError,
    _normalize_bugfind_body,
    _normalize_tournament_body,
    _normalize_training_body,
)


def test_tournament_training_bugfind_share_display_metadata(tmp_path: Path):
    # 同一组算法：example_shadow 是插件，edge_guard 是内置；三个模式都应按注册表补全。
    tour = run_tournament(TournamentConfig(
        strategies=(StrategySpec("example_shadow"), StrategySpec("edge_guard")),
        seeds_per_pair=1, arena_ids=("square_3m",), sensors=("ideal",),
        out_dir=str(tmp_path / "tour"), engine_factory="mock",
    ), inline=True)
    train = run_training(training_config_from_dict({
        "trainers": [{"id": "example_shadow"}],
        "trainees": [{"id": "edge_guard"}],
        "seeds_per_pair": 1, "arena_ids": ["square_3m"], "sensors": ["ideal"],
        "out_dir": str(tmp_path / "train"), "engine_factory": "mock",
    }), inline=True)
    bug = find_bugs(BugFindConfig(
        victim="example_shadow", opponents=("edge_guard",), seeds=1,
        arena_ids=("square_3m",), sensors=("ideal",), spawn_modes=("symmetric",),
        rules_variants=("official_corrected",), max_replays=0,
        out_dir=str(tmp_path / "bug"), engine_factory="mock",
    ), inline=True)

    tour_specs = {s["id"]: s for s in tour.config["strategies"]}
    train_specs = {s["id"]: s for s in train.config["trainers"] + train.config["trainees"]}
    assert tour_specs["edge_guard"]["display_name"] == "陪练2"
    assert train_specs["edge_guard"]["display_name"] == "陪练2"
    assert bug.opponents[0]["display_name"] == "陪练2"
    for spec in (tour_specs["edge_guard"], train_specs["edge_guard"], bug.opponents[0]):
        assert spec["alias"] == "边界安全"
        assert spec["category"] == "elite"
        assert spec["description"].startswith("始终与边界保持安全距离")
    # 插件策略在三个模式里也都是显示名，而不是 id
    assert tour_specs["example_shadow"]["display_name"] == "示例·影子跟随"
    assert train_specs["example_shadow"]["display_name"] == "示例·影子跟随"
    assert bug.victim["display_name"] == "示例·影子跟随"
    assert bug.victim["category"] == "example"


def test_all_task_modes_reject_human(tmp_path: Path):
    with pytest.raises(ValueError, match="真人遥控"):
        run_tournament(TournamentConfig(
            strategies=(StrategySpec("human"), StrategySpec("edge_guard")),
            seeds_per_pair=1, arena_ids=("square_3m",),
            out_dir=str(tmp_path / "tour"), engine_factory="mock",
        ), inline=True)
    with pytest.raises(ValueError, match="真人遥控"):
        run_training(training_config_from_dict({
            "trainers": [{"id": "human"}], "trainees": [{"id": "edge_guard"}],
            "seeds_per_pair": 1, "arena_ids": ["square_3m"],
            "out_dir": str(tmp_path / "train"), "engine_factory": "mock",
        }), inline=True)
    with pytest.raises(ValueError, match="真人遥控"):
        find_bugs(BugFindConfig(
            victim="human", opponents=("edge_guard",), seeds=1,
            arena_ids=("square_3m",), sensors=("ideal",), spawn_modes=("symmetric",),
            max_replays=0, out_dir=str(tmp_path / "bug"), engine_factory="mock",
        ), inline=True)


def test_web_normalizers_reject_human_and_enrich_bugfind():
    with pytest.raises(TaskError, match="真人遥控"):
        _normalize_tournament_body({"strategies": ["edge_guard", "human"], "seeds_per_pair": 1})
    with pytest.raises(TaskError, match="真人遥控"):
        _normalize_training_body({
            "trainers": ["human"], "trainees": ["edge_guard"],
            "seeds_per_pair": 1, "arena_ids": ["square_3m"],
        })
    with pytest.raises(TaskError, match="真人遥控"):
        _normalize_bugfind_body({
            "victim": "human", "opponents": ["edge_guard"],
            "seeds": 1, "arena_ids": ["square_3m"],
        })

    body = _normalize_bugfind_body({
        "victim": "kimi_guard", "opponents": ["edge_guard"],
        "seeds": 1, "arena_ids": ["square_3m"],
    })
    assert body["victim"]["display_name"] == "陪练9"
    assert body["victim"]["alias"] == "Kimi·切内守卫"
    assert body["opponents"][0]["display_name"] == "陪练2"
    assert body["opponents"][0]["alias"] == "边界安全"

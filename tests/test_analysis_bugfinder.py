"""缺陷搜索测试：场景扫描、胜负与问题事件统计、最差场景排名、回放上限、取消、输出文件。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis import BugFindConfig, BugReport, find_bugs, write_bug_report
from lite3_arena.core.types import StrategySpec

_ISSUE_KEYS = {"loss", "self_out", "both_out", "collision", "fell",
               "timeout_loss", "timeout_draw", "error"}


def _cfg(tmp_path: Path, **kwargs) -> BugFindConfig:
    defaults = dict(
        victim=StrategySpec("weak", {"strength": 0.05}, "受害策略"),
        opponents=(StrategySpec("strong", {"strength": 0.95}, "强对手"),
                   StrategySpec("mid", {"strength": 0.5}, "中对手")),
        seeds=2,
        arena_ids=("square_3m", "square_4m"),
        sensors=("ideal", "realistic", "harsh"),
        spawn_modes=("symmetric", "near_edge"),
        rules_variants=("official_corrected",),
        seed_base=5000,
        save_replays=True,
        out_dir=str(tmp_path / "bugfind"),
        engine_factory="mock",
    )
    defaults.update(kwargs)
    return BugFindConfig(**defaults)


def test_bugfind_config_defaults_and_validation():
    cfg = BugFindConfig(victim=StrategySpec("hold_center", {}, "守中"),
                        opponents=(StrategySpec("bulldoze", {}, "推土"),))
    assert isinstance(cfg.victim, StrategySpec)
    assert cfg.seeds == 3
    assert cfg.max_workers == 0
    assert cfg.arena_ids == ()
    assert cfg.sensors == ("ideal", "realistic", "harsh")
    assert cfg.spawn_modes == ("symmetric", "near_edge")
    assert cfg.rules_variants == ("official_corrected",)
    assert cfg.save_replays is True
    assert cfg.max_replays == 12
    assert cfg.opponent_limit == 3
    assert cfg.arena_limit == 3
    # 允许字符串 victim / 对手
    cfg2 = BugFindConfig(victim="hold_center", opponents=("bulldoze", "orbit"))
    assert cfg2.victim.id == "hold_center"
    assert [o.id for o in cfg2.opponents] == ["bulldoze", "orbit"]
    with pytest.raises(ValueError):
        BugFindConfig(victim="a", opponents=("b",), seeds=0)
    with pytest.raises(ValueError):
        BugFindConfig(victim="a", opponents=("b",), arena_limit=0)
    data = cfg.to_dict()
    json.dumps(data, ensure_ascii=False)


def test_find_bugs_structure_and_statistics(tmp_path: Path):
    cfg = _cfg(tmp_path)
    progress: list[tuple[int, int]] = []
    report = find_bugs(cfg, progress=lambda d, t: progress.append((d, t)), inline=True)

    # 组合数 = 2 对手 × 1 规则 × 2 场地 × 3 感知 × 2 出生 = 24，每组合 2 种子 = 48 场
    assert isinstance(report, BugReport)
    assert report.total_planned == 48
    assert report.total_matches == 48
    assert progress == [(i, 48) for i in range(1, 49)]
    assert report.cancelled is False
    assert report.victim["id"] == "weak"
    assert len(report.opponents) == 2
    # 胜负三态自洽
    assert report.wins + report.losses + report.draws + report.errors == report.total_matches
    assert report.win_rate == pytest.approx(report.wins / report.total_matches, abs=1e-6)
    assert report.loss_rate == pytest.approx(report.losses / report.total_matches, abs=1e-6)
    assert report.draw_rate == pytest.approx(report.draws / report.total_matches, abs=1e-6)
    assert report.not_won_rate == pytest.approx(
        (report.total_matches - report.wins) / report.total_matches, abs=1e-6
    )
    assert report.not_won_matches == report.total_matches - report.wins
    assert 0.0 <= report.expected_score <= 1.0
    # 兼容字段语义：failed_matches = 未获胜场次，clean_matches = 获胜场次
    assert report.failed_matches == report.not_won_matches
    assert report.clean_matches == report.wins
    assert report.failure_rate == pytest.approx(report.not_won_rate, abs=1e-6)
    # 问题事件自洽
    assert report.issue_matches > 0
    assert report.issue_rate == pytest.approx(report.issue_matches / report.total_matches, abs=1e-6)
    assert set(report.failure_type_counts) <= _ISSUE_KEYS
    assert report.failure_type_counts, "mock 场景下应至少出现一种问题事件"
    for key, count in report.failure_type_counts.items():
        assert 0 < count <= report.total_matches
        # 分母是全部场次（这是"触发率"，不是"输"）
        assert report.failure_type_ratios[key] == pytest.approx(
            count / report.total_matches, abs=1e-6
        )
        assert report.failure_type_ratios_issue[key] == pytest.approx(
            count / report.issue_matches, abs=1e-6
        )
    assert sum(report.failure_type_labels.values()) == sum(report.failure_type_counts.values())
    # 回合结局（victim 视角）
    assert report.round_outcome_counts
    assert set(report.round_outcome_counts) <= set(
        ("self_out", "opp_out", "collision", "both_out", "self_fell", "opp_fell",
         "timeout_self_win", "timeout_opp_win", "timeout_draw", "round_other")
    )
    # 每场记录
    assert len(report.matches) == 48
    for match in report.matches[:5]:
        for field in ("index", "combo_index", "opponent_key", "arena_id", "sensor_id",
                      "spawn_mode", "seed", "score", "winner", "result", "expected_score",
                      "failure_types", "victim_won", "not_won"):
            assert field in match
        assert match["seed"] > 0
        assert match["result"] in ("win", "loss", "draw", "error")
        assert isinstance(match["failure_types"], list)
    # 最差场景排名：期望得分升序（同样差再看输比赛率）
    assert report.worst_scenarios
    assert all(item["rank"] == i + 1 for i, item in enumerate(report.worst_scenarios))
    scores = [item["expected_score"] for item in report.worst_scenarios]
    assert scores == sorted(scores)
    for item in report.worst_scenarios:
        assert "对手=" in item["scene_label"] and "感知=" in item["scene_label"]
        assert item["matches"] >= 1
        for field in ("win_rate", "not_won_rate", "loss_rate", "expected_score",
                      "self_out_rate", "collision_rate", "issue_rate"):
            assert field in item
    # 维度分析
    for dim in ("opponent", "arena", "sensor", "spawn", "rules"):
        assert dim in report.by_dimension
        rows = report.by_dimension[dim]["rows"]
        assert rows
        assert sum(row["matches"] for row in rows) == 48
        for row in rows:
            assert "expected_score" in row and "not_won_rate" in row
    assert {row["value"] for row in report.by_dimension["sensor"]["rows"]} == {
        "ideal", "realistic", "harsh"
    }
    assert {row["value"] for row in report.by_dimension["spawn"]["rows"]} == {
        "symmetric", "near_edge"
    }
    # 回放：只保存最差 max_replays 场（回放数量有硬上限）
    assert report.replays_saved == len(report.replay_ids)
    assert report.replays_saved > 0
    assert report.replays_saved <= cfg.max_replays
    assert report.replay_recheck_mismatches == 0
    replay_dir = tmp_path / "bugfind" / "replays"
    assert replay_dir.is_dir()
    assert len(list(replay_dir.glob("*.json"))) == report.replays_saved
    # 中文摘要
    summary = report.summary()
    assert "缺陷搜索报告" in summary
    assert "受害策略" in summary
    assert "未获胜率" in summary
    assert "期望得分" in summary
    # JSON 化
    payload = report.to_dict()
    json.dumps(payload, ensure_ascii=False)
    assert payload["schema_version"] == report.schema_version


def test_find_bugs_replay_cap(tmp_path: Path):
    cfg = _cfg(tmp_path, max_replays=3)
    report = find_bugs(cfg, inline=True)
    assert report.replays_saved <= 3
    replay_dir = tmp_path / "bugfind" / "replays"
    assert len(list(replay_dir.glob("*.json"))) == report.replays_saved
    # 每个最差场景/最差场次引用的回放都存在
    for item in report.worst_matches:
        if item.get("replay_path"):
            assert (tmp_path / "bugfind" / item["replay_path"]).is_file()
    # 关闭回放：不产生 replays 文件
    cfg_off = _cfg(tmp_path, save_replays=False, max_replays=0,
                   out_dir=str(tmp_path / "bugfind_off"))
    report_off = find_bugs(cfg_off, inline=True)
    assert report_off.replays_saved == 0
    assert report_off.replay_ids == ()
    assert not (tmp_path / "bugfind_off" / "replays").exists()


def test_find_bugs_writes_outputs(tmp_path: Path):
    report = find_bugs(_cfg(tmp_path), inline=True)
    out = tmp_path / "bugfind"
    assert (out / "bug_report.json").is_file()
    assert (out / "bug_report.html").is_file()
    assert (out / "bug_matches.csv").is_file()
    data = json.loads((out / "bug_report.json").read_text(encoding="utf-8"))
    assert data["total_matches"] == report.total_matches
    assert data["failure_type_counts"] == report.failure_type_counts
    assert data["not_won_rate"] == report.not_won_rate
    assert data["expected_score"] == report.expected_score
    html_text = (out / "bug_report.html").read_text(encoding="utf-8")
    for keyword in ("缺陷搜索报告", "问题事件分布", "最差场景排名", "未获胜率",
                    "期望得分", "受害策略", "回放"):
        assert keyword in html_text, keyword
    assert "http://" not in html_text and "https://" not in html_text
    csv_text = (out / "bug_matches.csv").read_text(encoding="utf-8-sig")
    assert len([line for line in csv_text.splitlines() if line.strip()]) == report.total_matches + 1
    # write_bug_report 可重复调用（返回 json 路径）
    json_path = write_bug_report(report, out)
    assert json_path.is_file()


def test_find_bugs_cancellation(tmp_path: Path):
    cfg = _cfg(tmp_path)
    state = {"cancel": False}

    def progress(done: int, total: int) -> None:
        if done >= 5:
            state["cancel"] = True

    report = find_bugs(cfg, progress=progress, is_cancelled=lambda: state["cancel"], inline=True)
    assert report.cancelled is True
    assert report.total_planned == 48
    assert 0 < report.total_matches < 48
    assert report.wins + report.losses + report.draws + report.errors == report.total_matches
    summary = report.summary()
    assert "已取消" in summary


def test_find_bugs_scenario_differences(tmp_path: Path):
    """不同出生模式应有可观测的期望得分差异（mock 引擎注入：near_edge 对 A 方更危险）。"""
    report = find_bugs(_cfg(tmp_path, seeds=4), inline=True)
    spawn_rows = {row["value"]: row for row in report.by_dimension["spawn"]["rows"]}
    assert set(spawn_rows) == {"symmetric", "near_edge"}
    assert spawn_rows["near_edge"]["expected_score"] <= spawn_rows["symmetric"]["expected_score"]
    assert spawn_rows["near_edge"]["self_out_rate"] >= spawn_rows["symmetric"]["self_out_rate"]
    # 每个场景组合都有 4 场
    for item in report.scenario_table:
        assert item["matches"] == 4


def test_find_bugs_inline_required_for_no_pool():
    cfg = BugFindConfig(victim="a", opponents=("b",), engine_factory="mock")
    with pytest.raises(TypeError):
        find_bugs("not-a-config", inline=True)  # type: ignore[arg-type]


def test_bugfind_victim_and_opponent_sensor_can_differ(tmp_path: Path):
    """分侧感知：受害者 ideal、对手 harsh，两面都写进场景/报告。"""
    cfg = _cfg(
        tmp_path,
        seeds=1,
        arena_ids=("square_3m",),
        sensors=("realistic",),
        victim_sensors=("ideal",),
        opponent_sensors=("harsh",),
        spawn_modes=("symmetric",),
        save_replays=False,
        max_replays=0,
        out_dir=str(tmp_path / "bugfind_split_sensor"),
    )
    report = find_bugs(cfg, inline=True)
    # 2 对手 × 1 规则 × 1 场地 × 1 感知组合 × 1 出生 × 1 种子
    assert report.total_planned == 2
    assert report.total_matches == 2
    assert cfg.victim_sensors == ("ideal",)
    assert cfg.opponent_sensors == ("harsh",)
    for match in report.matches:
        assert match["victim_sensor_id"] == "ideal"
        assert match["opponent_sensor_id"] == "harsh"
        assert match["sensor_id"] == "ideal→harsh"
        assert "受害者:ideal/对手:harsh" in match["scene_label"]
    assert report.config["victim_sensors"] == ["ideal"]
    assert report.config["opponent_sensors"] == ["harsh"]
    assert report.config["sensors"] == ["ideal→harsh"]
    assert {row["value"] for row in report.by_dimension["victim_sensor"]["rows"]} == {"ideal"}
    assert {row["value"] for row in report.by_dimension["opponent_sensor"]["rows"]} == {"harsh"}
    # 每方单独列出，且场次守恒
    for dim in ("sensor", "victim_sensor", "opponent_sensor"):
        assert sum(row["matches"] for row in report.by_dimension[dim]["rows"]) == 2
    # CSV 中也带分侧字段
    csv_text = (tmp_path / "bugfind_split_sensor" / "bug_matches.csv").read_text(encoding="utf-8-sig")
    assert "victim_sensor_id" in csv_text
    assert "opponent_sensor_id" in csv_text


def test_bugfind_legacy_same_sensor_dimension_still_works(tmp_path: Path):
    cfg = _cfg(tmp_path, seeds=1, arena_ids=("square_3m",), spawn_modes=("symmetric",),
               save_replays=False, max_replays=0,
               out_dir=str(tmp_path / "bugfind_legacy_sensor"))
    report = find_bugs(cfg, inline=True)
    for match in report.matches:
        assert match["victim_sensor_id"] == match["opponent_sensor_id"] == match["sensor_id"]
    assert {row["value"] for row in report.by_dimension["sensor"]["rows"]} == {
        "ideal", "realistic", "harsh"
    }


def test_bugfind_config_coerces_single_sensor_values():
    cfg = BugFindConfig(
        victim="hold_center", opponents=("bulldoze",),
        victim_sensors="ideal", opponent_sensors="harsh",
    )
    assert cfg.victim_sensors == ("ideal",)
    assert cfg.opponent_sensors == ("harsh",)


def test_build_tasks_applies_separate_sensors_to_agents():
    """引擎任务里两个 AgentConfig 必须拿到不同 SensorProfile，而不是只改报告字段。"""
    from lite3_arena.analysis.bugfinder import _build_tasks, _scenarios, _strategy_keys

    cfg = BugFindConfig(
        victim=StrategySpec("a", {}, "A"),
        opponents=(StrategySpec("b", {}, "B"),),
        seeds=1,
        arena_ids=("square_3m",),
        sensors=("realistic",),
        victim_sensors=("ideal",),
        opponent_sensors=("harsh",),
        spawn_modes=("symmetric",),
        rules_variants=("quick_test",),
        save_replays=False,
        engine_factory="mock",
    )
    combos = _scenarios(cfg)
    all_keys, names = _strategy_keys((cfg.victim, *[c.opponent for c in combos]))
    tasks, metas = _build_tasks(
        cfg, combos, bugfind_id="probe", victim_key=all_keys[0], names=names,
        opponent_key_fn=lambda _o: all_keys[1],
    )
    assert len(tasks) == 1
    agents = tasks[0]["match_config"]["agents"]
    assert agents[0]["sensor"]["id"] == "ideal"
    assert agents[1]["sensor"]["id"] == "harsh"
    assert metas[0]["victim_sensor_id"] == "ideal"
    assert metas[0]["opponent_sensor_id"] == "harsh"

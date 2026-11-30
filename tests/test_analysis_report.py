"""报告生成测试：自包含中文 HTML、JSON/CSV 导出、回放链接、load_tournament_result。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from lite3_arena.analysis import TournamentConfig, run_tournament
from lite3_arena.analysis.report import load_tournament_result, report_html, write_report
from lite3_arena.core.types import StrategySpec


def _make_result(tmp_path: Path, *, save_replays: bool = True):
    cfg = TournamentConfig(
        strategies=(
            StrategySpec("strong", {"strength": 0.9}, "强策略"),
            StrategySpec("mid", {"strength": 0.5}, "中策略"),
            StrategySpec("weak", {"strength": 0.1}, "弱策略"),
        ),
        seeds_per_pair=2,
        arena_ids=("square_3m", "square_4m"),
        sensors=("ideal", "harsh"),
        seed_base=11,
        save_replays=save_replays,
        out_dir=str(tmp_path / "tour"),
        engine_factory="mock",
    )
    return run_tournament(cfg, inline=True)


def test_write_report_generates_all_files(tmp_path: Path):
    result = _make_result(tmp_path)
    report_path = write_report(result, tmp_path / "report_dir")
    assert report_path == tmp_path / "report_dir" / "report.html"
    assert report_path.is_file() and report_path.stat().st_size > 20_000
    for name in ("result.json", "config.json", "matches.csv", "summary.csv"):
        file_path = tmp_path / "report_dir" / name
        assert file_path.is_file(), name
        assert file_path.stat().st_size > 0
    # result.json 可被 load_tournament_result 还原；result_summary.json 是 Web 用的轻量副本
    loaded = load_tournament_result(tmp_path / "report_dir" / "result.json")
    assert len(loaded.matches) == len(result.matches)
    assert set(loaded.ratings) == set(result.ratings)
    loaded_from_dir = load_tournament_result(tmp_path / "report_dir")
    assert len(loaded_from_dir.matches) == len(result.matches)
    summary = json.loads((tmp_path / "report_dir" / "result_summary.json").read_text(encoding="utf-8"))
    assert "matches" not in summary
    assert summary["matches_count"] == len(result.matches)
    assert summary["matches_truncated"] is True
    assert len(summary["ratings"]) == len(result.ratings)


def test_report_html_is_self_contained_chinese(tmp_path: Path):
    result = _make_result(tmp_path)
    html_text = report_html(result, tmp_path / "report_dir")
    assert isinstance(html_text, str) and len(html_text) > 20_000
    report_path = write_report(result, tmp_path / "report_dir")
    written = report_path.read_text(encoding="utf-8")
    assert written.startswith("<!DOCTYPE html>")
    # 关键中文段落
    for keyword in ("Lite3", "Elo 排行", "胜率矩阵", "结局分布", "关键指标", "每对详细表",
                    "示例回放", "生成时间", "实验配置", "对局明细",
                    "平均得分 =（胜 + 0.5×平）/ 场次", "Elo 95% CI"):
        assert keyword in written, keyword
    # 图表 base64 内嵌
    assert "data:image/png;base64," in written
    assert written.count('class="chart"') >= 4
    # 无外部网络请求
    assert "http://" not in written
    assert "https://" not in written
    assert "<script" not in written.lower()
    # UTF-8 meta
    assert '<meta charset="utf-8">' in written
    # 顶部标题与锦标赛 id
    assert result.tournament_id in written
    assert "强策略" in written


def test_report_has_replay_links_when_saved(tmp_path: Path):
    result = _make_result(tmp_path, save_replays=True)
    assert result.replay_ids
    report_path = write_report(result, tmp_path / "tour")
    html_text = report_path.read_text(encoding="utf-8")
    assert "replays/" in html_text
    assert ".json" in html_text
    # 报告中引用的回放文件真实存在
    replay_dir = tmp_path / "tour" / "replays"
    assert replay_dir.is_dir()
    assert len(list(replay_dir.glob("*.json"))) == len(result.replay_ids)


def test_report_without_replays_shows_hint(tmp_path: Path):
    result = _make_result(tmp_path / "no_replay", save_replays=False)
    report_path = write_report(result, tmp_path / "no_replay")
    html_text = report_path.read_text(encoding="utf-8")
    assert "未保存回放" in html_text


def test_matches_and_summary_csv(tmp_path: Path):
    result = _make_result(tmp_path)
    out = tmp_path / "csv"
    write_report(result, out)
    matches_text = (out / "matches.csv").read_text(encoding="utf-8-sig")
    lines = [line for line in matches_text.splitlines() if line.strip()]
    assert len(lines) == len(result.matches) + 1  # 表头 + 每场一行
    header = lines[0].split(",")
    for column in ("index", "a_key", "b_key", "arena_id", "seed", "winner", "score_a",
                   "score_b", "error", "a_distance_traveled_m"):
        assert column in header, column
    summary_text = (out / "summary.csv").read_text(encoding="utf-8-sig")
    summary_lines = [line for line in summary_text.splitlines() if line.strip()]
    assert len(summary_lines) == len(result.per_strategy) + 1
    summary_header = summary_lines[0].split(",")
    for column in ("key", "display_name", "rank", "elo", "matches", "wins", "win_rate"):
        assert column in summary_header, column


def test_write_report_input_validation(tmp_path: Path):
    with pytest.raises(TypeError):
        write_report({"matches": []}, tmp_path)  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        load_tournament_result(tmp_path / "not_there.json")
    with pytest.raises(FileNotFoundError):
        load_tournament_result(tmp_path)  # 空目录没有 result.json


def test_report_is_idempotent(tmp_path: Path):
    result = _make_result(tmp_path)
    first = write_report(result, tmp_path / "tour")
    size_first = first.stat().st_size
    second = write_report(result, tmp_path / "tour")
    assert second == first
    # 内容一致（不含随机量；时间戳在分钟级内可能相同，故只比较结构大小上限）
    assert second.stat().st_size == size_first


def test_report_result_json_roundtrip_equals(tmp_path: Path):
    result = _make_result(tmp_path)
    out = tmp_path / "roundtrip"
    write_report(result, out)
    data = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == result.schema_version
    assert data["tournament_id"] == result.tournament_id
    assert len(data["matches"]) == len(result.matches)
    assert set(data["matrix"]) == set(result.matrix)
    # 与内存中的 to_dict 一致（matches 顺序稳定）
    assert data["ratings"]["强策略"]["elo"] == pytest.approx(result.ratings["强策略"]["elo"])

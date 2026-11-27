# -*- coding: utf-8 -*-
"""锦标赛结果/导出报告包含策略描述（用户 2026-11-27 需求）。"""
from __future__ import annotations

import json
from pathlib import Path

from lite3_arena.analysis.report import write_report
from lite3_arena.analysis.tournament import TournamentConfig, run_tournament


def _run_demo(tmp_path: Path):
    cfg = TournamentConfig(
        strategies=("hold_center", "keep_distance"),  # type: ignore[arg-type]
        seeds_per_pair=1,
        arena_ids=("square_3m",),
        rules="quick_test",
        engine_factory="mock",
        max_workers=1,
        out_dir=str(tmp_path / "t"),
    )
    return run_tournament(cfg, inline=True)


def test_ratings_and_config_contain_strategy_description(tmp_path: Path) -> None:
    result = _run_demo(tmp_path)
    ratings = result.to_dict()["ratings"]
    assert ratings
    assert all(entry.get("description") for entry in ratings.values())
    strategies = result.config.get("strategies") or []
    assert strategies and all(item.get("description") for item in strategies)


def test_report_and_csv_contain_strategy_description(tmp_path: Path) -> None:
    result = _run_demo(tmp_path)
    out_dir = tmp_path / "report"
    out_dir.mkdir()
    write_report(result, out_dir)
    html = (out_dir / "report.html").read_text(encoding="utf-8")
    # hold_center 的描述是固定中文，报告/CSV/JSON 都应出现
    description = (result.to_dict()["ratings"][next(iter(result.ratings))]["description"])
    assert description in html
    summary = (out_dir / "summary.csv").read_text(encoding="utf-8-sig")
    assert "description" in summary.splitlines()[0]
    assert description in summary
    saved = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert any(entry.get("description") for entry in saved["ratings"].values())

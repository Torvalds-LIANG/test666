"""策略分级目录（优秀/陪练/淘汰）与 Web 元数据补全测试。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lite3_arena.strategies.base import (
    list_strategies,
    strategy_meta,
    strategy_meta_by_id,
)
from lite3_arena.strategies.catalog import (
    CATEGORY_META,
    STRATEGY_CATALOG,
    catalog_for,
    category_counts,
)
from lite3_arena.web.tournaments import _normalize_strategy_list, _normalize_training_body


def test_catalog_counts_and_ids():
    counts = category_counts()
    assert counts["elite"] == 10
    assert counts["sparring"] == 10
    assert counts["retired"] == 8
    assert counts["tool"] == 1       # human
    assert counts["example"] == 1    # example_shadow
    assert len(STRATEGY_CATALOG) == 30
    assert "qoder_adapt" in STRATEGY_CATALOG
    assert "learned_game2_herd" in STRATEGY_CATALOG
    assert "qoder_adapt_safe" in STRATEGY_CATALOG


def test_every_builtin_strategy_is_catalogued():
    for cls in list_strategies():
        meta = strategy_meta(cls)
        assert meta["category"] in CATEGORY_META, cls.id
        assert meta["category_label"]
        assert meta["alias"], cls.id
        assert meta["note"], cls.id


def test_unknown_strategy_defaults_to_unrated():
    entry = catalog_for("not_a_real_strategy")
    assert entry["category"] == "unrated"
    assert entry["category_label"] == "未评级"
    assert entry["alias"] == ""


def test_meta_by_id_contains_tiers():
    meta = strategy_meta_by_id()
    assert len(meta) >= 29
    assert meta["qoder_adapt"]["category"] == "elite"
    assert meta["qoder_adapt"]["tier"] == "S"
    assert meta["kimi_pincer"]["category"] == "sparring"
    assert meta["qoder_herd2"]["category"] == "retired"
    assert meta["human"]["category"] == "tool"


def test_web_normalize_enriches_names_descriptions_categories():
    specs = _normalize_strategy_list(["edge_guard", {"id": "qoder_patient"}])
    first, second = specs
    assert first["display_name"] == "陪练2"
    assert first["alias"] == "边界安全"
    assert first["category"] == "elite"
    assert first["tier"] == "B"
    assert first["description"].startswith("始终与边界保持安全距离")
    assert second["display_name"] == "陪练24"
    assert second["category"] == "elite"


def test_normalize_training_body_keeps_explicit_display_name():
    body = _normalize_training_body({
        "trainers": [{"id": "edge_guard", "display_name": "我的教练"}],
        "trainees": ["qoder_patient"],
        "seeds_per_pair": 1,
        "arena_ids": ["square_3m"],
    })
    assert body["trainers"][0]["display_name"] == "我的教练"
    assert body["trainers"][0]["category"] == "elite"
    assert body["trainees"][0]["display_name"] == "陪练24"


def test_version_is_1_5():
    import lite3_arena
    assert lite3_arena.__version__ == "1.5.2"


def test_normalize_training_body_keeps_rules():
    rules = {"rounds": 5, "round_seconds": 150, "contact_mode": "fault",
             "boundary_mode": "body", "timeout_outcome": "draw"}
    body = _normalize_training_body({
        "trainers": ["edge_guard"], "trainees": ["qoder_patient"],
        "seeds_per_pair": 1, "arena_ids": ["square_3m"], "rules": rules,
    })
    assert body["rules"]["rounds"] == 5
    assert body["rules"]["round_seconds"] == 150

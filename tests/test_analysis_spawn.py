"""多进程（Windows spawn）与真实引擎端到端测试。

- spawn Pool 路径：mock 引擎小锦标赛 / 单场异常隔离 / 进度回调；
- 真实 CORE 引擎：3 策略 × 2 种子端到端 + 报告 + 回放（CORE 未就绪自动 skip）；
- 确定性：同配置同种子重复运行，摘要一致（耗时字段除外）。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

HAVE_CORE = True
try:  # pragma: no cover - 取决于 CORE 是否落地
    from lite3_arena.core.match import make_engine as _real_make_engine  # noqa: F401
except Exception:  # pragma: no cover
    HAVE_CORE = False

from lite3_arena.analysis import TournamentConfig, run_tournament, write_report
from lite3_arena.analysis.bugfinder import BugFindConfig, find_bugs
from lite3_arena.analysis.report import load_tournament_result
from lite3_arena.core.types import StrategySpec

requires_core = pytest.mark.skipif(not HAVE_CORE, reason="CORE 引擎未就绪（lite3_arena.core.match 不可用）")


# ---------------------------------------------------------------------------
# spawn Pool：mock 引擎
# ---------------------------------------------------------------------------
def test_spawn_pool_runs_mock_tournament(tmp_path: Path):
    cfg = TournamentConfig(
        strategies=(
            StrategySpec("strong", {"strength": 0.9}, "强"),
            StrategySpec("mid", {"strength": 0.5}, "中"),
            StrategySpec("weak", {"strength": 0.1}, "弱"),
        ),
        seeds_per_pair=1,
        out_dir=str(tmp_path / "spawn_mock"),
        engine_factory="mock",
    )
    progress: list[tuple[int, int]] = []
    result = run_tournament(cfg, progress=lambda d, t: progress.append((d, t)))
    assert len(result.matches) == 3
    assert result.error_matches == 0
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert result.ratings["强"]["elo"] > result.ratings["弱"]["elo"]
    assert not result.cancelled


_FAKE_ENGINE_SOURCE = '''
"""测试用引擎：种子偶数时抛异常，否则返回确定性结果（用于异常隔离测试）。"""
from lite3_arena.core.types import MatchResult, RoundResult, SCHEMA_MATCH


class PartialFailEngine:
    def __init__(self, config):
        self.config = config

    def run(self):
        if int(self.config.seed) % 2 == 0:
            raise RuntimeError("intentional failure in child process")
        rounds = (RoundResult(index=0, outcome="timeout_draw", winner=None,
                              points=(0.0, 0.0), duration=1.0, reason="fake"),)
        stats = {
            "dogs": [
                {"distance_traveled_m": 1.0, "avg_speed_mps": 0.5,
                 "min_boundary_clearance_m": 0.5},
                {"distance_traveled_m": 1.0, "avg_speed_mps": 0.5,
                 "min_boundary_clearance_m": 0.5},
            ],
            "closest_approach_m": 0.5,
            "collision_count": 0,
        }
        return MatchResult(schema_version=SCHEMA_MATCH, config=self.config,
                           rounds=rounds, score=(0.0, 0.0), winner=None,
                           stats=stats, elapsed_sim_s=1.0)

    def close(self):
        pass


def make_engine(config):
    return PartialFailEngine(config)
'''


def test_spawn_pool_isolates_worker_exceptions(tmp_path: Path):
    engine_file = tmp_path / "fake_engine.py"
    engine_file.write_text(_FAKE_ENGINE_SOURCE, encoding="utf-8")
    cfg = TournamentConfig(
        strategies=(StrategySpec("a", {}, "A"), StrategySpec("b", {}, "B")),
        seeds_per_pair=3,
        out_dir=str(tmp_path / "spawn_fail"),
        engine_factory=f"{engine_file.as_posix()}:make_engine",
    )
    result = run_tournament(cfg)
    assert len(result.matches) == 3
    errors = [m for m in result.matches if m["error"]]
    ok = [m for m in result.matches if not m["error"]]
    assert errors and ok
    assert all("intentional failure" in m["error"] for m in errors)
    assert result.error_matches == len(errors)
    # 有效场次仍然可以聚合评分
    assert result.ratings
    json.dumps(result.to_dict(), ensure_ascii=False)


def test_spawn_pool_cancellation(tmp_path: Path):
    cfg = TournamentConfig(
        strategies=(StrategySpec("a", {"strength": 0.8}, "A"),
                    StrategySpec("b", {"strength": 0.2}, "B"),
                    StrategySpec("c", {"strength": 0.5}, "C")),
        seeds_per_pair=3,
        out_dir=str(tmp_path / "spawn_cancel"),
        engine_factory="mock",
    )
    state = {"cancel": False}

    def progress(done: int, total: int) -> None:
        if done >= 2:
            state["cancel"] = True

    result = run_tournament(cfg, progress=progress, is_cancelled=lambda: state["cancel"])
    assert result.cancelled is True
    assert result.total_matches == 9
    assert 0 < len(result.matches) < 9


# ---------------------------------------------------------------------------
# 真实 CORE 引擎
# ---------------------------------------------------------------------------
def _real_engine_available_strategies(n: int = 3) -> list[str]:
    """取几个已注册内置策略 id（不足返回空列表）。"""
    if not HAVE_CORE:
        return []
    try:
        from lite3_arena.strategies import list_strategies

        ids = [cls.id for cls in list_strategies() if cls.id != "human"]
    except Exception:  # pragma: no cover
        return []
    preferred = ["hold_center", "bulldoze", "keep_distance", "orbit", "pid_chaser",
                 "random_walk", "mirror", "tail_chase"]
    picked = [sid for sid in preferred if sid in ids]
    for sid in ids:
        if sid not in picked:
            picked.append(sid)
    return picked[:n]


@requires_core
def test_real_engine_tournament_end_to_end(tmp_path: Path):
    ids = _real_engine_available_strategies(3)
    if len(ids) < 3:
        pytest.skip("内置策略不足 3 个")
    out = tmp_path / "real_tour"
    cfg = TournamentConfig(
        strategies=tuple(StrategySpec(sid, {}, sid) for sid in ids),
        seeds_per_pair=2,
        seed_base=1000,
        arena_ids=("square_3m", "square_4m"),
        out_dir=str(out),
        save_replays=True,
    )
    t0 = time.perf_counter()
    result = run_tournament(cfg)
    wall = time.perf_counter() - t0
    assert len(result.matches) == 6
    assert result.error_matches == 0
    assert all(m["error"] is None for m in result.matches)
    # 真实引擎应产生真实回合与 stats
    for match in result.matches:
        assert match["rounds"]
        assert match["stats"]
        assert match["metrics"]["a"]
        assert match["metrics"]["b"]
        assert match["elapsed_s"] >= 0
    # 回放
    assert len(result.replay_ids) == 6
    assert all((out / m["replay_path"]).is_file() for m in result.matches)
    # 报告
    report_path = write_report(result, out)
    assert report_path.is_file() and report_path.stat().st_size > 20_000
    html_text = report_path.read_text(encoding="utf-8")
    for keyword in ("Elo 排行", "胜率矩阵", "结局分布", "关键指标", "data:image/png;base64"):
        assert keyword in html_text
    loaded = load_tournament_result(out / "result.json")
    assert len(loaded.matches) == 6
    # 验收目标：3 策略 × 2 种子在 CPU 上 < 60s（含报告生成）
    assert wall < 60.0, f"锦标赛耗时过长: {wall:.1f}s"


@requires_core
def test_real_engine_tournament_deterministic(tmp_path: Path):
    ids = _real_engine_available_strategies(2)
    if len(ids) < 2:
        pytest.skip("内置策略不足 2 个")
    base = dict(
        strategies=tuple(StrategySpec(sid, {}, sid) for sid in ids),
        seeds_per_pair=1,
        seed_base=1234,
        arena_ids=("square_3m",),
        engine_factory="",
    )
    cfg_a = TournamentConfig(out_dir=str(tmp_path / "det_a"), **base)
    cfg_b = TournamentConfig(out_dir=str(tmp_path / "det_b"), **base)
    result_a = run_tournament(cfg_a, inline=True)
    result_b = run_tournament(cfg_b, inline=True)

    def _normalize(matches):
        out = []
        for match in matches:
            item = dict(match)
            for key in ("elapsed_s", "replay_id", "replay_path", "traceback"):
                item.pop(key, None)
            out.append(item)
        return out

    assert _normalize(result_a.matches) == _normalize(result_b.matches)
    assert {k: v["elo"] for k, v in result_a.ratings.items()} == {
        k: v["elo"] for k, v in result_b.ratings.items()
    }


@requires_core
def test_real_engine_bugfind_smoke(tmp_path: Path):
    ids = _real_engine_available_strategies(2)
    if len(ids) < 2:
        pytest.skip("内置策略不足 2 个")
    victim, opponent = ids[0], ids[1]
    cfg = BugFindConfig(
        victim=StrategySpec(victim, {}, victim),
        opponents=(StrategySpec(opponent, {}, opponent),),
        seeds=1,
        arena_ids=("square_3m",),
        sensors=("realistic",),
        spawn_modes=("symmetric", "near_edge"),
        rules_variants=("quick_test",),
        save_replays=True,
        out_dir=str(tmp_path / "real_bugfind"),
    )
    report = find_bugs(cfg, inline=True)
    assert report.total_planned == 2
    assert report.total_matches == 2
    assert report.failed_matches + report.clean_matches == 2
    assert report.by_dimension["spawn"]["rows"]
    assert (tmp_path / "real_bugfind" / "bug_report.json").is_file()
    assert report.summary()

# -*- coding: utf-8 -*-
"""原厂步态档案 / 默认机器人 / 锦标赛 robot 字段的回归测试（v1.2）。"""
from __future__ import annotations

import pytest

from lite3_arena import cli
from lite3_arena.core import profiles
from lite3_arena.core.types import RobotProfile
from lite3_arena.analysis.tournament import (
    TournamentConfig,
    resolve_robot_profile,
    tournament_config_from_dict,
)


def test_factory_profile_exists_and_is_default() -> None:
    assert "lite3_factory" in profiles.ROBOT_PRESETS
    assert profiles.DEFAULT_ROBOT == "lite3_factory"
    assert profiles.ROBOT_ORDER[0] == "lite3_factory"
    meta = profiles.presets_meta()
    assert meta["robots"][0]["id"] == "lite3_factory"


def test_factory_profile_matches_sdk_velocity_limits() -> None:
    r = profiles.get_robot("lite3_factory")
    assert r.vx_max == pytest.approx(1.0)
    assert r.vx_min == pytest.approx(-1.0)
    assert r.vy_max == pytest.approx(0.5)
    assert r.wz_max == pytest.approx(1.5)
    # 保守响应：不高于 lite3_pro 的加速度
    assert r.a_forward_max <= 3.5
    assert r.actuation_latency_s >= 0.05


def test_factory_profile_returns_deep_copy() -> None:
    a = profiles.get_robot("lite3_factory")
    a.vx_max = 99.0
    assert profiles.get_robot("lite3_factory").vx_max == pytest.approx(1.0)


def test_tournament_default_robot_is_factory() -> None:
    cfg = tournament_config_from_dict({
        "strategies": [{"id": "hold_center"}, {"id": "keep_distance"}],
    })
    assert cfg.robot == "lite3_factory"
    resolved = resolve_robot_profile(cfg.robot)
    assert isinstance(resolved, RobotProfile)
    assert resolved.id == "lite3_factory"


def test_tournament_robot_override() -> None:
    cfg = tournament_config_from_dict({
        "strategies": [{"id": "hold_center"}, {"id": "keep_distance"}],
        "robot": "lite3_sdk",
    })
    assert cfg.robot == "lite3_sdk"
    assert resolve_robot_profile(cfg.robot).id == "lite3_sdk"
    # 未知档案：CORE 的 get_robot 会抛 KeyError（父进程校验阶段）
    with pytest.raises(KeyError):
        resolve_robot_profile("no_such_robot")


def test_cli_default_robot_is_factory() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["match", "--a", "hold_center", "--b", "keep_distance"])
    assert args.robot == "lite3_factory"


def test_tournament_config_keeps_robot_in_payload_fields() -> None:
    cfg = TournamentConfig(strategies=(),
                           robot="lite3_factory")
    assert cfg.robot == "lite3_factory"
    assert "robot" in cfg.__dataclass_fields__


def test_tournament_accepts_plugin_strategy_by_default() -> None:
    """Web/CLI 能选到的插件策略（example_shadow）必须能通过锦标赛父进程校验。

    回归 bug：`_validate_strategy_ids` 之前只在 cfg.plugin_dir 非空时加载插件，
    导致 Web 锦标赛选择 example_shadow 时子进程报“未知策略 id”。
    """
    from lite3_arena import PROJECT_ROOT
    from lite3_arena.analysis.tournament import _validate_strategy_ids
    from lite3_arena.core.types import StrategySpec

    plugin = PROJECT_ROOT / "plugins" / "strategies" / "example_strategy.py"
    if not plugin.is_file():
        pytest.skip("示例插件不存在")
    cfg = TournamentConfig(
        strategies=(StrategySpec("example_shadow"), StrategySpec("hold_center")),
    )
    _validate_strategy_ids(cfg)  # 不应抛异常
    from lite3_arena.strategies.base import create_strategy
    assert create_strategy(StrategySpec("example_shadow")).id == "example_shadow"


def test_cli_match_supports_plugin_strategy(tmp_path) -> None:
    """CLI match 必须与 Web 一样能加载默认插件策略（回归 2026-11-22）。"""
    import subprocess
    import sys

    from lite3_arena import PROJECT_ROOT

    plugin = PROJECT_ROOT / "plugins" / "strategies" / "example_strategy.py"
    if not plugin.is_file():
        pytest.skip("示例插件不存在")
    out = tmp_path / "plugin_match"
    proc = subprocess.run(
        [sys.executable, "-m", "lite3_arena", "match",
         "--a", "example_shadow", "--b", "hold_center",
         "--arena", "square_3m", "--seed", "1", "--rules", "quick_test",
         "--no-record", "--out", str(out)],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=180,
        encoding="utf-8", errors="replace",
    )
    assert proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
    assert (out / "match_result.json").is_file()


def test_cli_match_round_seconds_override() -> None:
    """CLI `match --round-seconds` 应覆盖规则预设的单回合时长（超时时间）。"""
    args = cli.build_parser().parse_args([
        "match", "--a", "hold_center", "--b", "keep_distance",
        "--rounds", "2", "--round-seconds", "7",
    ])
    cfg = cli.build_match_config(args)
    assert cfg.rules.rounds == 2
    assert cfg.rules.round_seconds == pytest.approx(7.0)
    assert cfg.rules.max_match_seconds >= 2 * 7.0


def test_cli_long_rounds_expand_engine_sim_limit() -> None:
    """5 回合 × 150 s = 750 s，必须同步放大 max_sim_seconds，不能卡在默认 300 s。"""
    args = cli.build_parser().parse_args([
        "match", "--a", "hold_center", "--b", "keep_distance",
        "--rounds", "5", "--round-seconds", "150",
    ])
    cfg = cli.build_match_config(args)
    assert cfg.rules.rounds == 5
    assert cfg.rules.round_seconds == pytest.approx(150.0)
    assert cfg.rules.max_match_seconds >= 750.0
    assert cfg.max_sim_seconds >= 750.0

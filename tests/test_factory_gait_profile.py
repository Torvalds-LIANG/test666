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

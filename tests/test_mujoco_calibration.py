"""标定输出与基准测试（P1）。"""

from __future__ import annotations

import json
import math

import pytest

mujoco = pytest.importorskip("mujoco")

from lite3_arena.mujoco.calibrate import (
    CALIBRATION_PATH,
    SCHEMA_VERSION,
    run_bench,
    run_calibration,
)


@pytest.fixture(scope="module")
def quick_calibration(tmp_path_factory):
    out = tmp_path_factory.mktemp("calib") / "mujoco_calibration.json"
    result = run_calibration(out_path=out, quick=True, verbose=False)
    return result, out


def test_calibration_json_structure(quick_calibration):
    result, path = quick_calibration
    assert path.exists()
    with open(path, encoding="utf-8") as fh:
        loaded = json.load(fh)  # 必须能正常解析（无 NaN）
    assert loaded["schema_version"] == SCHEMA_VERSION
    assert loaded["engine"] == "mujoco"
    assert loaded["quick"] is True
    assert loaded["mujoco_version"]
    assert loaded["model"]["nq"] == 38 and loaded["model"]["nu"] == 24
    assert loaded["model"]["mass_kg"] == pytest.approx(23.875, abs=0.01)
    assert loaded["controller"]["type"] == "ik_trot"
    assert len(loaded["controller"]["pd"]["kp"]) == 12
    assert len(loaded["controller"]["pd"]["tau_peak"]) == 12
    meas = loaded["measurements"]
    for key in ("stand", "accel_brake", "speed_tracking", "yaw", "lateral"):
        assert key in meas, f"缺少测量项 {key}"
    # 站立稳定、有实测加速度/急停数据
    assert meas["stand"]["mobility_ok"] is True
    assert meas["stand"]["mean_base_height_m"] > 0.2
    assert meas["accel_brake"]["accel"]["max_accel_mps2"] > 0.0
    assert meas["accel_brake"]["brake"]["stop_distance_m"] >= 0.0
    assert len(meas["speed_tracking"]["forward"]) == 5
    assert len(meas["yaw"]["turns"]) == 4
    assert len(meas["lateral"]["laterals"]) == 3
    assert loaded["elapsed_s"] > 0
    assert isinstance(loaded["notes"], list) and loaded["notes"]


def test_suggested_robot_profile_valid(quick_calibration):
    result, _ = quick_calibration
    sug = result["suggested_robot_profile"]
    # 必须能直接构造 RobotProfile（字段完整/类型正确/不越界）
    from lite3_arena.core.types import RobotProfile

    profile = RobotProfile(**sug)
    assert profile.vx_max > 0
    assert profile.vx_min < 0
    assert profile.vy_max > 0 and profile.wz_max > 0
    assert profile.a_forward_max > 0 and profile.brake_decel > 0
    assert profile.mass_kg == pytest.approx(11.938, abs=0.01), "应为单狗质量"
    for key, value in sug.items():
        if isinstance(value, float):
            assert math.isfinite(value), f"{key} 必须有限"
    assert profile.vx_max <= 1.2 and profile.wz_max <= 2.6


def test_calibration_writes_default_path():
    """默认路径应指向项目 data/mujoco_calibration.json（不实际重跑，只检查路径）。"""
    assert CALIBRATION_PATH.name == "mujoco_calibration.json"
    assert CALIBRATION_PATH.parent.name == "data"
    assert CALIBRATION_PATH.exists(), "标定文件应已生成（M6 交付物）"
    with open(CALIBRATION_PATH, encoding="utf-8") as fh:
        data = json.load(fh)
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["quick"] is False


def test_run_bench_smoke():
    bench = run_bench(1.0, verbose=False)
    assert bench["engine_steps"] > 0
    assert bench["realtime_factor"] > 0.5, f"MuJoCo 后端过慢: {bench['realtime_factor']}x"
    assert bench["model"]["nq"] == 38
    assert bench["model"]["nu"] == 24

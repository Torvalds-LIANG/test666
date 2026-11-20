"""IK-trot 步态控制器测试（P0）。"""

from __future__ import annotations

import math
import random

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from lite3_arena.core.types import Action, AgentConfig, ArenaSpec, MatchConfig, StrategySpec
from lite3_arena.mujoco.backend import MuJoCoDynamics
from lite3_arena.mujoco.controller import (
    HIP_LATERAL_OFFSET,
    JOINT_HI,
    JOINT_KD,
    JOINT_KP,
    JOINT_LO,
    LEG_SIDES,
    NOMINAL_BASE_HEIGHT,
    NOMINAL_FOOT_DROP,
    Q_NOMINAL_12,
    TAU_PEAK,
    BaseState,
    GaitParams,
    TrotGaitController,
    leg_forward_kinematics,
    leg_inverse_kinematics,
    pd_torque,
    quat_to_roll_pitch,
    quat_to_yaw,
)

ARENA = ArenaSpec(id="test_square_4m", name="测试 4m",
                  polygon=((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)))


def _make_backend() -> MuJoCoDynamics:
    cfg = MatchConfig(
        arena=ARENA,
        agents=(AgentConfig(strategy=StrategySpec(id="a")),
                AgentConfig(strategy=StrategySpec(id="b"))),
        seed=0, backend="mujoco",
        backend_options={"settle_seconds": 0.2},
    )
    be = MuJoCoDynamics(cfg)
    be.reset(cfg, ((0.0, 0.0, 0.0), (1.4, 0.0, math.pi)), rng=None)
    return be


# ---------------------------------------------------------------------------
# 运动学
# ---------------------------------------------------------------------------


def test_ik_fk_roundtrip():
    rng = random.Random(0)
    for _ in range(300):
        px = rng.uniform(-0.14, 0.14)
        py = rng.uniform(-0.09, 0.09)
        pz = rng.uniform(-0.35, -0.27)
        for side in (1, -1):
            dy = side * HIP_LATERAL_OFFSET
            qx, qh, qk = leg_inverse_kinematics(px, py, pz, dy)
            xs, fy, fz = leg_forward_kinematics(qx, qh, qk, dy)
            assert xs == pytest.approx(px, abs=1e-9)
            assert fy == pytest.approx(py, abs=1e-9)
            assert fz == pytest.approx(pz, abs=1e-9)


def test_nominal_pose_matches_official_values():
    assert NOMINAL_FOOT_DROP == pytest.approx(0.31276, abs=1e-4)
    assert NOMINAL_BASE_HEIGHT == pytest.approx(0.33476, abs=1e-4)
    # 标称关节角的正运动学应与 IK 一致（站高 = 足端下沉 + 球半径）
    xs, py, pz = leg_forward_kinematics(0.0, -0.8, 1.4, HIP_LATERAL_OFFSET)
    assert -pz == pytest.approx(NOMINAL_FOOT_DROP, abs=1e-9)
    assert py == pytest.approx(HIP_LATERAL_OFFSET, abs=1e-9)
    # IK 回算标称足端 → 标称关节角
    qx, qh, qk = leg_inverse_kinematics(xs, py, pz, HIP_LATERAL_OFFSET)
    assert qx == pytest.approx(0.0, abs=1e-6)
    assert qh == pytest.approx(-0.8, abs=1e-6)
    assert qk == pytest.approx(1.4, abs=1e-6)


def test_ik_clamps_out_of_workspace():
    qx, qh, qk = leg_inverse_kinematics(0.5, 0.4, -0.05, HIP_LATERAL_OFFSET)
    assert all(math.isfinite(v) for v in (qx, qh, qk))
    xs, fy, fz = leg_forward_kinematics(qx, qh, qk, HIP_LATERAL_OFFSET)
    assert math.isfinite(xs + fy + fz)


def test_pd_torque_clipping_and_nan():
    q = np.zeros(12)
    qd = np.zeros(12)
    target = np.full(12, 5.0)  # 远超关节行程
    tau = pd_torque(target, q, qd)
    assert np.all(np.abs(tau) <= TAU_PEAK + 1e-9)
    tau_nan = pd_torque(np.full(12, np.nan), np.full(12, np.nan), np.full(12, np.inf))
    assert np.all(np.isfinite(tau_nan))
    assert list(JOINT_KP[:3]) == [35.0, 45.0, 60.0]
    assert list(JOINT_KD[:3]) == [1.0, 1.5, 2.0]


def test_quat_utils():
    assert quat_to_yaw((1, 0, 0, 0)) == pytest.approx(0.0)
    roll, pitch = quat_to_roll_pitch((math.cos(0.1), 0, 0, math.sin(0.1)))
    assert abs(roll) < 1e-6
    assert abs(pitch) < 1e-6
    assert quat_to_yaw((math.cos(0.5), 0, 0, math.sin(0.5))) == pytest.approx(1.0)


def test_controller_nan_free_5000_steps():
    """控制器 5000 个 500 Hz 物理步（10 s 仿真）无 NaN，站立稳定。"""
    be = _make_backend()
    try:
        data = be.data
        n = 5000
        worst_nan = False
        for k in range(n):
            be.step((Action(), Action()), 0.01)  # 每引擎步 5 子步
            if k % 250 == 0:
                assert np.all(np.isfinite(data.qpos))
                assert np.all(np.isfinite(data.qvel))
                assert np.all(np.isfinite(data.ctrl))
                worst_nan = worst_nan or not np.all(np.isfinite(data.ctrl))
        assert not worst_nan
        for dog in be.dogs:
            assert dog.mobility_ok, "站立 50 s 内不应摔倒"
            assert all(math.isfinite(v) for v in dog.joint_pos)
            assert math.isfinite(dog.heading) and math.isfinite(dog.yaw_rate)
        state = be.base_states()[0]
        assert 0.26 < state.base_z < 0.40
        roll, pitch = quat_to_roll_pitch(state.quat)
        assert abs(math.degrees(roll)) < 8.0
        assert abs(math.degrees(pitch)) < 8.0
    finally:
        be.close()


# ---------------------------------------------------------------------------
# 指令跟踪（通过 backend + 真物理）
# ---------------------------------------------------------------------------


def _run_command(command: Action, seconds: float) -> tuple[MuJoCoDynamics, tuple[float, float], float]:
    be = _make_backend()
    p0 = be.dogs[0].pos
    h0 = be.dogs[0].heading
    for _ in range(int(round(seconds / 0.01))):
        be.step((command, Action()), 0.01)
    dog = be.dogs[0]
    return be, (dog.pos[0] - p0[0], dog.pos[1] - p0[1]), dog.heading - h0


def test_walk_forward():
    be, disp, _ = _run_command(Action(vx=0.3), 2.0)
    try:
        assert be.dogs[0].mobility_ok
        assert disp[0] > 0.22, f"前进位移过小: {disp}"
        assert abs(disp[1]) < 0.3
        assert be.dogs[0].vel_body[0] > 0.08
    finally:
        be.close()


def test_turn_in_place():
    be, disp, dyaw = _run_command(Action(wz=0.6), 1.5)
    try:
        assert be.dogs[0].mobility_ok
        assert dyaw > math.radians(25.0), f"转向角过小: {math.degrees(dyaw):.1f}°"
        assert math.hypot(*disp) < 0.35, "原地转向不应大范围移动"
    finally:
        be.close()


def test_lateral_move():
    be, disp, _ = _run_command(Action(vy=0.15), 1.5)
    try:
        assert be.dogs[0].mobility_ok
        assert disp[1] > 0.08, f"左移位移过小: {disp}"
    finally:
        be.close()


def test_emergency_stop_stable():
    be = _make_backend()
    try:
        for _ in range(100):
            be.step((Action(vx=0.4), Action()), 0.01)
        for _ in range(150):
            be.step((Action(), Action()), 0.01)
        dog = be.dogs[0]
        assert dog.mobility_ok, "急停后不应摔倒"
        assert abs(dog.vel_body[0]) < 0.06 and abs(dog.vel_body[1]) < 0.06
        state = be.base_states()[0]
        assert 0.26 < state.base_z < 0.40
        roll, pitch = quat_to_roll_pitch(state.quat)
        assert abs(math.degrees(roll)) < 12.0
        assert abs(math.degrees(pitch)) < 12.0
    finally:
        be.close()


def test_controller_reset_and_properties():
    ctrl = TrotGaitController(GaitParams())
    assert ctrl.walking is False
    q = ctrl.update(0.002, (0.0, 0.0, 0.0), BaseState())
    assert q.shape == (12,)
    assert np.all(q >= JOINT_LO - 1e-9) and np.all(q <= JOINT_HI + 1e-9)
    assert ctrl.foot_targets.shape == (4, 3)
    assert np.allclose(ctrl.last_command, 0.0)
    # 非法输入也不产生 NaN
    q = ctrl.update(float("nan"), (float("nan"), 0.0, float("inf")),
                    BaseState(base_z=float("nan"), quat=(1, 0, 0, 0)))
    assert np.all(np.isfinite(q))
    ctrl.reset()
    assert ctrl.phase == 0.0 and ctrl.walking is False
    assert ctrl.params.kp_scale > 0
    assert ctrl.kp.shape == (12,) and ctrl.kd.shape == (12,)
    assert Q_NOMINAL_12.shape == (12,)
    assert len(LEG_SIDES) == 4

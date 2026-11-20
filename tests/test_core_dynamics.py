"""CORE 平面动力学测试（加速度/速度上限/制动/延迟/死区/碰撞/push 模式）。"""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from lite3_arena.core import dynamics, profiles
from lite3_arena.core.geometry import wrap_angle as g_wrap
from lite3_arena.core.dynamics import PlanarDynamics, create_backend
from lite3_arena.core.types import Action, MatchConfig, RulesConfig
from test_core_support import fast_rules, make_agents, make_config

POSES = ((-1.5, 0.0, 0.0), (1.5, 0.0, math.pi))


def _backend(config: MatchConfig | None = None, *, robot: str = "lite3_pro",
             rules: RulesConfig | None = None) -> PlanarDynamics:
    cfg = config or make_config(rules=rules, robot=robot)
    backend = create_backend(cfg)
    assert isinstance(backend, PlanarDynamics)
    backend.reset(cfg, POSES, None)
    return backend


def _drive(backend: PlanarDynamics, action: Action, steps: int, dt: float = 0.01) -> None:
    for _ in range(steps):
        backend.step((action, Action()), dt)


class TestPlanarBasics:
    def test_create_backend_planar(self) -> None:
        cfg = make_config()
        backend = create_backend(cfg)
        assert isinstance(backend, PlanarDynamics)
        assert isinstance(backend, dynamics.DynamicsBackend)

    def test_create_backend_unknown(self) -> None:
        cfg = make_config()
        cfg.backend = "not-a-backend"  # type: ignore[assignment]
        with pytest.raises(ValueError):
            create_backend(cfg)

    def test_create_backend_mujoco_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 无论真实 mujoco 子模块是否存在，都模拟"导入失败"验证降级报错
        monkeypatch.setitem(sys.modules, "lite3_arena.mujoco.backend", None)
        cfg = make_config(backend="mujoco")
        with pytest.raises(RuntimeError, match="mujoco 不可用"):
            create_backend(cfg)

    def test_reset_and_dogs(self) -> None:
        backend = _backend()
        dogs = backend.dogs
        assert len(dogs) == 2
        assert dogs[0].pos == pytest.approx((-1.5, 0.0))
        assert dogs[1].pos == pytest.approx((1.5, 0.0))
        assert dogs[0].heading == pytest.approx(0.0)
        assert dogs[0].vel_body == pytest.approx((0.0, 0.0))
        assert dogs[0].mobility_ok and dogs[1].mobility_ok
        assert backend.contact_pairs() == ()

    def test_dogs_are_copies(self) -> None:
        backend = _backend()
        state = backend.dogs[0]
        state.pos = (99.0, 99.0)  # 外部修改不应影响后端
        assert backend.dogs[0].pos == pytest.approx((-1.5, 0.0))


class TestKinematics:
    def test_latency_delay(self) -> None:
        """actuation_latency_s=0.05 → 前 5 个物理步不应产生速度。"""
        backend = _backend()
        _drive(backend, Action(vx=1.0), 4)
        assert backend.dogs[0].vel_body[0] == 0.0
        _drive(backend, Action(vx=1.0), 10)
        assert backend.dogs[0].vel_body[0] > 0.0

    def test_no_latency_robot_moves_immediately(self) -> None:
        backend = _backend(robot="lite3_ideal")
        backend.step((Action(vx=1.0), Action()), 0.01)
        assert backend.dogs[0].vel_body[0] > 0.0

    def test_forward_acceleration_limit(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        prev = 0.0
        for i in range(200):
            backend.step((Action(vx=robot.vx_max), Action()), 0.01)
            v = backend.dogs[0].vel_body[0]
            if i >= 3:
                assert v - prev <= robot.a_forward_max * 0.01 + 1e-9
            prev = v
        assert backend.dogs[0].vel_body[0] == pytest.approx(robot.vx_max, abs=0.02)

    def test_speed_saturation(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        _drive(backend, Action(vx=50.0, vy=50.0, wz=50.0), 400)
        state = backend.dogs[0]
        assert state.vel_body[0] <= robot.vx_max + 1e-9
        assert state.vel_body[1] <= robot.vy_max + 1e-9
        assert abs(state.yaw_rate) <= robot.wz_max + 1e-9

    def test_reverse_saturation(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        _drive(backend, Action(vx=-50.0), 400)
        assert backend.dogs[0].vel_body[0] >= robot.vx_min - 1e-9
        assert backend.dogs[0].vel_body[0] == pytest.approx(robot.vx_min, abs=0.05)

    def test_lateral_acceleration_limit(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        prev = 0.0
        for i in range(150):
            backend.step((Action(vy=robot.vy_max), Action()), 0.01)
            v = backend.dogs[0].vel_body[1]
            if i >= 3:
                assert v - prev <= robot.a_lateral_max * 0.01 + 1e-9
            prev = v

    def test_brake_limit_and_distance(self) -> None:
        """从 vx_max 松开指令：减速度不超过制动上限，且停在合理距离内。"""
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        _drive(backend, Action(vx=robot.vx_max), 300)
        start_x = backend.dogs[0].pos[0]
        start_v = backend.dogs[0].vel_body[0]
        assert start_v > 0.9
        prev = start_v
        steps = 0
        while backend.dogs[0].vel_body[0] > 0.0 and steps < 300:
            backend.step((Action(vx=0.0), Action()), 0.01)
            v = backend.dogs[0].vel_body[0]
            decel = (prev - v) / 0.01
            assert decel <= max(robot.brake_decel, robot.a_backward_max) + 1e-6
            prev = v
            steps += 1
        stop_distance = backend.dogs[0].pos[0] - start_x
        # 1 m/s 停车：v^2/(2*a) + 延迟滑行；a≈3.5~5，应 < 0.4 m
        assert 0.0 < stop_distance < 0.4
        assert backend.dogs[0].vel_body[0] == pytest.approx(0.0, abs=1e-6)

    def test_deadband(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        _drive(backend, Action(vx=robot.command_deadband * 0.5), 100)
        assert backend.dogs[0].vel_body[0] == 0.0
        _drive(backend, Action(vx=robot.command_deadband * 3), 100)
        assert backend.dogs[0].vel_body[0] > 0.0

    def test_yaw_rate_and_heading(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        backend = _backend()
        _drive(backend, Action(wz=1.0), 400)
        assert backend.dogs[0].yaw_rate == pytest.approx(1.0, abs=0.02)
        # heading 会被归一化到 (-pi, pi]
        expected_heading = g_wrap(1.0 * 0.01 * 396)
        assert abs(backend.dogs[0].heading - expected_heading) < 0.25
        # 反转
        _drive(backend, Action(wz=-1.0), 400)
        assert backend.dogs[0].yaw_rate == pytest.approx(-1.0, abs=0.02)

    def test_heading_integration_matches_position(self) -> None:
        """前进 + 转向：轨迹应是一条圆弧（朝向左转）。"""
        backend = _backend()
        for _ in range(200):
            backend.step((Action(vx=0.8, wz=1.0), Action()), 0.01)
        dog = backend.dogs[0]
        assert dog.pos[0] != pytest.approx(-1.5, abs=1e-3)
        assert dog.pos[1] > 0.0  # 左转 → y 增大
        assert dog.heading > 0.5

    def test_velocity_noise_deterministic(self) -> None:
        robot = profiles.get_robot("lite3_pro")
        robot.velocity_noise = 0.1
        rules = fast_rules()
        agents = make_agents(robot=robot)
        cfg = MatchConfig(arena=make_config().arena, agents=agents, rules=rules)
        b1 = PlanarDynamics(cfg)
        b2 = PlanarDynamics(cfg)
        b1.reset(cfg, POSES, np.random.default_rng(123))
        b2.reset(cfg, POSES, np.random.default_rng(123))
        for _ in range(100):
            b1.step((Action(vx=1.0), Action()), 0.01)
            b2.step((Action(vx=1.0), Action()), 0.01)
        assert b1.dogs[0].pos == pytest.approx(b2.dogs[0].pos)
        assert b1.dogs[0].vel_body == pytest.approx(b2.dogs[0].vel_body)


class TestCollision:
    def test_contact_detected(self) -> None:
        cfg = make_config()
        backend = PlanarDynamics(cfg)
        # 两狗初始就重叠
        backend.reset(cfg, ((-0.2, 0.0, 0.0), (0.2, 0.0, math.pi)), None)
        backend.step((Action(), Action()), 0.01)
        assert backend.contact_pairs() == ((0, 1),)
        assert backend.dogs[0].contact and backend.dogs[1].contact

    def test_no_contact_when_apart(self) -> None:
        backend = _backend()
        backend.step((Action(), Action()), 0.01)
        assert backend.contact_pairs() == ()
        assert not backend.dogs[0].contact

    def test_fault_mode_no_resolution(self) -> None:
        """fault 模式不解析冲量：位置/速度不被碰撞修正（由规则结束回合）。"""
        cfg = make_config(rules=fast_rules(contact_mode="fault"))
        backend = PlanarDynamics(cfg)
        backend.reset(cfg, ((-0.1, 0.0, 0.0), (0.1, 0.0, math.pi)), None)
        for _ in range(6):
            backend.step((Action(vx=1.0), Action(vx=1.0)), 0.01)
        assert backend.contact_pairs()  # 已接触
        # 速度仍朝前（未被反弹/停住）
        assert backend.dogs[0].vel_body[0] > 0.0 or backend.dogs[1].vel_body[0] < 0.0

    def test_push_mode_separates(self) -> None:
        cfg = make_config(rules=fast_rules(contact_mode="push", rounds=1, round_seconds=0.5))
        backend = PlanarDynamics(cfg)
        backend.reset(cfg, ((-0.2, 0.0, 0.0), (0.2, 0.0, math.pi)), None)
        backend.step((Action(vx=1.0), Action(vx=1.0)), 0.01)
        assert backend.contact_pairs() == ((0, 1),)
        # 位置分离后不再深度穿透
        gap = -0.2  # 仅粗略检查未崩溃 + 已分离
        assert abs(backend.dogs[0].pos[0] - backend.dogs[1].pos[0]) > 0.37
        _ = gap

    def test_mobility_failure_state_propagates(self) -> None:
        cfg = make_config()
        backend = PlanarDynamics(cfg)
        backend.reset(cfg, POSES, None)
        backend._dogs_state[0].mobility_ok = False  # 模拟后端判定摔倒
        _drive(backend, Action(vx=1.0), 50)
        assert backend.dogs[0].mobility_ok is False
        # 失效狗不再移动/加速
        assert backend.dogs[0].vel_body[0] == 0.0

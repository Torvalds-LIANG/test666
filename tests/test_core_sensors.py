"""CORE 感知模型测试：ideal 无噪声、FOV/量程、延迟、丢失、确定性、无泄漏。"""
from __future__ import annotations

import math

import numpy as np
import pytest

from lite3_arena.core import arenas, profiles
from lite3_arena.core.rng import MatchRandom
from lite3_arena.core.sensors import PerceptionPipeline
from lite3_arena.core.types import DogState, MatchConfig, SensorProfile
from test_core_support import fast_rules, make_agents


def _static_state(dog_id: int, pos: tuple[float, float], heading: float = 0.0,
                  vel: tuple[float, float] = (0.0, 0.0), yaw: float = 0.0) -> DogState:
    return DogState(id=dog_id, pos=pos, heading=heading, vel_body=vel, yaw_rate=yaw)


def _sensor_config(sensor: str | SensorProfile, arena: str = "square_4m") -> MatchConfig:
    return MatchConfig(
        arena=arenas.get_arena(arena),
        agents=make_agents(sensor=sensor),
        rules=fast_rules(),
        seed=7,
    )


def _pipeline(config: MatchConfig, poses, rngs) -> PerceptionPipeline:
    pipeline = PerceptionPipeline(config)
    pipeline.reset(0, poses, rngs, 0.0)
    return pipeline


class TestIdeal:
    def test_ideal_self_state_exact(self) -> None:
        config = _sensor_config("ideal")
        rng = MatchRandom(config.seed)
        pipeline = _pipeline(config, ((-1.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (-1.0, 0.0))
        state1 = _static_state(1, (1.0, 0.0), math.pi)
        pipeline.update(0.01, (state0, state1))
        obs = pipeline.observations(t=0.01, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.pos == pytest.approx(state0.pos, abs=1e-12)
        assert obs.heading == pytest.approx(state0.heading, abs=1e-12)
        assert obs.vel_body == pytest.approx((0.0, 0.0), abs=1e-12)
        assert obs.arena.id == config.arena.id
        assert obs.dt == pytest.approx(1.0 / config.control_hz)

    def test_ideal_opponent_visible_and_exact(self) -> None:
        config = _sensor_config("ideal")
        rng = MatchRandom(config.seed)
        state0 = _static_state(0, (-1.0, 0.0), 0.0)
        state1 = _static_state(1, (1.0, 0.5), math.pi, vel=(0.2, 0.0))
        pipeline = _pipeline(config, (state0.pos + (0.0,), state1.pos + (math.pi,)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        for k in range(1, 5):
            pipeline.update(k * 0.01, (state0, state1))
        obs = pipeline.observations(t=0.04, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.opponent is not None
        assert obs.opponent.pos == pytest.approx(state1.pos, abs=1e-12)
        assert obs.opponent.vel == pytest.approx(state1.vel_body, abs=1e-12)
        assert obs.opponent.heading == pytest.approx(math.pi, abs=1e-12)
        assert obs.opponent.visible is True
        assert obs.dist_to_opponent() == pytest.approx(math.hypot(2.0, 0.5))

    def test_ideal_sees_behind(self) -> None:
        """ideal FOV=360°，对方在正后方也应可见。"""
        config = _sensor_config("ideal")
        rng = MatchRandom(3)
        pipeline = _pipeline(config, ((-1.0, 0.0, math.pi), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (-1.0, 0.0), math.pi)   # 朝 -x
        state1 = _static_state(1, (1.0, 0.0), math.pi)    # 在 +x 后方
        pipeline.update(0.01, (state0, state1))
        obs = pipeline.observations(t=0.01, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.opponent is not None
        assert obs.opponent.pos == pytest.approx(state1.pos)

    def test_ideal_no_drift(self) -> None:
        config = _sensor_config("ideal")
        rng = MatchRandom(5)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (2.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        pose = (0.0, 0.0)
        heading = 0.0
        for k in range(1, 101):
            # 模拟匀速前进 + 转向的真实状态
            heading += 0.02 * 0.01
            pose = (pose[0] + math.cos(heading) * 0.01 * 0.5,
                    pose[1] + math.sin(heading) * 0.01 * 0.5)
            state0 = _static_state(0, pose, heading, vel=(0.5, 0.0), yaw=0.02)
            state1 = _static_state(1, (2.0, 0.0), math.pi)
            pipeline.update(k * 0.01, (state0, state1))
        obs = pipeline.observations(t=1.0, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.pos == pytest.approx(pose, abs=1e-9)
        assert obs.heading == pytest.approx(heading, abs=1e-9)


class TestDetectionModel:
    def test_fov_blocks_behind(self) -> None:
        realistic = profiles.get_sensor("realistic")
        config = _sensor_config(realistic)
        rng = MatchRandom(11)
        # dog0 朝 -x；dog1 在 +x（正后方，FOV 120° 看不到）
        pipeline = _pipeline(config, ((-1.0, 0.0, math.pi), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (-1.0, 0.0), math.pi)
        state1 = _static_state(1, (1.0, 0.0), math.pi)
        for k in range(1, 60):
            pipeline.update(k * 0.01, (state0, state1))
        obs = pipeline.observations(t=0.59, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.opponent is None

    def test_range_blocks(self) -> None:
        sensor = profiles.get_sensor("realistic")
        sensor.range_m = 1.0
        config = _sensor_config(sensor)
        rng = MatchRandom(13)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (2.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0)
        state1 = _static_state(1, (2.0, 0.0), math.pi)  # 距离 2 > range 1
        for k in range(1, 60):
            pipeline.update(k * 0.01, (state0, state1))
        obs = pipeline.observations(t=0.59, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.opponent is None

    def test_detection_latency(self) -> None:
        sensor = SensorProfile(
            detect_hz=10.0, detect_latency_s=0.2, fov_deg=360.0, range_m=10.0,
            pos_noise_std=0.0, vel_noise_std=0.0, heading_noise_std_deg=0.0,
            odom_drift_mps=0.0, gyro_bias_dps=0.0, self_pos_noise_std=0.0,
            self_vel_noise_std=0.0, self_heading_noise_std_deg=0.0,
        )
        config = _sensor_config(sensor)
        rng = MatchRandom(17)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0)
        state1 = _static_state(1, (1.0, 0.0), math.pi)
        # 第一次检测发生在 t=0.01（capture），0.2 s 后才可用
        pipeline.update(0.01, (state0, state1))
        early = pipeline.observations(t=0.01, round_index=0, round_time_left=10.0,
                                      scores=(0.0, 0.0))[0]
        assert early.opponent is None
        for k in range(2, 40):
            pipeline.update(k * 0.01, (state0, state1))
        late = pipeline.observations(t=0.39, round_index=0, round_time_left=10.0,
                                     scores=(0.0, 0.0))[0]
        assert late.opponent is not None
        assert late.opponent.age >= 0.1  # age 从"测量时刻"起算，包含检测延迟

    def test_lost_after_timeout(self) -> None:
        sensor = profiles.get_sensor("realistic")
        sensor.lost_after_s = 0.3
        sensor.fov_deg = 100.0
        config = _sensor_config(sensor)
        rng = MatchRandom(19)
        # 一开始对方在前方被看到，然后把对方瞬移到后方 → age 增长后 opponent=None
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0)
        front = _static_state(1, (1.0, 0.0), math.pi)
        for k in range(1, 30):
            pipeline.update(k * 0.01, (state0, front))
        obs_visible = pipeline.observations(t=0.29, round_index=0, round_time_left=10.0,
                                            scores=(0.0, 0.0))[0]
        assert obs_visible.opponent is not None
        behind = _static_state(1, (-1.0, 0.0), math.pi)
        for k in range(30, 100):
            pipeline.update(k * 0.01, (state0, behind))
        obs_lost = pipeline.observations(t=0.99, round_index=0, round_time_left=10.0,
                                         scores=(0.0, 0.0))[0]
        assert obs_lost.opponent is None

    def test_age_increases_without_new_measurement(self) -> None:
        sensor = profiles.get_sensor("realistic")
        sensor.fov_deg = 100.0
        config = _sensor_config(sensor)
        rng = MatchRandom(23)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0)
        front = _static_state(1, (1.0, 0.0), math.pi)
        for k in range(1, 30):
            pipeline.update(k * 0.01, (state0, front))
        behind = _static_state(1, (-1.0, 0.0), math.pi)
        ages = []
        for k in range(30, 80):
            pipeline.update(k * 0.01, (state0, behind))
            obs = pipeline.observations(t=k * 0.01, round_index=0, round_time_left=5.0,
                                        scores=(0.0, 0.0))[0]
            if obs.opponent is not None:
                ages.append(obs.opponent.age)
                if obs.opponent.age > 0.30:  # 明显过期后不可见
                    assert obs.opponent.visible is False
        assert ages
        assert ages[-1] > ages[0]


class TestNoiseDeterminism:
    def test_same_seed_same_observations(self) -> None:
        config = _sensor_config("realistic")
        rng_a = MatchRandom(config.seed)
        rng_b = MatchRandom(config.seed)
        poses = ((0.0, 0.0, 0.0), (1.0, 0.5, math.pi))
        pipe_a = _pipeline(config, poses, (rng_a.sensor_rng(0, 0), rng_a.sensor_rng(1, 0)))
        pipe_b = _pipeline(config, poses, (rng_b.sensor_rng(0, 0), rng_b.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0, vel=(0.3, 0.0), yaw=0.1)
        state1 = _static_state(1, (1.0, 0.5), math.pi)
        for k in range(1, 200):
            pipe_a.update(k * 0.01, (state0, state1))
            pipe_b.update(k * 0.01, (state0, state1))
        obs_a = pipe_a.observations(t=1.99, round_index=0, round_time_left=5.0,
                                    scores=(0.0, 0.0))
        obs_b = pipe_b.observations(t=1.99, round_index=0, round_time_left=5.0,
                                    scores=(0.0, 0.0))
        for x, y in zip(obs_a, obs_b):
            assert x.pos == y.pos
            assert x.heading == y.heading
            assert x.vel_body == y.vel_body
            if x.opponent is None:
                assert y.opponent is None
            else:
                assert x.opponent.pos == y.opponent.pos
                assert x.opponent.vel == y.opponent.vel
                assert x.opponent.age == y.opponent.age

    def test_different_seed_differs(self) -> None:
        config = _sensor_config("realistic")
        poses = ((0.0, 0.0, 0.0), (1.0, 0.5, math.pi))
        p1 = _pipeline(config, poses, (MatchRandom(1).sensor_rng(0, 0),
                                       MatchRandom(1).sensor_rng(1, 0)))
        p2 = _pipeline(config, poses, (MatchRandom(2).sensor_rng(0, 0),
                                       MatchRandom(2).sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0)
        state1 = _static_state(1, (1.0, 0.5), math.pi)
        for k in range(1, 300):
            p1.update(k * 0.01, (state0, state1))
            p2.update(k * 0.01, (state0, state1))
        pos1 = p1.believed()[0]
        pos2 = p2.believed()[0]
        assert not np.allclose(pos1, pos2, atol=1e-9)

    def test_noisy_estimate_not_true_state(self) -> None:
        """大噪声档案：策略看到的自身位置应明显偏离真实状态（证明不是直读真值）。"""
        sensor = profiles.get_sensor("realistic")
        sensor.self_pos_noise_std = 1.0
        config = _sensor_config(sensor)
        rng = MatchRandom(29)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        true_pos = (0.0, 0.0)
        state0 = _static_state(0, true_pos, 0.0)
        state1 = _static_state(1, (1.0, 0.0), math.pi)
        pipeline.update(0.01, (state0, state1))
        errors = []
        for _ in range(30):
            obs = pipeline.observations(t=0.01, round_index=0, round_time_left=5.0,
                                        scores=(0.0, 0.0))[0]
            errors.append(math.hypot(obs.pos[0] - true_pos[0], obs.pos[1] - true_pos[1]))
        assert max(errors) > 0.5  # 噪声 std=1.0，必然会明显偏离
        assert not hasattr(pipeline.dogs[0], "_true_state")

    def test_nonexact_arena_belief(self) -> None:
        sensor = profiles.get_sensor("ideal")
        sensor.exact_arena = False
        config = _sensor_config(sensor)
        rng = MatchRandom(31)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0))
        state1 = _static_state(1, (1.0, 0.0), math.pi)
        pipeline.update(0.01, (state0, state1))
        obs = pipeline.observations(t=0.01, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert obs.arena.id != config.arena.id
        assert obs.arena.polygon[0] != pytest.approx(config.arena.polygon[0])

    def test_believed_poses_shape(self) -> None:
        config = _sensor_config("realistic")
        rng = MatchRandom(37)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.5, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        believed = pipeline.believed()
        assert len(believed) == 2
        assert len(believed[0]) == 3
        assert all(isinstance(v, float) for v in believed[0])


class TestEngineIntegration:
    def test_observation_does_not_expose_engine(self) -> None:
        """Observation 是纯数据容器：不引用 engine/backend，只有估计字段。"""
        config = _sensor_config("ideal")
        rng = MatchRandom(41)
        pipeline = _pipeline(config, ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi)),
                             (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0.0, 0.0), 0.0)
        state1 = _static_state(1, (1.0, 0.0), math.pi)
        pipeline.update(0.01, (state0, state1))
        obs = pipeline.observations(t=0.01, round_index=0, round_time_left=10.0,
                                    scores=(0.0, 0.0))[0]
        assert not hasattr(obs, "true_state")
        assert not hasattr(obs, "engine")
        assert obs.self_id == 0
        # 对方估计是独立数据对象
        assert obs.opponent is not state1

    def test_pipeline_updates_are_independent(self) -> None:
        config = _sensor_config("realistic")
        rng = MatchRandom(43)
        poses = ((0.0, 0.0, 0.0), (1.0, 0.0, math.pi))
        pipe = _pipeline(config, poses, (rng.sensor_rng(0, 0), rng.sensor_rng(1, 0)))
        state0 = _static_state(0, (0, 0), 0.0)
        state1 = _static_state(1, (1, 0), math.pi)
        for k in range(1, 20):
            pipe.update(k * 0.01, (state0, state1))
        believed = pipe.believed()
        # 两狗独立估计，不应完全相同（各自独立噪声流）
        assert believed[0] != believed[1]

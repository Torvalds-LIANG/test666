"""感知与状态估计流水线（DESIGN §5）。

"单一物理真相"原则
------------------
- 物理后端 / 规则引擎看**真实状态**；
- 策略只能拿到本模块构造的 :class:`~lite3_arena.core.types.Observation`
  （自身位置/速度/朝向的"估计值" + 对方测量 + 已知场地）；
- 真实状态只在 :meth:`DogPerception.update` 的入参里出现，本模块**不保存**它，
  因此策略无法通过 Observation/引擎属性读到真实状态。

建模环节
--------
对方感知（前向相机）
    按 ``detect_hz`` 定期检测；只有对方在 FOV 内且距离 ≤ ``range_m`` 才产生一次
    测量（位置/速度/朝向加高斯噪声），测量结果延迟 ``detect_latency_s`` 才可用。
    FOV 外只保留"最后一次测量 + age"；超过 ``lost_after_s`` 未更新 ⇒ ``opponent=None``。
自身状态估计
    位置 = 里程计航位推算 + 随机游走漂移（``odom_drift_mps``，单位 m/√s），
    输出再叠加 ``self_pos_noise_std``；朝向积分陀螺零偏（每回合随机常量）；
    速度/角速度输出叠加测量噪声。
场地知识
    ``exact_arena=True`` 时直接给精确场地；否则每回合生成一个带平移/旋转误差的
    近似多边形（默认预设全部为精确）。

确定性
------
每个 :class:`DogPerception` 使用独立的 numpy Generator（由
``core.rng.MatchRandom.sensor_rng(dog_id, round_index)`` 派生），
随机数消耗顺序固定（每次 update / observation 的顺序恒定），因此同 seed 可复现。
"""
from __future__ import annotations

import math
from typing import Any

from lite3_arena.core.geometry import body_to_world, transform_polygon, wrap_angle
from lite3_arena.core.types import (
    ArenaSpec,
    DogState,
    MatchConfig,
    Observation,
    OpponentObservation,
    SensorProfile,
)

__all__ = ["DogPerception", "PerceptionPipeline"]


class DogPerception:
    """单只狗的感知/估计流水线。"""

    def __init__(self, config: MatchConfig, dog_id: int) -> None:
        self.dog_id = int(dog_id)
        self._config = config
        self._profile: SensorProfile = config.agents[dog_id].sensor
        self._arena: ArenaSpec = config.arena
        self._dt: float = float(config.dt)
        self._control_dt: float = 1.0 / float(config.control_hz)
        self._rng: Any = None
        # ---- 自身估计状态 ----
        self._est_pos: tuple[float, float] = (0.0, 0.0)
        self._est_heading: float = 0.0
        self._est_vel_body: tuple[float, float] = (0.0, 0.0)
        self._est_yaw_rate: float = 0.0
        self._gyro_bias: float = 0.0
        self._last_update_t: float = 0.0
        # ---- 对方测量 ----
        self._next_detect_t: float = 0.0
        #: 待投递测量：(投递时刻, 测量时刻, 位置, 速度, 朝向)
        self._pending: list[tuple[float, float, tuple[float, float],
                                  tuple[float, float], float]] = []
        self._last_measure: tuple[float, tuple[float, float], tuple[float, float],
                                  float] | None = None
        # ---- 场地知识 ----
        self._arena_belief: ArenaSpec = config.arena
        self.round_index: int = 0

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def reset(self, round_index: int, pose: tuple[float, float, float],
              rng: Any, t0: float) -> None:
        """回合开始时重置估计与测量缓存。"""
        self.round_index = int(round_index)
        self._rng = rng
        profile = self._profile
        self._est_pos = (float(pose[0]), float(pose[1]))
        self._est_heading = wrap_angle(float(pose[2]))
        self._est_vel_body = (0.0, 0.0)
        self._est_yaw_rate = 0.0
        self._last_update_t = float(t0)
        self._next_detect_t = float(t0)
        self._pending.clear()
        self._last_measure = None
        # 陀螺零偏：每回合随机常量（理想档案为 0）
        if profile.gyro_bias_dps > 0.0:
            bias_max = math.radians(profile.gyro_bias_dps)
            self._gyro_bias = float(rng.uniform(-bias_max, bias_max))
        else:
            self._gyro_bias = 0.0
        # 场地知识（可选误差）
        self._arena_belief = self._make_arena_belief()

    def _make_arena_belief(self) -> ArenaSpec:
        """按 ``exact_arena`` 生成策略看到的场地（带误差时做小扰动）。"""
        arena = self._arena
        profile = self._profile
        if profile.exact_arena:
            return arena
        offset = (float(self._rng.normal(0.0, 0.08)), float(self._rng.normal(0.0, 0.08)))
        angle = math.radians(float(self._rng.normal(0.0, 1.5)))
        poly = transform_polygon(arena.polygon, angle=angle, offset=offset)
        return ArenaSpec(
            id=f"{arena.id}_est",
            name=f"{arena.name}（估计）",
            polygon=tuple((round(x, 6), round(y, 6)) for x, y in poly),
            description="感知模型生成的带误差场地估计",
            tags=arena.tags,
            spawns=None,
        )

    # ------------------------------------------------------------------
    # 每物理步更新（航位推算 + 检测调度 + 延迟投递）
    # ------------------------------------------------------------------
    def update(self, t: float, self_true: DogState, opp_true: DogState) -> None:
        """用真实状态做"传感器测量"并推进估计；真实状态不会被保存。"""
        rng = self._rng
        profile = self._profile
        dt = float(t) - self._last_update_t
        if dt <= 0.0:  # 同一时刻重复调用：只做检测调度
            dt = 0.0

        # ---- 1) 朝向：陀螺仪（真实角速度 + 零偏）积分 ----
        self._est_heading = wrap_angle(
            self._est_heading + (float(self_true.yaw_rate) + self._gyro_bias) * dt
        )

        # ---- 2) 速度/角速度测量（加噪声）----
        vx, vy = self_true.vel_body
        if profile.self_vel_noise_std > 0.0 and rng is not None:
            sigma = profile.self_vel_noise_std
            vx += float(rng.normal(0.0, sigma))
            vy += float(rng.normal(0.0, sigma))
        self._est_vel_body = (float(vx), float(vy))
        yaw_rate = float(self_true.yaw_rate) + self._gyro_bias
        if profile.self_vel_noise_std > 0.0 and rng is not None:
            yaw_rate += float(rng.normal(0.0, profile.self_vel_noise_std))
        self._est_yaw_rate = yaw_rate

        # ---- 3) 里程计漂移随机游走：std = odom_drift_mps * sqrt(dt) ----
        px, py = self._est_pos
        if profile.odom_drift_mps > 0.0 and rng is not None and dt > 0.0:
            sigma = profile.odom_drift_mps * math.sqrt(dt)
            px += float(rng.normal(0.0, sigma))
            py += float(rng.normal(0.0, sigma))
        # 航位推算：用"新朝向 + 测量速度"积分（与物理积分顺序一致，ideal 下精确）
        wx, wy = body_to_world(self._est_heading, self._est_vel_body)
        self._est_pos = (px + wx * dt, py + wy * dt)

        # ---- 4) 对方检测调度（按 detect_hz；每次 update 最多检测一次）----
        period = 1.0 / profile.detect_hz if profile.detect_hz > 0 else 0.0
        if period > 0.0 and t + 1e-12 >= self._next_detect_t:
            self._try_detect(t, self_true, opp_true)
            self._next_detect_t += period
            if self._next_detect_t <= t:  # 追赶：避免一次 update 内爆发式多次检测
                self._next_detect_t = t + period

        # ---- 5) 延迟投递（保留"测量时刻"用于 age）----
        now = float(t)
        while self._pending and self._pending[0][0] <= now + 1e-12:
            item = self._pending.pop(0)
            self._last_measure = (item[1], item[2], item[3], item[4])

        self._last_update_t = float(t)

    def _try_detect(self, t: float, self_true: DogState, opp_true: DogState) -> None:
        """FOV/量程门控 + 噪声测量 + 延迟入队。"""
        profile = self._profile
        dx = float(opp_true.pos[0]) - float(self_true.pos[0])
        dy = float(opp_true.pos[1]) - float(self_true.pos[1])
        dist = math.hypot(dx, dy)
        if dist > profile.range_m:
            return
        if profile.fov_deg < 360.0:
            bearing = wrap_angle(math.atan2(dy, dx) - float(self_true.heading))
            if abs(bearing) > math.radians(profile.fov_deg) * 0.5:
                return
        rng = self._rng
        pos = (float(opp_true.pos[0]), float(opp_true.pos[1]))
        vel = (float(opp_true.vel_body[0]), float(opp_true.vel_body[1]))
        heading = float(opp_true.heading)
        if rng is not None:
            if profile.pos_noise_std > 0.0:
                pos = (pos[0] + float(rng.normal(0.0, profile.pos_noise_std)),
                       pos[1] + float(rng.normal(0.0, profile.pos_noise_std)))
            if profile.vel_noise_std > 0.0:
                vel = (vel[0] + float(rng.normal(0.0, profile.vel_noise_std)),
                       vel[1] + float(rng.normal(0.0, profile.vel_noise_std)))
            if profile.heading_noise_std_deg > 0.0:
                heading = wrap_angle(heading + math.radians(
                    float(rng.normal(0.0, profile.heading_noise_std_deg))))
        deliver_t = float(t) + max(0.0, profile.detect_latency_s)
        self._pending.append((deliver_t, float(t), pos, vel, heading))

    # ------------------------------------------------------------------
    # 构造 Observation
    # ------------------------------------------------------------------
    def believed_pose(self) -> tuple[float, float, float]:
        """当前"认知位姿" ``(x, y, heading)``（用于回放/GUI 调试叠加）。"""
        return (self._est_pos[0], self._est_pos[1], self._est_heading)

    def observation(self, *, t: float, round_index: int, round_time_left: float,
                    own_score: float, opp_score: float) -> Observation:
        """为策略构造一次 Observation（只含估计/测量数据）。"""
        rng = self._rng
        profile = self._profile
        pos = self._est_pos
        heading = self._est_heading
        # 测量噪声（叠加在输出上，不进入积分状态，避免噪声被累积）
        if rng is not None and profile.self_pos_noise_std > 0.0:
            pos = (pos[0] + float(rng.normal(0.0, profile.self_pos_noise_std)),
                   pos[1] + float(rng.normal(0.0, profile.self_pos_noise_std)))
        if rng is not None and profile.self_heading_noise_std_deg > 0.0:
            heading = wrap_angle(heading + math.radians(
                float(rng.normal(0.0, profile.self_heading_noise_std_deg))))

        opponent: OpponentObservation | None = None
        if self._last_measure is not None:
            measured_t, mpos, mvel, mheading = self._last_measure
            age = float(t) - measured_t
            if age <= profile.lost_after_s:
                # "新鲜"窗口 = 1.5 个检测周期 + 检测延迟（延迟内刚测到的仍算可见）
                fresh_window = (1.5 / profile.detect_hz
                                + max(0.0, profile.detect_latency_s))
                opponent = OpponentObservation(
                    pos=mpos,
                    vel=mvel,
                    heading=mheading,
                    age=age,
                    visible=age <= fresh_window,
                )
        return Observation(
            t=float(t),
            round_index=int(round_index),
            round_time_left=float(round_time_left),
            self_id=self.dog_id,
            pos=(float(pos[0]), float(pos[1])),
            heading=float(heading),
            vel_body=(self._est_vel_body[0], self._est_vel_body[1]),
            yaw_rate=float(self._est_yaw_rate),
            opponent=opponent,
            arena=self._arena_belief,
            own_score=float(own_score),
            opp_score=float(opp_score),
            dt=self._control_dt,
        )


class PerceptionPipeline:
    """两只狗的感知流水线编排。"""

    def __init__(self, config: MatchConfig) -> None:
        self._config = config
        self._dogs: tuple[DogPerception, DogPerception] = (
            DogPerception(config, 0),
            DogPerception(config, 1),
        )

    # ------------------------------------------------------------------
    def reset(self, round_index: int, poses: tuple[tuple[float, float, float],
                                                    tuple[float, float, float]],
              rngs: tuple[Any, Any], t0: float) -> None:
        """回合开始时重置两只狗的感知（``rngs`` 为各自独立 Generator）。"""
        for dog, pose, rng in zip(self._dogs, poses, rngs):
            dog.reset(round_index, pose, rng, t0)

    def update(self, t: float, dogs: tuple[DogState, DogState]) -> None:
        """每物理步调用：两只狗分别感知对方。"""
        self._dogs[0].update(t, dogs[0], dogs[1])
        self._dogs[1].update(t, dogs[1], dogs[0])

    def observations(self, *, t: float, round_index: int, round_time_left: float,
                     scores: tuple[float, float]) -> tuple[Observation, Observation]:
        """控制周期给两只狗各构造一次 Observation。"""
        own0, own1 = scores
        return (
            self._dogs[0].observation(t=t, round_index=round_index,
                                      round_time_left=round_time_left,
                                      own_score=own0, opp_score=own1),
            self._dogs[1].observation(t=t, round_index=round_index,
                                      round_time_left=round_time_left,
                                      own_score=own1, opp_score=own0),
        )

    def believed(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        """两只狗的认知位姿（GUI 调试叠加 / 回放 believed 字段）。"""
        return (self._dogs[0].believed_pose(), self._dogs[1].believed_pose())

    @property
    def dogs(self) -> tuple[DogPerception, DogPerception]:
        """底层单狗感知对象（测试/调试用；不要传给策略）。"""
        return self._dogs

"""物理后端：``PlanarDynamics``（默认平面模型）与 ``create_backend``（DESIGN §4、§11.5.2）。

模型（DESIGN §4.1）
-------------------
每只狗的状态 ``(x, y, θ, vx_body, vy_body, ω)``，物理步 ``dt=0.01``，半隐式欧拉：

1. 指令先进入**延迟队列**（``actuation_latency_s``），到期后经过死区与饱和裁剪；
2. 线加速度按方向选择 ``a_forward / a_backward / a_lateral`` 上限，
   用一阶跟踪 ``a_des = (v_target - v) / vel_tau`` 逼近目标速度；
3. **制动限制**：加速度方向与当前速度相反（减速）时再受 ``brake_decel`` 限制，
   模拟"刹不住"的真实惯性（边界博弈的关键）；
4. 角速度同构：``ω̇ = clamp((wz_target - ω)/yaw_tau, ±alpha_max)``；
5. ``θ += ω dt``，``[x, y] += R(θ) @ v_body * dt``。

碰撞（DESIGN §4.2）
-------------------
狗体是胶囊体（轴的半长 ``capsule_half_length``、半径 ``capsule_radius``），
用线段-线段最近距离做胶囊-胶囊接触检测：

- ``contact_mode="fault"``：只记录接触（``DogState.contact`` / ``contact_pairs()``），
  由规则引擎判负，本后端不解析冲量；
- ``contact_mode="push"``（实验）：施加恢复系数 0.1 的法向冲量 + 位置分离，
  回合不终止；高速对撞判罚由规则引擎按接触法向相对速度决定。

本模块**只依赖** types / geometry（不 import core.match / sensors / rules），
可被 MuJoCo 后端按同一 :class:`DynamicsBackend` 协议并行替换。
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Protocol, runtime_checkable

from lite3_arena.core.geometry import (
    capsule_capsule_contact,
    clamp,
    wrap_angle,
    world_to_body,
)
from lite3_arena.core.types import Action, DogState, MatchConfig, RobotProfile

__all__ = [
    "DynamicsBackend",
    "PlanarDynamics",
    "create_backend",
    "PLAYER_RESTITUTION",
]

#: push 模式下的恢复系数（近似非弹性碰撞）。
PLAYER_RESTITUTION: float = 0.1


@runtime_checkable
class DynamicsBackend(Protocol):
    """物理后端协议（DESIGN §11.5.2）。"""

    def reset(self, config: MatchConfig,
              initial_poses: tuple[tuple[float, float, float], tuple[float, float, float]],
              rng: Any) -> None:
        """按初始位姿重置两狗状态；``rng`` 用于过程噪声（可传 None）。"""
        ...

    def step(self, commands: tuple[Action, Action], dt: float) -> None:
        """推进一个物理步；``commands`` 为两只狗的最新速度指令。"""
        ...

    @property
    def dogs(self) -> tuple[DogState, ...]:
        """当前真实状态（引擎/渲染用，不给策略）。"""
        ...

    def contact_pairs(self) -> tuple[tuple[int, int], ...]:
        """本步发生接触的狗对（地面/自身接触不算）。"""
        ...

    def close(self) -> None:
        """释放资源（Planar 为空实现）。"""
        ...


def _as_action(value: Any) -> Action:
    """把策略返回值容错转成 Action（非法值一律按全零处理）。"""
    if isinstance(value, Action):
        act = value
    elif isinstance(value, dict):
        act = Action.from_dict(value)
    else:
        return Action()
    vx, vy, wz = float(act.vx), float(act.vy), float(act.wz)
    if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(wz)):
        return Action()
    return Action(vx=vx, vy=vy, wz=wz)


class _DogKinematics:
    """单狗平面运动学状态容器（内部使用，避免每步分配大量临时对象）。"""

    __slots__ = ("x", "y", "heading", "vx", "vy", "wz", "mobility_ok", "contact",
                 "joint_pos")

    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.mobility_ok = True
        self.contact = False
        self.joint_pos: tuple[float, ...] | None = None

    def reset(self, pose: tuple[float, float, float]) -> None:
        self.x, self.y = float(pose[0]), float(pose[1])
        self.heading = wrap_angle(float(pose[2]))
        self.vx = self.vy = self.wz = 0.0
        self.mobility_ok = True
        self.contact = False
        self.joint_pos = None


@runtime_checkable
class _BackendImpl(DynamicsBackend, Protocol):  # pragma: no cover - 类型辅助
    pass


class PlanarDynamics:
    """默认平面运动学后端（快、确定、可批量）。"""

    def __init__(self, config: MatchConfig) -> None:
        self._config = config
        self._dt = float(config.dt)
        self._robots: tuple[RobotProfile, RobotProfile] = (
            config.agents[0].robot, config.agents[1].robot,
        )
        self._dogs_state: list[_DogKinematics] = [_DogKinematics(), _DogKinematics()]
        #: 当前已生效的指令目标（延迟队列出队后、死区/饱和前）
        self._targets: list[Action] = [Action(), Action()]
        #: 最近一次收到的原始指令（用于只在变化时入队）
        self._last_issued: list[Action] = [Action(), Action()]
        #: 延迟队列：每狗一个 (生效步号, Action)
        self._queues: list[deque[tuple[int, Action]]] = [deque(), deque()]
        self._contacts: tuple[tuple[int, int], ...] = ()
        self._step_index = 0
        self._rng: Any = None
        self._latency_steps: list[int] = [0, 0]
        self._update_latency_steps()

    # ------------------------------------------------------------------
    # 配置/尺寸
    # ------------------------------------------------------------------
    def _update_latency_steps(self) -> None:
        dt = self._dt
        self._latency_steps = [
            int(round(max(0.0, r.actuation_latency_s) / dt)) for r in self._robots
        ]

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def robots(self) -> tuple[RobotProfile, RobotProfile]:
        return self._robots

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def reset(self, config: MatchConfig,
              initial_poses: tuple[tuple[float, float, float], tuple[float, float, float]],
              rng: Any) -> None:
        """重置两狗状态、指令队列与过程噪声源。"""
        self._config = config
        self._dt = float(config.dt)
        self._robots = (config.agents[0].robot, config.agents[1].robot)
        self._update_latency_steps()
        self._rng = rng
        if len(initial_poses) != 2:  # pragma: no cover - 防御
            raise ValueError("initial_poses 必须是 2 个 (x, y, heading)")
        for i, pose in enumerate(initial_poses):
            self._dogs_state[i].reset(pose)
            self._queues[i].clear()
            self._targets[i] = Action()
            self._last_issued[i] = Action()
        self._contacts = ()
        self._step_index = 0

    def close(self) -> None:
        """Planar 后端无外部资源。"""
        self._queues[0].clear()
        self._queues[1].clear()

    # ------------------------------------------------------------------
    # 指令：延迟队列 + 死区 + 饱和
    # ------------------------------------------------------------------
    def _enqueue(self, dog: int, action: Action) -> None:
        last = self._last_issued[dog]
        if (action.vx == last.vx and action.vy == last.vy and action.wz == last.wz):
            return  # 指令未变化，不重复入队
        self._last_issued[dog] = action
        due = self._step_index + self._latency_steps[dog]
        self._queues[dog].append((due, action))

    def _pop_due(self, dog: int) -> None:
        queue = self._queues[dog]
        while queue and queue[0][0] <= self._step_index:
            self._targets[dog] = queue.popleft()[1]

    def _apply_command_limits(self, dog: int, action: Action) -> tuple[float, float, float]:
        """死区 + 饱和：得到真正下发的目标速度。"""
        robot = self._robots[dog]
        vx, vy, wz = action.vx, action.vy, action.wz
        deadband = max(0.0, robot.command_deadband)
        if abs(vx) < deadband:
            vx = 0.0
        if abs(vy) < deadband:
            vy = 0.0
        vx = clamp(vx, robot.vx_min, robot.vx_max)
        vy = clamp(vy, -robot.vy_max, robot.vy_max)
        wz = clamp(wz, -robot.wz_max, robot.wz_max)
        return (vx, vy, wz)

    # ------------------------------------------------------------------
    # 积分
    # ------------------------------------------------------------------
    @staticmethod
    def _integrate_linear(cur: float, target: float, tau: float, a_max: float,
                          brake_decel: float, dt: float) -> float:
        """单个线速度分量的半隐式积分（含加速度饱和与制动限制）。"""
        a_des = (target - cur) / tau
        if a_des > a_max:
            a_des = a_max
        elif a_des < -a_max:
            a_des = -a_max
        # 制动限制：加速度与当前速度方向相反（减速）时受主动减速上限约束
        if cur > 0.0 and a_des < 0.0:
            if a_des < -brake_decel:
                a_des = -brake_decel
        elif cur < 0.0 and a_des > 0.0:
            if a_des > brake_decel:
                a_des = brake_decel
        return cur + a_des * dt

    @staticmethod
    def _integrate_angular(cur: float, target: float, tau: float, alpha_max: float,
                           dt: float) -> float:
        """角速度的半隐式积分（角加速度饱和）。"""
        alpha = (target - cur) / tau
        if alpha > alpha_max:
            alpha = alpha_max
        elif alpha < -alpha_max:
            alpha = -alpha_max
        return cur + alpha * dt

    def _integrate_dog(self, dog: int) -> None:
        state = self._dogs_state[dog]
        robot = self._robots[dog]
        if not state.mobility_ok:
            return
        tvx, tvy, twz = self._apply_command_limits(dog, self._targets[dog])

        # ---- 线速度（前向 / 横向分别取加速度上限 + 制动限制）----
        a_fwd = robot.a_forward_max if tvx >= 0.0 else robot.a_backward_max
        nvx = self._integrate_linear(state.vx, tvx, robot.vel_tau, a_fwd,
                                     robot.brake_decel, self._dt)
        nvy = self._integrate_linear(state.vy, tvy, robot.vel_tau, robot.a_lateral_max,
                                     robot.brake_decel, self._dt)

        # ---- 过程噪声（默认 0；用于"机器人本身不稳"的实验）----
        if robot.velocity_noise > 0.0 and self._rng is not None:
            sigma = robot.velocity_noise
            nvx += float(self._rng.normal(0.0, sigma))
            nvy += float(self._rng.normal(0.0, sigma))

        # ---- 速度硬限幅（含过程噪声后的保护）----
        state.vx = clamp(nvx, robot.vx_min, robot.vx_max)
        state.vy = clamp(nvy, -robot.vy_max, robot.vy_max)

        # ---- 角速度 ----
        nwz = self._integrate_angular(state.wz, twz, robot.yaw_tau, robot.alpha_max,
                                      self._dt)
        state.wz = clamp(nwz, -robot.wz_max, robot.wz_max)

        # ---- 位姿积分（θ 先更新，再按新 θ 平移：与 DESIGN §4.1 公式一致）----
        state.heading = wrap_angle(state.heading + state.wz * self._dt)
        c, s = math.cos(state.heading), math.sin(state.heading)
        state.x += (state.vx * c - state.vy * s) * self._dt
        state.y += (state.vx * s + state.vy * c) * self._dt

    # ------------------------------------------------------------------
    # 碰撞
    # ------------------------------------------------------------------
    def _capsule(self, dog: int) -> tuple[tuple[float, float], float, float, float]:
        robot = self._robots[dog]
        state = self._dogs_state[dog]
        return (state.x, state.y), state.heading, robot.capsule_half_length, robot.capsule_radius

    def _resolve_contacts(self) -> None:
        """胶囊-胶囊接触检测；fault 模式只记录，push 模式做冲量+分离。"""
        base = self._capsule(0)
        other = self._capsule(1)
        contact = capsule_capsule_contact(
            base[0], base[1], base[2], base[3],
            other[0], other[1], other[2], other[3],
        )
        s0, s1 = self._dogs_state
        s0.contact = s1.contact = False
        if not contact.touching:
            self._contacts = ()
            return
        self._contacts = ((0, 1),)
        s0.contact = s1.contact = True
        if self._config.rules.contact_mode != "push":
            return  # fault 模式：引擎会在同一物理步判碰撞结束，不解析冲量

        # ---- push 模式：位置分离 + 等质量法向冲量 ----
        n = contact.normal
        overlap = contact.penetration
        if overlap > 0.0:
            s0.x -= 0.5 * overlap * n[0]
            s0.y -= 0.5 * overlap * n[1]
            s1.x += 0.5 * overlap * n[0]
            s1.y += 0.5 * overlap * n[1]

        v0 = self._world_velocity(0)
        v1 = self._world_velocity(1)
        closing = (v0[0] - v1[0]) * n[0] + (v0[1] - v1[1]) * n[1]
        if closing > 0.0:  # 正在相互接近 → 施加非弹性冲量
            j = 0.5 * (1.0 + PLAYER_RESTITUTION) * closing
            v0 = (v0[0] - j * n[0], v0[1] - j * n[1])
            v1 = (v1[0] + j * n[0], v1[1] + j * n[1])
            self._set_world_velocity(0, v0)
            self._set_world_velocity(1, v1)

    def _world_velocity(self, dog: int) -> tuple[float, float]:
        state = self._dogs_state[dog]
        c, s = math.cos(state.heading), math.sin(state.heading)
        return (state.vx * c - state.vy * s, state.vx * s + state.vy * c)

    def _set_world_velocity(self, dog: int, v_world: tuple[float, float]) -> None:
        state = self._dogs_state[dog]
        robot = self._robots[dog]
        bx, by = world_to_body(state.heading, v_world)
        state.vx = clamp(bx, robot.vx_min, robot.vx_max)
        state.vy = clamp(by, -robot.vy_max, robot.vy_max)

    # ------------------------------------------------------------------
    # 对外接口
    # ------------------------------------------------------------------
    def step(self, commands: tuple[Action, Action], dt: float) -> None:
        """推进一个物理步（固定使用构造/reset 时的 ``config.dt``；``dt`` 仅做校验）。"""
        if len(commands) != 2:
            raise ValueError("commands 必须是 2 个 Action")
        if not (0.0 < dt <= 1.0):  # pragma: no cover - 防御
            raise ValueError(f"非法 dt: {dt!r}")
        for dog in (0, 1):
            self._enqueue(dog, _as_action(commands[dog]))
        self._step_index += 1
        for dog in (0, 1):
            self._pop_due(dog)
        for dog in (0, 1):
            self._integrate_dog(dog)
        self._resolve_contacts()

    @property
    def dogs(self) -> tuple[DogState, ...]:
        """当前真实状态（每次返回新对象，外部修改不会影响后端）。"""
        s0, s1 = self._dogs_state
        return (
            DogState(
                id=0, pos=(s0.x, s0.y), heading=s0.heading,
                vel_body=(s0.vx, s0.vy), yaw_rate=s0.wz,
                mobility_ok=s0.mobility_ok, contact=s0.contact, joint_pos=s0.joint_pos,
            ),
            DogState(
                id=1, pos=(s1.x, s1.y), heading=s1.heading,
                vel_body=(s1.vx, s1.vy), yaw_rate=s1.wz,
                mobility_ok=s1.mobility_ok, contact=s1.contact, joint_pos=s1.joint_pos,
            ),
        )

    def contact_pairs(self) -> tuple[tuple[int, int], ...]:
        """本步接触的狗对（平面后端只有 (0,1) 一种可能）。"""
        return self._contacts


def create_backend(config: MatchConfig) -> DynamicsBackend:
    """按 ``config.backend`` 创建物理后端（DESIGN §11.5.2）。

    - ``"planar"`` → :class:`PlanarDynamics`
    - ``"mujoco"`` → 延迟 import ``lite3_arena.mujoco.backend.MuJoCoDynamics``；
      不可用时抛 ``RuntimeError("mujoco 不可用: ...")``，由 Web/CLI 负责降级提示。
    """
    backend = getattr(config, "backend", "planar")
    if backend == "planar":
        return PlanarDynamics(config)
    if backend == "mujoco":
        try:
            from lite3_arena.mujoco.backend import MuJoCoDynamics  # type: ignore
        except Exception as exc:  # ImportError / 依赖缺失 / 导入期错误
            raise RuntimeError(f"mujoco 不可用: {exc}") from exc
        try:
            return MuJoCoDynamics(config)
        except Exception as exc:
            raise RuntimeError(f"mujoco 不可用: {exc}") from exc
    raise ValueError(f"未知物理后端: {backend!r}（可选：planar / mujoco）")

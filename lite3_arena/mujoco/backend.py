"""MuJoCo 物理后端：:class:`DynamicsBackend` 契约实现（DESIGN §11.5.2）。

职责
----
* 构造 ``MuJoCoDynamics(config)``：按 ``config.arena`` 编译双狗场景（缓存的
  MjModel），创建 MjData / 两只狗各自的 IK-trot 步态控制器；
* ``reset(config, initial_poses, rng)``：按初始位姿写两只狗 freejoint 的 qpos
  （x, y, heading, 站高），清零速度/控制器状态；
* ``step(commands, dt)``：内部按 500 Hz（模型 dt=0.002）物理子步执行
  （``dt=0.01`` → 5 子步），每子步用机器人 profile 裁剪指令、跑控制器、
  下发 PD 力矩；子步结束更新 :class:`DogState` 与两狗接触标志；
* ``dogs`` / ``contact_pairs()`` / ``close()``；
* 不实现边界判负 / 计分 / 感知（那些属于 engine）。

优雅降级
--------
本模块顶层不 import mujoco 之外还做了 try/except：没有 mujoco 时
``import lite3_arena.mujoco.backend`` 仍然成功，只有构造 ``MuJoCoDynamics``
才抛 ``RuntimeError("mujoco 不可用: ...")``；``planar`` 后端完全不受影响。
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

try:  # 优雅降级：无 mujoco 时模块仍可 import
    import mujoco  # type: ignore

    HAVE_MUJOCO = True
    MUJOCO_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - 依赖运行环境
    mujoco = None  # type: ignore
    HAVE_MUJOCO = False
    MUJOCO_ERROR = f"{type(_exc).__name__}: {_exc}"

from ..core.types import Action, ArenaSpec, DogState, MatchConfig
from .controller import (
    NOMINAL_BASE_HEIGHT,
    NOMINAL_JOINT_Q,
    Q_NOMINAL_12,
    BaseState,
    GaitParams,
    TrotGaitController,
    quat_to_roll_pitch,
    quat_to_yaw,
)
from .scene import (
    DEFAULT_COLLISION_MODE,
    DEFAULT_TIMESTEP,
    DEFAULT_WALL_HEIGHT,
    DOG_PREFIXES,
    DogModelMap,
    build_two_dog_model,
    dog_model_maps,
    require_mujoco,
)

#: 摔倒判据：基座高度低于该值（m）或机体 z 轴与竖直方向夹角 > 60°...
#: （up_z < 0.4 ≈ 倾角 > 66°），并要求持续 FALL_HOLD_S 秒才判定（滤掉碰撞/冲击瞬态）
FALL_HEIGHT_M = 0.12
FALL_UP_Z = 0.4
FALL_HOLD_S = 0.15
#: 默认物理子步（500 Hz，与官方 MJX 训练/部署一致）
DEFAULT_PHYSICS_DT = 0.002

#: 指令能力包络（由 data/mujoco_calibration.json 实测标定；MuJoCo 步态控制器
#: 的实际可持续能力与平面模型 profile 不同，超出包络的指令会按比例收缩）
CAP_VX_FORWARD = 0.55
CAP_VX_BACKWARD = 0.35
CAP_VY = 0.18
CAP_WZ = 1.10
#: 指令速率限制（每个物理子步最多变化量 = 速率 × dt）
CMD_RATE_VX = 3.0      # m/s²
CMD_RATE_VY = 2.0      # m/s²
CMD_RATE_WZ = 5.0      # rad/s²
#: 姿态保护：机体 roll/pitch 超过 soft 阈值后线性衰减指令，超过 max 阈值指令清零
#: （让四腿站立姿态把机身拉回，避免在激进指令下侧翻）
CMD_TILT_SOFT = 0.25   # rad（≈14°）
CMD_TILT_MAX = 0.45    # rad（≈26°）


def _quat_to_mat(quat: Sequence[float]) -> np.ndarray:
    """四元数 (w,x,y,z) → 3×3 旋转矩阵。"""
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12 or not math.isfinite(n):
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class MuJoCoDynamics:
    """用 MuJoCo 真物理 + IK-trot 控制器实现的两狗动力学后端。"""

    def __init__(self, config: MatchConfig) -> None:
        mj = require_mujoco()  # 无 mujoco → 清晰 RuntimeError
        self.config: MatchConfig = config
        opts = dict(getattr(config, "backend_options", None) or {})
        self._opts = opts
        self.physics_dt = float(opts.get("physics_dt", DEFAULT_PHYSICS_DT))
        if not (0.0005 <= self.physics_dt <= 0.01):
            raise ValueError(f"backend_options.physics_dt 非法: {self.physics_dt}")
        self.wall_height = float(opts.get("wall_height", DEFAULT_WALL_HEIGHT))
        self.collision_mode = str(opts.get("collision_mode", DEFAULT_COLLISION_MODE))
        # 能力包络（可被 backend_options 覆盖；标定时放开以测真实上限）
        self.cap_vx_forward = float(opts.get("cap_vx_forward", CAP_VX_FORWARD))
        self.cap_vx_backward = float(opts.get("cap_vx_backward", CAP_VX_BACKWARD))
        self.cap_vy = float(opts.get("cap_vy", CAP_VY))
        self.cap_wz = float(opts.get("cap_wz", CAP_WZ))
        self.cmd_rate = np.array(
            [
                float(opts.get("cmd_rate_vx", CMD_RATE_VX)),
                float(opts.get("cmd_rate_vy", CMD_RATE_VY)),
                float(opts.get("cmd_rate_wz", CMD_RATE_WZ)),
            ],
            dtype=np.float64,
        )
        self.cmd_tilt_soft = float(opts.get("cmd_tilt_soft", CMD_TILT_SOFT))
        self.cmd_tilt_max = float(opts.get("cmd_tilt_max", CMD_TILT_MAX))
        self.fall_hold_s = float(opts.get("fall_hold_s", FALL_HOLD_S))
        gait_overrides = dict(opts.get("gait") or {})
        self._gait_params = GaitParams(**gait_overrides) if gait_overrides else GaitParams()
        self._settle_seconds = float(opts.get("settle_seconds", 0.4))

        self.model: Any = None
        self.data: Any = None
        self._maps: tuple[DogModelMap, DogModelMap] = (None, None)  # type: ignore[assignment]
        self._controllers: tuple[TrotGaitController, TrotGaitController] = (None, None)  # type: ignore[assignment]
        self._arena_key: tuple[Any, ...] | None = None
        self._geom_dog = np.full(0, -1, dtype=np.int8)
        self._dog_states: tuple[DogState, DogState] = (
            DogState(id=0, pos=(0.0, 0.0), heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0),
            DogState(id=1, pos=(0.0, 0.0), heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0),
        )
        self._contact_pairs: tuple[tuple[int, int], ...] = ()
        self._rng: Any = None
        self._sim_time = 0.0
        self._step_count = 0
        self._closed = False
        self._initialized = False
        # 指令限速/滤波状态（两只狗 × vx/vy/wz）
        self._cmd_limited = np.zeros((2, 3), dtype=np.float64)
        # 摔倒判据迟滞
        self._fall_timer = [0.0, 0.0]
        self._fallen = [False, False]
        self._last_state_update_time = 0.0
        self._joint_qpos_idx: list[np.ndarray] = [np.zeros(0, dtype=np.int32)] * 2
        self._joint_dof_idx: list[np.ndarray] = [np.zeros(0, dtype=np.int32)] * 2
        self._act_idx: list[np.ndarray] = [np.zeros(0, dtype=np.int32)] * 2
        self._task_mj = mj

        self._ensure_model(config.arena)

    # ------------------------------------------------------------------
    # 模型 / 场景
    # ------------------------------------------------------------------
    def _arena_key_of(self, arena: ArenaSpec) -> tuple[Any, ...]:
        return (
            arena.id,
            tuple((round(float(x), 9), round(float(y), 9)) for x, y in arena.polygon),
            self.wall_height,
            self.collision_mode,
            self.physics_dt,
        )

    def _ensure_model(self, arena: ArenaSpec) -> None:
        key = self._arena_key_of(arena)
        if self.model is not None and key == self._arena_key:
            return
        self.model = build_two_dog_model(
            arena,
            wall_height=self.wall_height,
            collision_mode=self.collision_mode,
            timestep=self.physics_dt,
        )
        self.model.opt.timestep = self.physics_dt
        self.data = mujoco.MjData(self.model)
        self._maps = dog_model_maps(self.model)
        self._arena_key = key
        # 预计算 geom → dog 索引（-1 表示地面/墙等非狗几何）
        geom_dog = np.full(int(self.model.ngeom), -1, dtype=np.int8)
        for dog, dm in enumerate(self._maps):
            for gid in dm.collision_geom_ids:
                geom_dog[gid] = dog
            # 视觉 geom 不参与接触，但一并映射便于调试
            for g in range(self.model.ngeom):
                nm = self.model.geom(g).name or ""
                if nm.startswith(dm.prefix):
                    geom_dog[g] = dog
        self._geom_dog = geom_dog
        self._joint_qpos_idx = [
            np.asarray(dm.joint_qpos_addr, dtype=np.int32) for dm in self._maps
        ]
        self._joint_dof_idx = [
            np.asarray(dm.joint_dof_addr, dtype=np.int32) for dm in self._maps
        ]
        self._act_idx = [np.asarray(dm.actuator_ids, dtype=np.int32) for dm in self._maps]
        self._controllers = (
            TrotGaitController(self._gait_params),
            TrotGaitController(self._gait_params),
        )

    # ------------------------------------------------------------------
    # DynamicsBackend 契约
    # ------------------------------------------------------------------
    def reset(
        self,
        config: MatchConfig,
        initial_poses: tuple[tuple[float, float, float], tuple[float, float, float]],
        rng: Any = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("MuJoCoDynamics 已 close()，不能再 reset")
        self.config = config
        self._rng = rng
        self._ensure_model(config.arena)
        self._gait_params = (
            GaitParams(**dict((config.backend_options or {}).get("gait") or {}))
            if (config.backend_options or {}).get("gait")
            else self._gait_params
        )
        data = self.data
        mujoco.mj_resetData(self.model, data)
        for dog, dm in enumerate(self._maps):
            x, y, heading = (float(v) for v in initial_poses[dog][:3])
            adr = dm.free_qpos_addr
            data.qpos[adr : adr + 7] = [
                x,
                y,
                NOMINAL_BASE_HEIGHT,
                math.cos(heading * 0.5),
                0.0,
                0.0,
                math.sin(heading * 0.5),
            ]
            for k, jadr in enumerate(dm.joint_qpos_addr):
                data.qpos[jadr] = Q_NOMINAL_12[k]
            data.qvel[dm.free_dof_addr : dm.free_dof_addr + 6] = 0.0
            data.ctrl[list(dm.actuator_ids)] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, data)
        for ctrl in self._controllers:
            ctrl.reset()
        self._sim_time = 0.0
        self._step_count = 0
        self._initialized = True
        self._contact_pairs = ()
        self._cmd_limited[:, :] = 0.0
        self._fall_timer = [0.0, 0.0]
        self._fallen = [False, False]
        self._last_state_update_time = 0.0
        # 可选预热：让足端接触稳定（默认 0，保证 reset 后位置精确等于 initial_poses）
        if self._settle_seconds > 0:
            n = max(1, int(round(self._settle_seconds / self.physics_dt)))
            for _ in range(n):
                self._physics_step((0.0, 0.0, 0.0))
        self._update_states()

    def step(self, commands: tuple[Action, Action], dt: float) -> None:
        if self._closed:
            raise RuntimeError("MuJoCoDynamics 已 close()，不能再 step")
        if not self._initialized:
            raise RuntimeError("MuJoCoDynamics 未 reset()，不能 step")
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"step() 的 dt 非法: {dt}")
        n_sub = max(1, int(round(dt / self.physics_dt)))
        sub_dt = dt / n_sub
        cmds = [self._clip_command(i, commands[i]) for i in range(2)]
        for _ in range(n_sub):
            for dog in range(2):
                self._apply_control(dog, cmds[dog], sub_dt)
            mujoco.mj_step(self.model, self.data)
            self._sim_time += self.physics_dt
        self._step_count += 1
        self._scan_contacts()
        self._update_states()

    @property
    def dogs(self) -> tuple[DogState, DogState]:
        return self._dog_states

    def contact_pairs(self) -> tuple[tuple[int, int], ...]:
        """本步发生接触的狗对（地面/墙/自身碰撞不计）。"""
        return self._contact_pairs

    def close(self) -> None:
        self._closed = True
        self._controllers = (None, None)  # type: ignore[assignment]
        self._dog_states = (
            DogState(id=0, pos=(0.0, 0.0), heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0),
            DogState(id=1, pos=(0.0, 0.0), heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0),
        )
        self._contact_pairs = ()

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------
    def _robot_limits(self, dog: int) -> tuple[float, float, float, float, float, float]:
        try:
            robot = self.config.agents[dog].robot
        except Exception:  # pragma: no cover - 配置异常兜底
            return (-0.6, 1.2, 0.5, 2.6, 0.5, 1.5)
        return (
            float(robot.vx_min),
            float(robot.vx_max),
            float(robot.vy_max),
            float(robot.wz_max),
            float(robot.vy_max),
            float(robot.wz_max),
        )

    def _clip_command(self, dog: int, action: Action) -> tuple[float, float, float]:
        """按 robot profile 裁剪，再按 MuJoCo 步态的"能力包络"等比例收缩。

        能力包络由标定实测（``data/mujoco_calibration.json``）：
        本控制器可持续 ``vx≈0.7 / vy≈0.2 / wz≈1.2``；组合指令按最长轴归一化，
        避免"高速+大横移+大转向"同时要求超出物理能力。
        """
        vx_min, vx_max, vy_max, wz_max, _, _ = self._robot_limits(dog)
        try:
            vx = float(action.vx)
            vy = float(action.vy)
            wz = float(action.wz)
        except Exception:  # pragma: no cover - 契约外输入兜底
            return (0.0, 0.0, 0.0)
        vx = 0.0 if not math.isfinite(vx) else vx
        vy = 0.0 if not math.isfinite(vy) else vy
        wz = 0.0 if not math.isfinite(wz) else wz
        vx = float(np.clip(vx, vx_min, vx_max))
        vy = float(np.clip(vy, -vy_max, vy_max))
        wz = float(np.clip(wz, -wz_max, wz_max))
        if self._fallen[dog]:
            return (0.0, 0.0, 0.0)
        # 能力包络：组合指令按最大归一化比例收缩
        vx_cap = self.cap_vx_forward if vx >= 0.0 else self.cap_vx_backward
        ratio = max(
            abs(vx) / max(vx_cap, 1e-6),
            abs(vy) / max(self.cap_vy, 1e-6),
            abs(wz) / max(self.cap_wz, 1e-6),
        )
        if ratio > 1.0:
            vx, vy, wz = vx / ratio, vy / ratio, wz / ratio
        return (vx, vy, wz)

    def _base_state(self, dog: int) -> BaseState:
        data = self.data
        dm = self._maps[dog]
        adr = dm.free_qpos_addr
        dof = dm.free_dof_addr
        quat = (
            float(data.qpos[adr + 3]),
            float(data.qpos[adr + 4]),
            float(data.qpos[adr + 5]),
            float(data.qpos[adr + 6]),
        )
        rot = _quat_to_mat(quat)
        v_world = np.asarray(data.qvel[dof : dof + 3], dtype=np.float64)
        w_body = np.asarray(data.qvel[dof + 3 : dof + 6], dtype=np.float64)
        v_body = rot.T @ v_world
        w_world = rot @ w_body
        return BaseState(
            base_z=float(data.qpos[adr + 2]),
            quat=quat,
            vel_body=(float(v_body[0]), float(v_body[1])),
            yaw_rate=float(w_world[2]),
            roll_rate=float(w_body[0]),
            pitch_rate=float(w_body[1]),
        )

    def _apply_control(
        self, dog: int, command: tuple[float, float, float], sub_dt: float | None = None
    ) -> None:
        ctrl: TrotGaitController = self._controllers[dog]
        dt_cmd = float(sub_dt if sub_dt is not None else self.physics_dt)
        # 指令速率限制（策略 50 Hz 的阶跃指令 → 平滑给到步态控制器；模拟执行器爬升）
        target = np.asarray(command, dtype=np.float64)
        cur = self._cmd_limited[dog]
        max_step = self.cmd_rate * dt_cmd
        delta = np.clip(target - cur, -max_step, max_step)
        cur += delta
        self._cmd_limited[dog] = cur
        command = (float(cur[0]), float(cur[1]), float(cur[2]))
        state = self._base_state(dog)
        # 姿态保护：倾斜越大，指令越保守；接近侧翻阈值时指令清零（四腿站立恢复）
        tilt = max(abs(state.roll), abs(state.pitch))
        if tilt > self.cmd_tilt_soft:
            span = max(self.cmd_tilt_max - self.cmd_tilt_soft, 1e-6)
            scale = max(0.0, (self.cmd_tilt_max - tilt) / span)
            command = (command[0] * scale, command[1] * scale, command[2] * scale)
            # 指令滤波状态也一起收缩，避免恢复后瞬间跳回大指令
            self._cmd_limited[dog] *= scale
        q_des = ctrl.update(dt_cmd, command, state)
        jqi = self._joint_qpos_idx[dog]
        jdi = self._joint_dof_idx[dog]
        q = np.asarray(self.data.qpos[jqi], dtype=np.float64)
        qd = np.asarray(self.data.qvel[jdi], dtype=np.float64)
        tau = ctrl.torques(q_des, q, qd)
        self.data.ctrl[self._act_idx[dog]] = tau

    def _physics_step(self, command: tuple[float, float, float]) -> None:
        for dog in range(2):
            cmd = command if dog == 0 else (0.0, 0.0, 0.0)
            self._apply_control(dog, cmd)
        mujoco.mj_step(self.model, self.data)
        self._sim_time += self.physics_dt

    def _scan_contacts(self) -> None:
        data = self.data
        pairs: set[tuple[int, int]] = set()
        geom_dog = self._geom_dog
        for i in range(data.ncon):
            con = data.contact[i]
            d1 = int(geom_dog[int(con.geom1)])
            d2 = int(geom_dog[int(con.geom2)])
            if d1 >= 0 and d2 >= 0 and d1 != d2:
                pairs.add((min(d1, d2), max(d1, d2)))
        self._contact_pairs = tuple(sorted(pairs))

    def _update_states(self) -> None:
        data = self.data
        states: list[DogState] = []
        contact = set()
        elapsed = max(0.0, self._sim_time - self._last_state_update_time)
        self._last_state_update_time = self._sim_time
        for pair in self._contact_pairs:
            contact.update(pair)
        for dog, dm in enumerate(self._maps):
            adr = dm.free_qpos_addr
            quat = (
                float(data.qpos[adr + 3]),
                float(data.qpos[adr + 4]),
                float(data.qpos[adr + 5]),
                float(data.qpos[adr + 6]),
            )
            rot = _quat_to_mat(quat)
            v_world = np.asarray(data.qvel[dm.free_dof_addr : dm.free_dof_addr + 3],
                                 dtype=np.float64)
            v_body = rot.T @ v_world
            w_world = rot @ np.asarray(
                data.qvel[dm.free_dof_addr + 3 : dm.free_dof_addr + 6], dtype=np.float64
            )
            base_z = float(data.qpos[adr + 2])
            up_z = float(rot[2, 2])
            finite = bool(np.all(np.isfinite(data.qpos))) and math.isfinite(v_body[0]) \
                and math.isfinite(v_body[1]) and math.isfinite(base_z)
            raw_fallen = bool(
                (not finite) or base_z < FALL_HEIGHT_M or up_z < FALL_UP_Z
            )
            if raw_fallen:
                self._fall_timer[dog] += elapsed
            else:
                self._fall_timer[dog] = 0.0
            if self._fall_timer[dog] >= self.fall_hold_s:
                self._fallen[dog] = True
            mobility = bool(finite and not self._fallen[dog])
            joint_pos = tuple(
                float(data.qpos[j]) for j in dm.joint_qpos_addr
            )
            states.append(
                DogState(
                    id=dog,
                    pos=(float(data.qpos[adr]), float(data.qpos[adr + 1])),
                    heading=float(quat_to_yaw(quat)),
                    vel_body=(float(v_body[0]), float(v_body[1])),
                    yaw_rate=float(w_world[2]),
                    mobility_ok=mobility,
                    contact=dog in contact,
                    joint_pos=joint_pos,
                    base_z=base_z,
                    base_quat=quat,
                )
            )
        self._dog_states = (states[0], states[1])

    # ------------------------------------------------------------------
    # 便捷属性（测试 / 标定 / 渲染用）
    # ------------------------------------------------------------------
    @property
    def sim_time(self) -> float:
        return self._sim_time

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def dog_maps(self) -> tuple[DogModelMap, DogModelMap]:
        return self._maps

    @property
    def controllers(self) -> tuple[TrotGaitController, TrotGaitController]:
        return self._controllers

    @property
    def initialized(self) -> bool:
        return self._initialized

    def base_states(self) -> tuple[BaseState, BaseState]:
        """两狗当前 IMU/机体反馈（调试用）。"""
        return (self._base_state(0), self._base_state(1))

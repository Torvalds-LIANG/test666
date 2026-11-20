"""基于运动学 IK 的 Lite3 trot 步态控制器（P0）。

设计
----
* **关节空间 PD 力矩**：官方 MJCF 只有 12 个 ``motor``（力矩控制），所以底层是
  ``tau = kp*(q_des - q) - kd*qd``，按 Game1 已验证增益 ``kp=[35,45,60]``、
  ``kd=[1,1.5,2]``、峰值力矩 ``[24,24,36] N·m``（每腿 HipX/HipY/Knee 各一份，
  关节顺序 FL/FR/HL/HR × HipX/HipY/Knee，与 MJCF / SDK 完全一致）。
* **足端轨迹 + 逆运动学**：给定机体系速度指令 ``(vx, vy, wz)``，在对角步态
  （trot）的支撑相让足端在机体系以 ``(-vx + wz*y, -vy - wz*x)`` 速度后移，
  摆动相抬腿摆回；再用 2 连杆 IK（大腿 0.20 m、小腿 0.21012 m）把足端目标
  换算成 HipX/HipY/Knee 关节角。
* **姿态/高度稳定**：用基座 quaternion 求 roll/pitch，用 IMU 角速度做阻尼，
  按足端位置差动调整四条腿的虚拟腿长（"腿长 PD"），从而把机身拉平。
* **速度闭环**：指令与 MuJoCo 实测机体速度之差做 P 修正（``kvx/kvy/kwz``），
  再进足端轨迹 → 提高速度跟踪精度。
* **急停/零指令**：零指令时停止相位推进，足端目标指数收敛到四腿站立位，
  形成稳定的四脚支撑（不是简单冻结摆动腿）。
* **安全**：所有输入/输出 ``nan_to_num`` + 关节限位 + 力矩限幅 + 足端行程
  限幅，保证 5000+ 步不产生 NaN。

能力边界（由标定实测，见 ``data/mujoco_calibration.json`` 与
``docs/MuJoCo标定与3D说明.md``）：原地横移（vy）依赖 HipX 外摆，行程有限；
急停距离明显大于平面模型（有真实惯性）；高 ``vx`` 受步幅/支撑相限制。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 几何常量（从官方 Lite3 MJCF 推导，勿随意改动）
# ---------------------------------------------------------------------------

THIGH_LENGTH = 0.20           # HipY 关节 → Knee 关节（沿 body -z）
SHANK_LENGTH = 0.21012        # Knee 关节 → 足端球心
FOOT_RADIUS = 0.022           # 足端碰撞球半径
HIP_LATERAL_OFFSET = 0.09735  # HipX 轴 → HipY 轴的侧向偏移（左右对称）
LEG_HIP_X = 0.1745            # 髋关节相对机身中心的 x
LEG_HIP_Y = 0.062             # 髋关节相对机身中心的 y（左 + / 右 -）
#: 足端相对髋关节原点的名义侧向偏移（IK 坐标里的 dy，左 + / 右 -），qx=0 时
LEG_FOOT_Y_LOCAL = HIP_LATERAL_OFFSET
#: 足端相对机身中心的侧向位置（速度/姿态力矩臂用），左 + / 右 -
LEG_FOOT_Y_ABS = LEG_HIP_Y + HIP_LATERAL_OFFSET

LEG_NAMES: tuple[str, str, str, str] = ("FL", "FR", "HL", "HR")
#: trot 相位：对角腿同相（FL+HR 一组，FR+HL 一组，相差半个周期）
LEG_PHASE_OFFSETS: tuple[float, float, float, float] = (0.0, 0.5, 0.5, 0.0)
LEG_SIDES: tuple[int, int, int, int] = (1, -1, 1, -1)
LEG_HIP_XY: tuple[tuple[float, float], ...] = (
    (LEG_HIP_X, LEG_HIP_Y),
    (LEG_HIP_X, -LEG_HIP_Y),
    (-LEG_HIP_X, LEG_HIP_Y),
    (-LEG_HIP_X, -LEG_HIP_Y),
)

#: 标称站立关节角（HipX, HipY, Knee）——官方 sim_lite3.py 标定值
NOMINAL_JOINT_Q: tuple[float, float, float] = (0.0, -0.80, 1.40)
#: 12 维标称关节角，顺序 FL/FR/HL/HR × HipX/HipY/Knee
Q_NOMINAL_12: np.ndarray = np.array(NOMINAL_JOINT_Q * 4, dtype=np.float64)

#: PD 增益 / 峰值力矩（Game1 lite3_env.py 已验证值，每腿一套）
JOINT_KP: np.ndarray = np.array([35.0, 45.0, 60.0] * 4, dtype=np.float64)
JOINT_KD: np.ndarray = np.array([1.0, 1.5, 2.0] * 4, dtype=np.float64)
TAU_PEAK: np.ndarray = np.array([24.0, 24.0, 36.0] * 4, dtype=np.float64)

#: 关节限位（官方 MJCF；HipY 为 -2.67~0.314，Knee 为 0.524~2.792）
JOINT_LO = np.array([-0.523, -2.67, 0.524] * 4, dtype=np.float64)
JOINT_HI = np.array([0.523, 0.314, 2.792] * 4, dtype=np.float64)


def _nominal_foot_drop() -> float:
    """标称姿态下足端球心相对髋关节原点的 z 向下距离（m）。"""
    _xs, _py, pz = leg_forward_kinematics(0.0, NOMINAL_JOINT_Q[1], NOMINAL_JOINT_Q[2],
                                          HIP_LATERAL_OFFSET)
    return -float(pz)


# ---------------------------------------------------------------------------
# 运动学：2 连杆 + HipX 外摆
# ---------------------------------------------------------------------------


def leg_forward_kinematics(
    qx: float, q_hip: float, q_knee: float, lateral_offset: float
) -> tuple[float, float, float]:
    """正运动学：关节角 → 足端球心相对髋关节原点的 (x, y, z)，机体系。"""
    xs = THIGH_LENGTH * math.sin(q_hip) + SHANK_LENGTH * math.sin(q_hip + q_knee)
    zs = -THIGH_LENGTH * math.cos(q_hip) - SHANK_LENGTH * math.cos(q_hip + q_knee)
    c, s = math.cos(qx), math.sin(qx)
    py = lateral_offset * c + zs * s
    pz = -lateral_offset * s + zs * c
    return xs, py, pz


def leg_inverse_kinematics(
    px: float,
    py: float,
    pz: float,
    lateral_offset: float,
    *,
    clamp: bool = True,
) -> tuple[float, float, float]:
    """逆运动学：机体系足端球心目标（相对髋关节原点）→ (HipX, HipY, Knee)。

    ``lateral_offset`` 为左右腿的 HipX→HipY 侧向偏移（左 +，右 -）。
    超出工作空间时自动收缩到可达边界（``clamp=True``）。
    """
    px = float(px)
    py = float(py)
    pz = float(pz)
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
        px, py, pz = 0.0, float(lateral_offset), -NOMINAL_FOOT_DROP
    lo = abs(THIGH_LENGTH - SHANK_LENGTH) + 0.02
    hi = THIGH_LENGTH + SHANK_LENGTH - 0.004

    # 1) y-z 平面：先求 HipX 外摆角与腿平面内的 zs
    dy = float(lateral_offset)
    r_yz = math.hypot(py, pz)
    r_yz = min(max(r_yz, abs(dy) + 1e-3), hi)
    zs = -math.sqrt(max(r_yz * r_yz - dy * dy, 1e-8))
    qx = math.atan2(zs, dy) - math.atan2(pz, py)

    # 2) 腿平面内 2 连杆 IK（目标 (px, zs) 相对 HipY 关节）
    r = math.hypot(px, zs)
    if clamp:
        r = min(max(r, lo), hi)
        if r > 1e-9:
            scale = r / math.hypot(px, zs)
            px, zs = px * scale, zs * scale
    cos_knee = (r * r - THIGH_LENGTH**2 - SHANK_LENGTH**2) / (
        2.0 * THIGH_LENGTH * SHANK_LENGTH
    )
    cos_knee = min(max(cos_knee, -1.0), 1.0)
    q_knee = math.acos(cos_knee)          # 膝盖角恒为正（模型限位 0.524~2.792）
    phi = math.atan2(px, -zs)             # 目标相对 -z 轴的偏角
    q_hip = phi - math.atan2(
        SHANK_LENGTH * math.sin(q_knee), THIGH_LENGTH + SHANK_LENGTH * math.cos(q_knee)
    )
    return qx, q_hip, q_knee


#: 标称姿态下足端球心相对髋关节的下沉量（m）；由官方 MJCF 几何推导
NOMINAL_FOOT_DROP: float = _nominal_foot_drop()               # ≈0.31268 m
#: 标称姿态下足端球心的 x（相对髋关节，机体系；标称 HipY/Knee 对应 -0.0248 m）
NOMINAL_FOOT_X: float = leg_forward_kinematics(
    0.0, NOMINAL_JOINT_Q[1], NOMINAL_JOINT_Q[2], HIP_LATERAL_OFFSET
)[0]
#: 标称站立时 freejoint 基座高度（足端球心 + 球半径），m
NOMINAL_BASE_HEIGHT: float = NOMINAL_FOOT_DROP + FOOT_RADIUS  # ≈0.33468 m


# ---------------------------------------------------------------------------
# 姿态工具
# ---------------------------------------------------------------------------


def quat_to_roll_pitch(quat: Sequence[float]) -> tuple[float, float]:
    """MuJoCo 四元数 (w, x, y, z) → (roll, pitch)（ZYX 小角度约定）。"""
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9 or not math.isfinite(n):
        return 0.0, 0.0
    w, x, y, z = w / n, x / n, y / n, z / n
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(min(max(2.0 * (w * y - z * x), -1.0), 1.0))
    return roll, pitch


def quat_to_yaw(quat: Sequence[float]) -> float:
    """MuJoCo 四元数 (w, x, y, z) → 偏航角（绕 +z，逆时针为正）。"""
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-9 or not math.isfinite(n):
        return 0.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


# ---------------------------------------------------------------------------
# 控制器参数 / 状态
# ---------------------------------------------------------------------------


@dataclass
class GaitParams:
    """trot 步态与反馈参数（可按场地/需求覆盖）。"""

    gait_hz: float = 2.0           # 步频（Hz）
    duty: float = 0.60             # 支撑相占空比（>0.5 保证有全支撑窗口）
    lift_height: float = 0.06      # 摆动相抬腿高度（m）
    stand_height: float = NOMINAL_FOOT_DROP  # 站立时足端球心相对髋关节的下沉量（m）
    foot_spread: float = 0.05      # 站立/行走时足端相对标称位置的额外外扩量（m，提高侧向稳定性）
    # 速度闭环（指令 → 足端速度）：实测调参值（见 docs/MuJoCo标定与3D说明.md）
    kvx: float = 0.5
    kvy: float = 0.5
    kwz: float = 1.5
    # 足端行程限幅
    max_stride_x: float = 0.34     # 前后总行程上限（m）
    max_stride_y: float = 0.24     # 左右总行程上限（m）
    max_yaw_travel: float = 0.50   # 单支撑相偏航弧长上限（rad）
    # 高度/姿态稳定：默认开启"轻度腿长差动"姿态反馈（roll/pitch 各自 P + D），
    # 实测可显著减少"持续前进 + 航向微调"场景下的俯仰漂移导致的摔倒；
    # 高度环 kh 默认关闭（平地固定腿长更稳）。
    kh: float = 0.0                # 高度反馈增益（腿长 PD）
    k_roll: float = 0.30
    k_pitch: float = 0.30
    kd_roll: float = 0.03
    kd_pitch: float = 0.03
    max_foot_dz: float = 0.09      # 姿态/高度修正的足端 dz 上限（m）
    # 目标平滑时间常数（s）
    target_tau_walk: float = 0.02
    target_tau_stand: float = 0.10
    # 启停
    start_speed: float = 0.05      # 指令活动度超过该值进入行走
    stop_speed: float = 0.03       # 低于该值并持续 stop_hold 后进入站立
    stop_hold: float = 0.12        # s
    start_ramp: float = 0.12       # 起步足端速度斜坡时间（s），避免静止→满步幅的冲击
    # 指令饱和（backend 会按 RobotProfile 再裁一次）
    vx_limit: float = 1.2
    vy_limit: float = 0.5
    wz_limit: float = 2.0
    # PD 增益缩放（相对 Game1 已验证值 kp=[35,45,60]/kd=[1,1.5,2]）
    #   手工 IK 步态需要更硬的关节位置跟踪（Game1 是 RL 策略在小幅动作空间内）；
    #   力矩峰值仍按 Game1 的硬件限幅 [24,24,36] N·m 截断，见 pd_torque()。
    kp_scale: float = 2.0
    kd_scale: float = 1.0
    # 额外阻尼（rad/s 换算用不到，留作域随机化接口）
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class BaseState:
    """控制器需要的 IMU/里程计反馈（由 backend 从 MuJoCo 状态构造）。"""

    base_z: float = NOMINAL_BASE_HEIGHT
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    vel_body: tuple[float, float] = (0.0, 0.0)   # 实测机体速度 (vx, vy)
    yaw_rate: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0

    @property
    def roll(self) -> float:
        return quat_to_roll_pitch(self.quat)[0]

    @property
    def pitch(self) -> float:
        return quat_to_roll_pitch(self.quat)[1]

    @property
    def yaw(self) -> float:
        return quat_to_yaw(self.quat)


def pd_torque(
    q_target: np.ndarray,
    q: np.ndarray,
    qd: np.ndarray,
    *,
    kp: np.ndarray = JOINT_KP,
    kd: np.ndarray = JOINT_KD,
    tau_peak: np.ndarray = TAU_PEAK,
) -> np.ndarray:
    """关节空间 PD 力矩（含 NaN 防护与峰值限幅）。"""
    q_target = np.nan_to_num(np.asarray(q_target, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    q = np.nan_to_num(np.asarray(q, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    qd = np.nan_to_num(np.asarray(qd, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    tau = kp * (q_target - q) - kd * qd
    return np.clip(np.nan_to_num(tau, nan=0.0), -tau_peak, tau_peak)


# ---------------------------------------------------------------------------
# trot 步态控制器
# ---------------------------------------------------------------------------


class TrotGaitController:
    """基于 IK 的 trot 步态控制器（跟踪 ``(vx, vy, wz)`` 机体速度指令）。

    典型用法（后端每 2 ms 调用一次）::

        ctrl = TrotGaitController()
        q_des = ctrl.update(dt, (vx_cmd, vy_cmd, wz_cmd), state)
        tau = pd_torque(q_des, q_meas, qd_meas)
    """

    def __init__(self, params: GaitParams | None = None) -> None:
        self.params = params or GaitParams()
        self.phase = 0.0
        self.walking = False
        self._stop_timer = 0.0
        self._start_ramp_t = 0.0
        self._foot_target = self._nominal_feet()
        self._lo = self._nominal_feet()          # 摆动起点
        self._swing_to = self._nominal_feet()    # 摆动落点
        self._swing_v0 = np.zeros(4, dtype=np.float64)  # 摆动起点机体系足速 x
        self._swing_v1 = np.zeros(4, dtype=np.float64)  # 摆动终点机体系足速 x（与支撑相衔接）
        self._swing_u = np.zeros(4, dtype=np.float64)
        self._prev_stance = np.ones(4, dtype=bool)
        self._last_command = np.zeros(3, dtype=np.float64)
        self._t = 0.0

    # -- 初始化 ---------------------------------------------------------
    def reset(self) -> None:
        self.phase = 0.0
        self.walking = False
        self._stop_timer = 0.0
        self._start_ramp_t = 0.0
        self._foot_target = self._nominal_feet()
        self._lo = self._nominal_feet()
        self._swing_to = self._nominal_feet()
        self._swing_v0 = np.zeros(4, dtype=np.float64)
        self._swing_v1 = np.zeros(4, dtype=np.float64)
        self._swing_u = np.zeros(4, dtype=np.float64)
        self._prev_stance = np.ones(4, dtype=bool)
        self._last_command = np.zeros(3, dtype=np.float64)
        self._t = 0.0

    def _nominal_feet(self) -> np.ndarray:
        """4 足名义目标 (4,3)：机体系、相对各自髋关节原点。"""
        feet = np.zeros((4, 3), dtype=np.float64)
        for i in range(4):
            feet[i, 0] = NOMINAL_FOOT_X          # 与官方标称关节角 (0,-0.8,1.4) 的 FK 一致
            feet[i, 1] = LEG_SIDES[i] * (LEG_FOOT_Y_LOCAL + self.params.foot_spread)
            feet[i, 2] = -self.params.stand_height
        return feet

    # -- 主循环 ---------------------------------------------------------
    def update(
        self,
        dt: float,
        command: Sequence[float],
        state: BaseState | None = None,
    ) -> np.ndarray:
        """推进一步，返回 12 维目标关节角（顺序 FL/FR/HL/HR × HipX/HipY/Knee）。

        ``command`` = ``(vx, vy, wz)``（机体系，m/s、rad/s）。
        ``dt`` 为控制周期（后端 500 Hz 时 = 0.002）。
        """
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            dt = 0.002
        state = state or BaseState()
        p = self.params

        cmd = np.nan_to_num(np.asarray(command, dtype=np.float64), nan=0.0, posinf=0.0,
                            neginf=0.0)[:3]
        if cmd.shape[0] < 3:  # pragma: no cover - 调用方错误
            cmd = np.zeros(3)
        cmd[0] = float(np.clip(cmd[0], -p.vx_limit, p.vx_limit))
        cmd[1] = float(np.clip(cmd[1], -p.vy_limit, p.vy_limit))
        cmd[2] = float(np.clip(cmd[2], -p.wz_limit, p.wz_limit))
        self._last_command = cmd
        self._t += dt

        # ---- 行走 / 站立模式判定（带滞回 + 保持时间） ----
        activity = math.hypot(float(cmd[0]), float(cmd[1])) + 0.25 * abs(float(cmd[2]))
        if not self.walking:
            if activity > p.start_speed:
                self.walking = True
                self._stop_timer = 0.0
                self._start_ramp_t = 0.0
                self._prev_stance[:] = True   # 站立起步：四腿先视为支撑
                self._swing_u[:] = 0.0
                self._lo[:, :] = self._foot_target
                self._swing_to[:, :] = self._foot_target
                self._swing_v0[:] = 0.0
                self._swing_v1[:] = 0.0
        else:
            if activity < p.stop_speed:
                self._stop_timer += dt
                if self._stop_timer >= p.stop_hold:
                    self.walking = False
                    self.phase = 0.0
                    self._prev_stance[:] = True
            else:
                self._stop_timer = 0.0

        # ---- 相位推进 ----
        if self.walking:
            self.phase = (self.phase + p.gait_hz * dt) % 1.0
        else:
            self.phase = 0.0

        # ---- 反馈（测量值来自 MuJoCo 真值，控制器内部使用） ----
        roll, pitch = quat_to_roll_pitch(state.quat)
        roll = _safe_angle(roll)
        pitch = _safe_angle(pitch)
        base_z = float(state.base_z) if math.isfinite(state.base_z) else NOMINAL_BASE_HEIGHT
        vel_x, vel_y = state.vel_body
        vel_x = float(vel_x) if math.isfinite(vel_x) else 0.0
        vel_y = float(vel_y) if math.isfinite(vel_y) else 0.0
        yaw_rate = float(state.yaw_rate) if math.isfinite(state.yaw_rate) else 0.0

        # 速度闭环：指令与实测速度的 P 修正
        vx_eff = cmd[0] + p.kvx * (cmd[0] - vel_x)
        vy_eff = cmd[1] + p.kvy * (cmd[1] - vel_y)
        wz_eff = cmd[2] + p.kwz * (cmd[2] - yaw_rate)
        vx_eff = float(np.clip(vx_eff, -p.vx_limit * 1.6, p.vx_limit * 1.6))
        vy_eff = float(np.clip(vy_eff, -p.vy_limit * 1.6, p.vy_limit * 1.6))
        wz_eff = float(np.clip(wz_eff, -p.wz_limit * 1.6, p.wz_limit * 1.6))

        # ---- 高度 / 姿态修正（虚拟腿长差动） ----
        base_target = p.stand_height + FOOT_RADIUS
        dz_height = -p.kh * (base_target - base_z)
        roll_coef = p.k_roll * roll + p.kd_roll * float(state.roll_rate)
        pitch_coef = p.k_pitch * pitch + p.kd_pitch * float(state.pitch_rate)
        dz = np.zeros(4, dtype=np.float64)
        for i in range(4):
            fx_abs = LEG_HIP_X * (1.0 if i < 2 else -1.0)
            fy_abs = LEG_FOOT_Y_ABS * LEG_SIDES[i]
            d = dz_height + roll_coef * fy_abs - pitch_coef * fx_abs
            dz[i] = float(np.clip(d, -p.max_foot_dz, p.max_foot_dz))

        # ---- 足端目标（触地点参考：支撑相在机体系积分后退，摆动相摆向下一落点） ----
        nominal = self._nominal_feet()
        if self.walking:
            stance_time = p.duty / p.gait_hz
            swing_time = max(1e-4, (1.0 - p.duty) / p.gait_hz)
            self._start_ramp_t = min(p.start_ramp, self._start_ramp_t + dt)
            v_ramp = (self._start_ramp_t / p.start_ramp) if p.start_ramp > 1e-6 else 1.0
            half_x = 0.5 * p.max_stride_x
            half_y = 0.5 * p.max_stride_y
            feet = self._foot_target
            for i in range(4):
                # 偏航耦合/速度映射用"机身中心参考"的足端名义位置
                fx = LEG_HIP_X * (1.0 if i < 2 else -1.0)
                fy = (LEG_FOOT_Y_ABS + p.foot_spread) * LEG_SIDES[i]
                vx_foot = (-vx_eff + wz_eff * fy) * v_ramp
                vy_foot = (-vy_eff - wz_eff * fx) * v_ramp
                nominal_y = LEG_SIDES[i] * (LEG_FOOT_Y_LOCAL + p.foot_spread)
                leg_phase = (self.phase + LEG_PHASE_OFFSETS[i]) % 1.0
                stance = leg_phase < p.duty
                if stance:
                    if not self._prev_stance[i]:
                        # 触地：从摆动终点接续，保证位置连续
                        feet[i, 0] = self._swing_to[i, 0]
                        feet[i, 1] = self._swing_to[i, 1]
                    else:
                        feet[i, 0] += vx_foot * dt
                        feet[i, 1] += vy_foot * dt
                    feet[i, 0] = float(np.clip(feet[i, 0], NOMINAL_FOOT_X - half_x,
                                               NOMINAL_FOOT_X + half_x))
                    feet[i, 1] = float(np.clip(feet[i, 1], nominal_y - half_y,
                                               nominal_y + half_y))
                    feet[i, 2] = -p.stand_height + dz[i]
                else:
                    if self._prev_stance[i]:
                        # 离地：记录起点/起点速度 + Raibert 式落点（名义点 + 半个支撑相行程）
                        self._lo[i, :] = feet[i, :]
                        self._swing_v0[i] = -vx_eff * v_ramp
                        self._swing_v1[i] = -vx_eff * v_ramp
                        self._swing_to[i, 0] = float(
                            np.clip(NOMINAL_FOOT_X + 0.5 * stance_time * vx_eff * v_ramp,
                                    NOMINAL_FOOT_X - half_x, NOMINAL_FOOT_X + half_x)
                        )
                        self._swing_to[i, 1] = float(
                            np.clip(nominal_y + 0.5 * stance_time * vy_eff * v_ramp,
                                    nominal_y - half_y, nominal_y + half_y)
                        )
                        self._swing_u[i] = 0.0
                    self._swing_u[i] = min(1.0, self._swing_u[i] + dt / swing_time)
                    u = float(self._swing_u[i])
                    u2, u3 = u * u, u * u * u
                    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
                    h10 = u3 - 2.0 * u2 + u
                    h01 = -2.0 * u3 + 3.0 * u2
                    h11 = u3 - u2
                    # Hermite：xy 位置/速度在离地/触地两端连续（触地足速≈支撑相速度）
                    feet[i, 0] = (h00 * self._lo[i, 0] + h10 * swing_time * self._swing_v0[i]
                                  + h01 * self._swing_to[i, 0]
                                  + h11 * swing_time * self._swing_v1[i])
                    feet[i, 1] = (h00 * self._lo[i, 1]
                                  + h01 * self._swing_to[i, 1])
                    feet[i, 2] = -p.stand_height + dz[i] + p.lift_height * math.sin(math.pi * u) ** 2
                self._prev_stance[i] = stance
        else:
            # 站立：足端目标收敛到四腿支撑位（含高度/姿态修正）
            target = self._nominal_feet()
            for i in range(4):
                target[i, 2] = -p.stand_height + dz[i]
            alpha = 1.0 - math.exp(-dt / max(p.target_tau_stand, 1e-4))
            self._foot_target = self._foot_target + alpha * (target - self._foot_target)
        self._foot_target = np.nan_to_num(self._foot_target, nan=0.0)
        return self.foot_targets_to_joints(self._foot_target)

    @property
    def kp(self) -> np.ndarray:
        return JOINT_KP * float(self.params.kp_scale)

    @property
    def kd(self) -> np.ndarray:
        return JOINT_KD * float(self.params.kd_scale)

    def torques(self, q_target: np.ndarray, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        """按本控制器的 PD 增益算力矩（峰值仍为 TAU_PEAK）。"""
        return pd_torque(q_target, q, qd, kp=self.kp, kd=self.kd)

    # -- 下游换算 -------------------------------------------------------
    @staticmethod
    def foot_targets_to_joints(feet: np.ndarray) -> np.ndarray:
        """(4,3) 足端目标（相对髋关节，机体系）→ 12 维关节目标角。"""
        q = np.zeros(12, dtype=np.float64)
        for i in range(4):
            qx, q_hip, q_knee = leg_inverse_kinematics(
                float(feet[i, 0]), float(feet[i, 1]), float(feet[i, 2]),
                LEG_SIDES[i] * HIP_LATERAL_OFFSET,
            )
            q[3 * i] = qx
            q[3 * i + 1] = q_hip
            q[3 * i + 2] = q_knee
        return np.clip(q, JOINT_LO, JOINT_HI)

    # -- 供调试/标定/可视化 --------------------------------------------
    @property
    def foot_targets(self) -> np.ndarray:
        """当前平滑后的足端目标 (4,3)，机体系，相对髋关节。"""
        return self._foot_target.copy()

    @property
    def last_command(self) -> np.ndarray:
        return self._last_command.copy()

    def set_params(self, **kwargs: Any) -> None:
        """更新控制器参数（不改状态）。"""
        self.params = replace(self.params, **kwargs)


def _safe_angle(a: float) -> float:
    return float(np.clip(np.nan_to_num(a, nan=0.0), -math.pi, math.pi))


def make_controller(**params: Any) -> TrotGaitController:
    """便捷工厂：``make_controller(gait_hz=2.2, duty=0.62)``。"""
    return TrotGaitController(GaitParams(**params) if params else None)

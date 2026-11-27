"""经典 PID 追踪：用 PID 控制朝向与距离追踪对手（稳健的对照基线）。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_guard,
    contact_guard,
    endgame_intent,
    fresh_opponent,
    search_action,
    unit,
)


@register_strategy
class PidChaser(BuiltinStrategy):
    """经典 PID 追踪：双通道（距离 + 朝向）PID，最"教科书"的稳健基线。

    - 距离环：误差 = 当前距离 - target_distance，PID 输出期望前进速度
      （为负则倒车拉开距离），带积分抗饱和与微分阻尼；
    - 朝向环：误差 = 对手方位角（机体系），PID 输出偏航角速度，
      机头始终咬住对手；
    - 朝向误差大时按 cos(误差) 衰减前进速度（先转再冲，避免横着蹭过去）；
    - 边界净空不足时优先回场，并让积分项快速衰减（防积分饱和）。
    对照实验时它是"正常能力"的参照：噪声/延迟下仍稳定，但不会用计谋。
    """

    id = "pid_chaser"
    name = "陪练14"
    description = "双通道 PID 控制朝向与距离追踪对手；稳健、无计谋的经典对照基线。"
    tags = ("baseline", "control", "chaser", "builtin")
    _SALT = 0x91D0_C4A5

    params_schema = (
        ParamSpec("target_distance", "追踪距离(m)", "float", 1.10, 0.55, 2.00, 0.05,
                  description="距离环的目标间距"),
        ParamSpec("kp_v", "距离环 Kp", "float", 0.90, 0.10, 2.00, 0.05,
                  description="距离误差 → 前进速度 的比例增益"),
        ParamSpec("ki_v", "距离环 Ki", "float", 0.15, 0.00, 1.00, 0.01,
                  description="距离环积分增益（消除稳态误差）"),
        ParamSpec("kd_v", "距离环 Kd", "float", 0.05, 0.00, 0.50, 0.01,
                  description="距离环微分增益（抑制过冲）"),
        ParamSpec("kp_w", "朝向环 Kp", "float", 2.20, 0.50, 4.00, 0.10,
                  description="方位误差 → 偏航角速度 的比例增益"),
        ParamSpec("ki_w", "朝向环 Ki", "float", 0.20, 0.00, 1.00, 0.02,
                  description="朝向环积分增益"),
        ParamSpec("kd_w", "朝向环 Kd", "float", 0.02, 0.00, 0.30, 0.01,
                  description="朝向环微分增益"),
        ParamSpec("max_speed", "最大前进速度(m/s)", "float", 1.10, 0.40, 1.20, 0.05,
                  description="距离环输出速度的上限"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.50, 0.30, 1.20, 0.05,
                  description="认知净空低于该值时优先回场"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._i_range = 0.0
        self._i_head = 0.0
        self._prev_range = 0.0
        self._prev_head = 0.0
        self._has_prev = False

    def _reset_state(self, ctx: object) -> None:
        self._i_range = 0.0
        self._i_head = 0.0
        self._prev_range = 0.0
        self._prev_head = 0.0
        self._has_prev = False

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        dt = max(self._dt, 1e-4)
        opp = fresh_opponent(obs, max_age=0.7)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face)
        if guard is not None:
            # 自保阶段衰减积分，避免贴边时积分越攒越大。
            self._i_range *= 0.70
            self._i_head *= 0.70
            return guard
        if opp is None:
            self._i_range *= 0.50
            self._i_head *= 0.50
            self._has_prev = False
            return search_action(obs, lim, speed=0.55)

        # 预测式防撞：距离环在高速接近/对方对冲时可能来不及刹车，先保命。
        contact = contact_guard(obs, lim, gap=0.78, horizon=0.30, face_point=opp.pos)
        if contact is not None:
            self._i_range *= 0.60
            return contact

        dist = obs.dist_to_opponent() or 0.0
        bearing = obs.bearing_to_opponent() or 0.0
        intent = endgame_intent(obs, 10.0)
        # 末段微调目标距离：落后更贴近（更凶），领先更拉开（更稳）。
        target_distance = clamp(
            float(p["target_distance"]) - 0.20 * max(0.0, intent) + 0.15 * max(0.0, -intent),
            0.60, 2.50,
        )

        err_range = dist - target_distance          # >0 需要靠近
        err_head = bearing                          # >0 对手在左 → 需要左转

        self._i_range = clamp(self._i_range + err_range * dt, -2.0, 2.0)
        self._i_head = clamp(self._i_head + err_head * dt, -1.5, 1.5)
        if self._has_prev:
            der_range = (err_range - self._prev_range) / dt
            der_head = (err_head - self._prev_head) / dt
        else:
            der_range = der_head = 0.0
            self._has_prev = True

        v_des = (float(p["kp_v"]) * err_range
                 + float(p["ki_v"]) * self._i_range
                 + float(p["kd_v"]) * der_range)
        # 朝向差大时先转向，避免"横着蹭过去"或背身加速。
        v_des *= clamp(math.cos(bearing), 0.25, 1.0)
        v_des = clamp(v_des, lim.vx_min, min(float(p["max_speed"]), lim.vx_max))

        wz = (float(p["kp_w"]) * err_head
              + float(p["ki_w"]) * self._i_head
              + float(p["kd_w"]) * der_head)
        wz = clamp(wz, -lim.wz_max, lim.wz_max)

        self._prev_range = err_range
        self._prev_head = err_head
        ux, uy = unit(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])
        act = action_from_world(obs, (ux * v_des, uy * v_des), lim, face_point=opp.pos)
        act.wz = wz  # 朝向环直接接管偏航角速度
        return act

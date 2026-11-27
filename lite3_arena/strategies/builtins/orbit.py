"""环绕策略：以对手为圆心绕圈，捕捉机会切内圈压迫。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_guard,
    boundary_pull,
    contact_guard,
    endgame_intent,
    fresh_opponent,
    opponent_clearance,
    opponent_predict,
    search_action,
    unit,
)


@register_strategy
class Orbit(BuiltinStrategy):
    """以对手为圆心的环绕策略。

    玩法：保持参数化半径绕对手转圈，让对手始终要转头跟踪你；
    当对手被逼到边界附近（净空小于 cut_in_clearance）或回合末段落后时，
    主动缩小半径"切内圈"，用更小的绕圈半径把对手压向边界。
    """

    id = "orbit"
    name = "陪练12"
    description = "以对手为圆心绕圈（半径/方向可调），对手贴边或末段落后时切内圈施压。"
    tags = ("control", "circling", "position", "builtin")
    _SALT = 0x0B17_0B17

    params_schema = (
        ParamSpec("radius", "环绕半径(m)", "float", 1.15, 0.40, 2.50, 0.05,
                  description="与对手保持的环绕半径"),
        ParamSpec("direction", "环绕方向", "choice", "ccw",
                  choices=("ccw", "cw"),
                  description="ccw=逆时针环绕；cw=顺时针环绕"),
        ParamSpec("speed", "环绕速度(m/s)", "float", 0.60, 0.20, 1.20, 0.05,
                  description="沿环绕轨迹移动的速度"),
        ParamSpec("cut_in_clearance", "切内圈触发净空(m)", "float", 0.85, 0.30, 1.50, 0.05,
                  description="对手离边界小于该净空时开始切内圈压迫"),
        ParamSpec("pressure_radius", "压迫半径(m)", "float", 0.70, 0.30, 1.50, 0.05,
                  description="切内圈时收缩到的环绕半径"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.60, 0.30, 1.20, 0.05,
                  description="自身认知净空（含 0.3 s 预测）低于该值时优先回场"),
    )

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.4)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.60)

        # 预测式防撞：无论是否切内圈都提前侧闪（对方可能正冲向我）。
        contact = contact_guard(obs, lim, gap=0.80, face_point=opp.pos)
        if contact is not None:
            return contact

        sign = 1.0 if p["direction"] == "ccw" else -1.0
        intent = endgame_intent(obs, 10.0)

        # 半径目标：默认 radius；对手贴边 / 末段落后时收缩到 pressure_radius。
        radius = float(p["radius"])
        clear = opponent_clearance(obs, opp)
        cut = 0.0
        if clear is not None and clear < p["cut_in_clearance"]:
            cut = clamp((p["cut_in_clearance"] - clear) / p["cut_in_clearance"], 0.0, 1.0)
        cut = max(cut, clamp(intent, 0.0, 1.0) * 0.8)
        radius = radius + (float(p["pressure_radius"]) - radius) * cut

        # 以"对手→我"的方向为径向，沿环绕方向前移一个小角度得到目标点。
        rx = obs.pos[0] - opp.pos[0]
        ry = obs.pos[1] - opp.pos[1]
        rho = math.hypot(rx, ry)
        if rho < 1e-6:
            rhat = (1.0, 0.0)
        else:
            rhat = (rx / rho, ry / rho)
        target_center = opponent_predict(obs, 0.10) or opp.pos
        step = clamp(p["speed"] / max(radius, 0.25) * self._dt, 0.0, 0.35) * sign
        cs, sn = math.cos(step), math.sin(step)
        # 旋转 rhat：CCW 时角度增加 → R(+step) @ rhat。
        nx = rhat[0] * cs - rhat[1] * sn
        ny = rhat[0] * sn + rhat[1] * cs
        target = (target_center[0] + nx * radius, target_center[1] + ny * radius)

        dx = target[0] - obs.pos[0]
        dy = target[1] - obs.pos[1]
        step_dist = math.hypot(dx, dy)
        if step_dist < 1e-6:
            return action_from_world(obs, (0.0, 0.0), lim, face_point=opp.pos)
        ux, uy = unit(dx, dy)
        speed = float(p["speed"]) * (1.0 + 0.20 * max(0.0, intent))
        # 末段向目标点减速（和 drive_to_point 一致），避免绕圈过冲。
        if step_dist < 0.20:
            speed *= max(0.15, step_dist / 0.20)
        # 太贴边时叠加回中分量，别为了绕圈把自己绕出界。
        pull = boundary_pull(obs, comfortable=1.05, gain=0.95)
        vel = (ux * speed + pull[0], uy * speed + pull[1])
        return action_from_world(obs, vel, lim, face_point=opp.pos)

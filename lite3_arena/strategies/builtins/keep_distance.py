"""控距游走策略：用侧移绕圈把与对手的距离维持在理想值附近。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_guard,
    boundary_pull,
    contact_guard,
    endgame_intent,
    fresh_opponent,
    search_action,
    unit,
)


@register_strategy
class KeepDistance(BuiltinStrategy):
    """"风筝流"控距策略：不主动碰撞，靠走位消耗对手。

    玩法：
    - 距离 > 理想值 + 死区：沿（略带切向的）螺旋路径靠近；
    - 距离 < 理想值 - 死区：面朝对手后撤（倒车），并把距离拉回理想值；
    - 距离在死区内：垂直于视线方向绕圈（保持机头朝向对手），
      让对手很难直线冲撞，同时始终把对手保持在视野里；
    - 绕圈遇到边界时自动换向（auto），避免把自己绕出界。
    """

    id = "keep_distance"
    name = "陪练7"
    description = "侧移绕圈维持与对手的理想距离，不主动碰撞，用走位消耗对手。"
    tags = ("defensive", "kiting", "position", "builtin")
    _SALT = 0x4B44_15CE

    params_schema = (
        ParamSpec("distance", "理想间距(m)", "float", 1.30, 0.50, 2.50, 0.05,
                  description="希望与对手保持的机体中心距离"),
        ParamSpec("deadband", "距离死区(m)", "float", 0.18, 0.03, 0.60, 0.01,
                  description="距离在该死区内只绕圈不进退，避免指令抖动"),
        ParamSpec("orbit_speed", "绕圈速度(m/s)", "float", 0.42, 0.10, 0.60, 0.02,
                  description="维持距离时的横向绕圈速度"),
        ParamSpec("approach_speed", "接近速度(m/s)", "float", 0.80, 0.25, 1.20, 0.05,
                  description="距离过远时靠近的速度"),
        ParamSpec("retreat_speed", "后撤速度(m/s)", "float", 0.50, 0.15, 0.60, 0.05,
                  description="距离过近时后撤速度（倒车受 vx_min≈-0.6 m/s 限制）"),
        ParamSpec("direction", "绕圈方向", "choice", "auto",
                  choices=("auto", "left", "right"),
                  description="auto=遇边界自动换向；left=固定逆时针；right=固定顺时针"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.60, 0.30, 1.20, 0.05,
                  description="认知净空（含 0.3 s 预测）低于该值时优先回到场地内部"),
    )

    def __init__(self, **params: float) -> None:
        super().__init__(**params)
        self._orbit_side = 1.0

    def _reset_state(self, ctx: object) -> None:
        direction = str(self.params.get("direction", "auto"))
        if direction == "left":
            self._orbit_side = 1.0
        elif direction == "right":
            self._orbit_side = -1.0
        else:  # auto：由确定性随机流选一个初始绕圈方向
            self._orbit_side = 1.0 if float(self._rng.random()) < 0.5 else -1.0

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=0.8)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.35)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.60)

        # 末段微调理想间距：领先 → 再拉开一点（更安全），落后 → 更贴身。
        intent = endgame_intent(obs, 10.0)
        ideal = p["distance"] - 0.15 * intent

        dx = opp.pos[0] - obs.pos[0]
        dy = opp.pos[1] - obs.pos[1]
        dist = math.hypot(dx, dy)
        ux, uy = unit(dx, dy)                 # 由我指向对手
        tx = uy * self._orbit_side            # 绕圈切向（CCW 时 = (uy, -ux)）
        ty = -ux * self._orbit_side

        # auto 模式：预测 0.6 s 后的位置，若太贴边界就换一个绕圈方向。
        if p["direction"] == "auto":
            px = obs.pos[0] + tx * p["orbit_speed"] * 0.6
            py = obs.pos[1] + ty * p["orbit_speed"] * 0.6
            if obs.arena.signed_clearance((px, py)) < p["safe_margin"] * 0.8:
                self._orbit_side = -self._orbit_side
                tx, ty = -tx, -ty

        contact = contact_guard(obs, lim, gap=0.80, face_point=opp.pos)
        if contact is not None:
            return contact

        if dist > ideal + p["deadband"]:
            # 螺旋靠近：主要沿视线方向，叠加少量切向。
            speed = p["approach_speed"]
            vel = (ux * speed + tx * p["orbit_speed"] * 0.5,
                   uy * speed + ty * p["orbit_speed"] * 0.5)
        elif dist < ideal - p["deadband"]:
            # 面朝对手后撤（倒车），叠加切向脱离对手冲锋路线。
            speed = p["retreat_speed"]
            vel = (-ux * speed + tx * p["orbit_speed"] * 0.5,
                   -uy * speed + ty * p["orbit_speed"] * 0.5)
        else:
            # 距离合适：纯切向绕圈，机头始终指向对手。
            vel = (tx * p["orbit_speed"], ty * p["orbit_speed"])

        # 被对手往边界压时，叠加"回中"分量，别为了绕圈把自己绕出界。
        pull = boundary_pull(obs, comfortable=1.10, gain=0.95)
        if pull != (0.0, 0.0):
            vel = (vel[0] + pull[0], vel[1] + pull[1])
        return action_from_world(obs, vel, lim, face_point=opp.pos)

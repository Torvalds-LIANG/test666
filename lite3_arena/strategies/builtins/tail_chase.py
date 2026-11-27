"""绕后/偷袭：绕到对手 FOV 盲区或后方，尽量不被看见，伺机推对手出界。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec, wrap_angle
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
    boundary_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    opponent_clearance,
    opponent_heading_est,
    search_action,
    unit,
)


@register_strategy
class TailChase(BuiltinStrategy):
    """绕后策略：利用前向 FOV 的盲区打信息差。

    - 计算对手后方目标点（对手位置 - 朝向 × blind_distance）；
    - 若我已在对手前向半视场角内（"被看见"）：沿视线垂直方向侧向脱离，
      不要正面冲（既避免碰撞，也重新回到信息优势）；
    - 若我在盲区：绕到正后方，贴住并保持不被看见；
    - 偷袭：回合末段落后或对手已贴边时，从后方把对手往边界推
      （保持 strike_distance，不接触）。
    对手朝向不可知时，保守假定它面向我（不会白送盲区）。
    """

    id = "tail_chase"
    name = "陪练26"
    description = "绕到对手 FOV 盲区/后方保持不被看见，伺机从背后把对手推向外侧边界。"
    tags = ("trick", "flank", "stealth", "builtin")
    _SALT = 0x7A11_C4A5

    params_schema = (
        ParamSpec("blind_distance", "后方目标距离(m)", "float", 0.85, 0.40, 1.50, 0.05,
                  description="绕后目标点位于对手身后多远"),
        ParamSpec("flank_speed", "绕后速度(m/s)", "float", 0.75, 0.30, 1.20, 0.05,
                  description="绕到对手后方的移动速度"),
        ParamSpec("hide_speed", "脱离视场速度(m/s)", "float", 0.70, 0.30, 1.00, 0.05,
                  description="被对手看见时侧向脱离视线的速度"),
        ParamSpec("seen_half_angle_deg", "视场半角(deg)", "float", 75.0, 30.0, 120.0, 5.0,
                  description="假定对手前向半视场角；在该角度内视为已被看见"),
        ParamSpec("strike_distance", "偷袭保持距离(m)", "float", 0.72, 0.55, 1.20, 0.05,
                  description="从背后推对手时保持的最小距离"),
        ParamSpec("strike", "启用偷袭", "bool", True,
                  description="盲区且对手贴边/末段落后时是否从背后施压"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.65, 0.30, 1.20, 0.05,
                  description="自身认知净空（含 0.3 s 预测）低于该值时优先回场"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._side = 1.0

    def _reset_state(self, ctx: object) -> None:
        self._side = 1.0 if float(self._rng.random()) < 0.5 else -1.0

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=0.8)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.55)

        opp_heading = opponent_heading_est(obs, fallback_facing_self=True)
        if opp_heading is None:  # 理论上不会发生（兜底假定其面向我）
            opp_heading = math.atan2(obs.pos[1] - opp.pos[1], obs.pos[0] - opp.pos[0])

        # 我在对手的哪个方位、"被看见"夹角多大
        to_self = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
        self_angle = math.atan2(to_self[1], to_self[0])
        angle_off = abs(wrap_angle(self_angle - opp_heading))
        seen = angle_off < math.radians(float(p["seen_half_angle_deg"]))
        bearing = obs.bearing_to_opponent() or 0.0
        if abs(bearing) > 0.20:
            self._side = 1.0 if bearing > 0.0 else -1.0

        dist = obs.dist_to_opponent() or 0.0
        center = arena_center(obs.arena)
        intent = endgame_intent(obs, 12.0)
        opp_clear = opponent_clearance(obs, opp)

        if seen:
            # 被看见：沿视线垂直方向侧向脱离，同时轻微远离，尽快出 FOV。
            px = -to_self[1] * self._side
            py = to_self[0] * self._side
            speed = p["hide_speed"]
            vel = (px * speed + to_self[0] * speed * 0.40,
                   py * speed + to_self[1] * speed * 0.40)
            return action_from_world(obs, vel, lim, face_point=opp.pos)

        # 盲区：目标点 = 对手身后 blind_distance
        rear = (opp.pos[0] - math.cos(opp_heading) * p["blind_distance"],
                opp.pos[1] - math.sin(opp_heading) * p["blind_distance"])
        if obs.arena.signed_clearance(rear) < 0.20:
            # 后方目标点贴边/在场外：向场地中心收，避免自己绕出界。
            cx, cy = center
            ux, uy = unit(cx - rear[0], cy - rear[1])
            rear = (rear[0] + ux * 0.50, rear[1] + uy * 0.50)

        if math.hypot(rear[0] - obs.pos[0], rear[1] - obs.pos[1]) > 0.35:
            return drive_to_point(obs, rear, lim, p["flank_speed"],
                                  arrive_radius=0.25, face_point=opp.pos)

        # 已在盲区后方：伺机偷袭（把对手往边界推，保持 strike_distance）
        strike_ready = bool(p["strike"]) and (
            intent > 0.0 or (opp_clear is not None and opp_clear < 0.85)
        )
        if strike_ready and dist > 0.20:
            out = unit(opp.pos[0] - center[0], opp.pos[1] - center[1])
            target = (opp.pos[0] - out[0] * p["strike_distance"],
                      opp.pos[1] - out[1] * p["strike_distance"])
            return drive_to_point(obs, target, lim,
                                  clamp(p["flank_speed"] * (1.0 + 0.25 * max(0.0, intent)),
                                        0.20, 1.20),
                                  arrive_radius=0.10, face_point=opp.pos)
        # 没有偷袭机会：贴住后方保持隐蔽
        return drive_to_point(obs, rear, lim, clamp(p["flank_speed"] * 0.55, 0.10, 0.70),
                              arrive_radius=0.15, face_point=opp.pos)

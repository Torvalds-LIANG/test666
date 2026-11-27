"""边界安全型：始终与边界保持安全距离，遇压迫沿边界切向移动，伺机防守反击。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec, wrap_angle
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
    arena_inradius,
    boundary_guard,
    boundary_info,
    contact_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    opponent_clearance,
    opponent_heading_est,
    search_action,
    unit,
)


@register_strategy
class EdgeGuard(BuiltinStrategy):
    """边界安全型（防守反击）：先保证自己不出界，再抓反击机会。

    玩法：
    - 自保：认知净空低于 guard_distance 时，沿边界切向滑动（选净空变大的
      那一侧）并轻微内收——"遇压迫沿边界切向移动"，而不是硬顶或往外跑；
    - 对峙：站在中心与对手之间（偏中心一侧），与对手保持 standoff；
      对手压过来时同样走切向侧移，让它的冲锋落空；
    - 反击：对手贴边、背对我（侧后方）或回合末段落后时，从中心侧压上去，
      把它往边界挤（防守反击，不主动接触）。
    """

    id = "edge_guard"
    name = "陪练2"
    description = "始终与边界保持安全距离，遇压迫沿边界切向移动，抓机会从中心侧防守反击。"
    tags = ("defensive", "boundary", "counter", "builtin")
    _SALT = 0xED6E_6A4D

    params_schema = (
        ParamSpec("guard_distance", "边界安全净空(m)", "float", 0.90, 0.40, 1.50, 0.05,
                  description="与边界保持的最小认知净空（含 0.3 s 预测刹车）"),
        ParamSpec("standoff", "对峙距离(m)", "float", 1.20, 0.80, 2.00, 0.05,
                  description="与对手保持的对峙距离"),
        ParamSpec("slide_speed", "沿边滑动速度(m/s)", "float", 0.55, 0.20, 0.90, 0.05,
                  description="贴边时沿边界切向移动的速度"),
        ParamSpec("counter_attack", "启用防守反击", "bool", True,
                  description="对手贴边/背对我/末段落后时是否主动压上"),
        ParamSpec("counter_range", "反击触发净空(m)", "float", 0.80, 0.30, 1.50, 0.05,
                  description="对手认知净空小于该值时进入反击"),
        ParamSpec("counter_speed", "反击速度(m/s)", "float", 0.95, 0.40, 1.20, 0.05,
                  description="防守反击时压向对手的速度"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._slide_side = 1.0

    def _reset_state(self, ctx: object) -> None:
        self._slide_side = 1.0 if float(self._rng.random()) < 0.5 else -1.0

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=0.9)
        face = None if opp is None else opp.pos

        # ---- 1) 边界自保：贴边时沿边界切向滑动（不硬顶墙）----
        info = boundary_info(obs.pos, obs.arena)
        if info.signed < 0.0:
            return boundary_guard(obs, lim, p["guard_distance"], face_point=face) or Action()
        if info.signed < p["guard_distance"]:
            tx, ty = info.tangent
            # 选让"未来净空"更大的切向；同时保留一点径向内收。
            cand_a = (obs.pos[0] + tx * 0.6, obs.pos[1] + ty * 0.6)
            cand_b = (obs.pos[0] - tx * 0.6, obs.pos[1] - ty * 0.6)
            if obs.arena.signed_clearance(cand_b) > obs.arena.signed_clearance(cand_a):
                tx, ty = -tx, -ty
            self._slide_side = 1.0 if (tx, ty) == info.tangent else -1.0
            nx, ny = info.inward
            speed = p["slide_speed"]
            vel = (tx * speed + nx * speed * 0.35, ty * speed + ny * speed * 0.35)
            return action_from_world(obs, vel, lim, face_point=face)

        if opp is None:
            return search_action(obs, lim, speed=0.55)

        # 预测式防撞：对方冲过来时先侧闪，再谈防守反击。
        contact = contact_guard(obs, lim, gap=0.82, face_point=opp.pos)
        if contact is not None:
            return contact

        center = arena_center(obs.arena)
        intent = endgame_intent(obs, 12.0)  # >0 落后
        bearing = obs.bearing_to_opponent() or 0.0
        if abs(bearing) > 0.20:
            self._slide_side = 1.0 if bearing > 0.0 else -1.0

        # ---- 2) 反击判定 ----
        opp_clear = opponent_clearance(obs, opp)
        opp_heading = opponent_heading_est(obs, fallback_facing_self=True)
        facing_me = False
        if opp_heading is not None:
            to_me = math.atan2(obs.pos[1] - opp.pos[1], obs.pos[0] - opp.pos[0])
            facing_me = abs(wrap_angle(to_me - opp_heading)) < 1.05
        can_counter = bool(p["counter_attack"]) and (
            (opp_clear is not None and opp_clear < p["counter_range"])
            or (not facing_me)
            or intent > 0.0
        )
        if can_counter:
            # 从中心侧压向对手：目标点 = 对手 - (中心→对手方向) * standoff
            toward_out = unit(opp.pos[0] - center[0], opp.pos[1] - center[1])
            target = (opp.pos[0] - toward_out[0] * p["standoff"],
                      opp.pos[1] - toward_out[1] * p["standoff"])
            speed = float(p["counter_speed"]) * (1.0 + 0.15 * max(0.0, intent))
            return drive_to_point(obs, target, lim, speed,
                                  arrive_radius=0.20, face_point=opp.pos)

        # ---- 3) 默认防守站位：中心与对手之间、略偏中心 ----
        inradius = max(arena_inradius(obs.arena), 1e-3)
        toward_opp = unit(opp.pos[0] - center[0], opp.pos[1] - center[1])
        hold = min(p["standoff"] * 0.55, inradius * 0.45)
        desired = (center[0] + toward_opp[0] * hold, center[1] + toward_opp[1] * hold)

        dist = obs.dist_to_opponent() or 0.0
        if dist < p["standoff"] * 0.85:
            # 对手压过来：沿切向侧移让开正面，保持面向对手。
            px = -toward_opp[1] * self._slide_side
            py = toward_opp[0] * self._slide_side
            away = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
            speed = p["slide_speed"]
            vel = (px * speed + away[0] * speed * 0.35,
                   py * speed + away[1] * speed * 0.35)
            return action_from_world(obs, vel, lim, face_point=opp.pos)

        return drive_to_point(obs, desired, lim, clamp(0.60, 0.20, 1.0),
                              arrive_radius=0.20, face_point=opp.pos)

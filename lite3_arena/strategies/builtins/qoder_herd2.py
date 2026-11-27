"""Qoder 攻方向 · 自适应驱赶（qoder_herd 的变体实验）。

相对 qoder_herd 的关键差异：
- 自适应间距：对手在场地中央（净空大，如 hold_center 守中）时用更大间距耐心卡位，
  避免触发其"过近侧让"导致的纠缠碰撞；对手已被逼到边（净空小）时收紧提速收尾。
- 收尾更持久：对手贴边时持续压迫而非急停，靠其里程计漂移/ oscillation 累积出界。
"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    arena_center,
    boundary_guard,
    boundary_info,
    contact_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    opponent_predict,
    search_action,
    unit,
)


def _nearest_vertex(pos, arena):
    best = (0.0, 0.0, math.inf)
    px, py = float(pos[0]), float(pos[1])
    for vx, vy in arena.polygon:
        d = math.hypot(vx - px, vy - py)
        if d < best[2]:
            best = (float(vx), float(vy), d)
    return best


@register_strategy
class QoderHerd2(BuiltinStrategy):
    """自适应驱赶：中央耐心卡位(大间距防纠缠) + 贴边紧逼收尾 + 角陷阱。"""

    id = "qoder_herd2"
    name = "Qoder·自适应驱赶V2"
    description = "对手居中时大间距耐心卡位防碰撞，贴边时收紧提速持久压迫，角陷阱逼死角。"
    tags = ("plugin", "qoder", "herding", "aggressive")
    _SALT = 0x0DDE_2A6E

    params_schema = (
        ParamSpec("standoff", "常规压迫间距(m)", "float", 1.05, 0.80, 1.60, 0.05),
        ParamSpec("central_standoff", "中央卡位间距(m)", "float", 1.30, 1.00, 1.80, 0.05,
                  description="对手净空大(居中)时用更大间距，避免触发其侧让纠缠"),
        ParamSpec("central_clearance", "中央判定净空(m)", "float", 1.20, 0.60, 2.20, 0.05,
                  description="对手净空大于该值视为居中，启用中央卡位间距"),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.85, 0.20, 1.00, 0.02),
        ParamSpec("lead_time", "封堵预判(s)", "float", 0.25, 0.00, 0.60, 0.05),
        ParamSpec("finish_clearance", "收尾触发净空(m)", "float", 0.60, 0.30, 1.20, 0.05),
        ParamSpec("finish_standoff", "收尾间距(m)", "float", 1.00, 0.80, 1.30, 0.05),
        ParamSpec("corner_trigger", "角陷阱触发距离(m)", "float", 1.20, 0.00, 2.50, 0.05),
        ParamSpec("corner_clearance", "角陷阱净空阈值(m)", "float", 1.10, 0.30, 2.00, 0.05),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.95, 0.30, 1.00, 0.05),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.30, 1.20, 0.05),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.95, 0.60, 1.30, 0.05),
    )

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.60)

        contact = contact_guard(obs, lim, gap=p["contact_gap"], horizon=0.32, face_point=opp.pos)
        if contact is not None:
            return contact

        center = arena_center(obs.arena)
        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        opp_clear = info.signed
        if opp_clear > 0.05:
            out = unit(info.closest[0] - predict[0], info.closest[1] - predict[1])
        else:
            out = unit(predict[0] - center[0], predict[1] - center[1])

        if p["corner_trigger"] > 1e-6 and opp_clear < p["corner_clearance"]:
            vx, vy, vd = _nearest_vertex(predict, obs.arena)
            if vd < p["corner_trigger"]:
                cout = unit(vx - predict[0], vy - predict[1])
                out = unit(0.35 * out[0] + 0.65 * cout[0], 0.35 * out[1] + 0.65 * cout[1])

        if opp_clear < p["finish_clearance"]:
            standoff = float(p["finish_standoff"])
            speed = float(p["press_speed"]) * 1.15
        elif opp_clear > p["central_clearance"]:
            standoff = float(p["central_standoff"])
            speed = float(p["press_speed"]) * 0.80
        else:
            standoff = float(p["standoff"])
            speed = float(p["press_speed"])

        press = (predict[0] - out[0] * standoff, predict[1] - out[1] * standoff)
        pp_clear = obs.arena.signed_clearance(press)
        if pp_clear < 0.35:
            press = (press[0] + info.inward[0] * (0.35 - pp_clear),
                     press[1] + info.inward[1] * (0.35 - pp_clear))

        rel_x = obs.pos[0] - predict[0]
        rel_y = obs.pos[1] - predict[1]
        if rel_x * out[0] + rel_y * out[1] > 0.15:
            detour = (predict[0] - out[0] * (standoff + 1.30),
                      predict[1] - out[1] * (standoff + 1.30))
            return drive_to_point(obs, detour, lim, p["recenter_speed"],
                                  arrive_radius=0.25, face_point=opp.pos)

        intent = endgame_intent(obs, 10.0)
        speed *= 1.0 + 0.30 * max(0.0, intent)
        return drive_to_point(obs, press, lim, speed,
                              arrive_radius=0.18, face_point=opp.pos)
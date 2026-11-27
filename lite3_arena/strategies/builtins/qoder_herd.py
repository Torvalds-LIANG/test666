"""Qoder 攻方向 · 强化驱赶（herd_edge 的进攻强化版）。

相对内置 herd_edge 的改进：
1. 角陷阱：对手靠近多边形顶点时，把压迫方向偏向顶点，逼入死角（方形/L 形尤其有效）；
2. 速度领跑：按对手速度外推压迫点，封住其沿边逃跑/回中的路线；
3. 自适应压迫：对手净空小（已被逼到边）时收紧间距、提速收尾；
4. 更强自保：边界净空阈值更高、预测式防撞间距更大，先把"碰撞=0 分/自己出界"堵死。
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
    """最近多边形顶点 (x, y, dist)。O(顶点数)。"""
    best = (0.0, 0.0, math.inf)
    px, py = float(pos[0]), float(pos[1])
    for vx, vy in arena.polygon:
        d = math.hypot(vx - px, vy - py)
        if d < best[2]:
            best = (float(vx), float(vy), d)
    return best


@register_strategy
class QoderHerd(BuiltinStrategy):
    """强化驱赶：中心侧压迫 + 角陷阱 + 速度领跑 + 自适应收尾。"""

    id = "qoder_herd"
    name = "Qoder·强化驱赶"
    description = "从中心侧把对手压向边界/死角，速度领跑封逃跑路线，强防撞防出界。"
    tags = ("plugin", "qoder", "herding", "aggressive")
    _SALT = 0x0DDE_4E3D

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.08, 0.80, 1.60, 0.05,
                  description="常规压迫时与对手保持的中心距"),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.82, 0.20, 1.00, 0.02,
                  description="追逐压迫站位点的速度"),
        ParamSpec("lead_time", "封堵预判(s)", "float", 0.25, 0.00, 0.60, 0.05,
                  description="按对手速度外推压迫点，封逃跑路线"),
        ParamSpec("finish_clearance", "收尾触发净空(m)", "float", 0.60, 0.30, 1.20, 0.05,
                  description="对手净空低于该值时提速紧逼收尾"),
        ParamSpec("finish_standoff", "收尾间距(m)", "float", 1.02, 0.80, 1.30, 0.05,
                  description="收尾阶段的压迫间距（仍保持安全距离，不贴脸）"),
        ParamSpec("corner_trigger", "角陷阱触发距离(m)", "float", 1.20, 0.00, 2.50, 0.05,
                  description="对手距顶点小于该值且贴边时偏向顶点压迫；0=关闭"),
        ParamSpec("corner_clearance", "角陷阱净空阈值(m)", "float", 1.10, 0.30, 2.00, 0.05,
                  description="对手净空低于该值才启用角陷阱"),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.95, 0.30, 1.00, 0.05,
                  description="站错边时绕回中心侧的速度"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.30, 1.20, 0.05,
                  description="自身认知净空(含0.3s预测)低于该值时放弃压迫回场"),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.96, 0.60, 1.30, 0.05,
                  description="预测最近中心距低于该值时侧闪/后撤"),
        ParamSpec("deep_clearance", "深收尾触发净空(m)", "float", 0.00, 0.00, 0.80, 0.05,
                  description="对手净空低于该值时进入贴边深收尾；r5实验证明收紧间距反而增碰撞降胜率，默认0=关闭"),
        ParamSpec("deep_standoff", "深收尾间距(m)", "float", 0.74, 0.62, 1.00, 0.02,
                  description="深收尾阶段的压迫间距（仍高于碰撞阈值，靠压力而非接触逼出界）"),
        ParamSpec("deep_gap", "深收尾防撞间距(m)", "float", 0.70, 0.62, 1.00, 0.02,
                  description="深收尾阶段预测防撞间距（略放宽以贴近，但仍预留碰撞裕度）"),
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

        center = arena_center(obs.arena)
        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        opp_clear = info.signed

        # 三档压迫：常规 / 收尾 / 深收尾。对手被钉在边（净空极小）时收紧间距，
        # 靠持续压力逼其 capsule 越线，而非永远站在 1 m 外看它回中。
        if p["deep_clearance"] > 1e-6 and opp_clear < p["deep_clearance"]:
            standoff = float(p["deep_standoff"])
            speed = float(p["press_speed"])
            gap = float(p["deep_gap"])
            horizon = 0.22
        elif opp_clear < p["finish_clearance"]:
            standoff = float(p["finish_standoff"])
            speed = float(p["press_speed"]) * 1.15
            gap = float(p["contact_gap"])
            horizon = 0.30
        else:
            standoff = float(p["standoff"])
            speed = float(p["press_speed"])
            gap = float(p["contact_gap"])
            horizon = 0.30

        contact = contact_guard(obs, lim, gap=gap, horizon=horizon, face_point=opp.pos)
        if contact is not None:
            return contact

        if opp_clear > 0.05:
            out = unit(info.closest[0] - predict[0], info.closest[1] - predict[1])
        else:
            out = unit(predict[0] - center[0], predict[1] - center[1])

        if p["corner_trigger"] > 1e-6 and opp_clear < p["corner_clearance"]:
            vx, vy, vd = _nearest_vertex(predict, obs.arena)
            if vd < p["corner_trigger"]:
                cout = unit(vx - predict[0], vy - predict[1])
                out = unit(0.35 * out[0] + 0.65 * cout[0], 0.35 * out[1] + 0.65 * cout[1])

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
        # 连续跟踪压迫点（保持 firm standoff），靠站位封路而非贴脸前压，避免碰撞。
        return drive_to_point(obs, press, lim, speed,
                              arrive_radius=0.18, face_point=opp.pos)
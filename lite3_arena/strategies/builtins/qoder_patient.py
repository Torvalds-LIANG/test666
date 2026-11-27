"""Qoder 攻方向 · 耐心驱赶（herd_edge 风格 + F4 级安全）。

数据动机（r7）：内置 herd_edge 慢速压迫(0.55)+到位微squeeze 对 orbit 4胜/pid 3胜/
hold_center 2胜，总胜率0.467高于F4(0.433)，但有2负。F4快压迫对keep_distance/feint更好。
本策略复刻 herd_edge 的耐心几何（慢压迫+squeeze微前压+紧防撞），并抬高自保净空/防撞裕度
以消除负场，目标"高胜率且零负零自出界"。
"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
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


@register_strategy
class QoderPatient(BuiltinStrategy):
    """耐心驱赶：慢速中心侧压迫 + 到位微squeeze，强自保零负。"""

    id = "qoder_patient"
    name = "Qoder·耐心驱赶"
    description = "慢速中心侧站位压迫，到位后微前压把对手挤向边界；紧防撞+高自保净空，零负零自出界。"
    tags = ("plugin", "qoder", "herding", "patient")
    _SALT = 0x0DDE_9A57

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.15, 0.70, 1.60, 0.05,
                  description="保持在与对手 standoff 的距离上施压，不接触"),
        ParamSpec("press_speed", "压迫推进速度(m/s)", "float", 0.55, 0.15, 0.90, 0.05,
                  description="追逐压迫站位点的速度（耐心慢压）"),
        ParamSpec("lead_time", "封堵预判时间(s)", "float", 0.25, 0.00, 0.60, 0.05,
                  description="按对手速度提前领跑，封逃跑路线"),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.85, 0.30, 1.20, 0.05,
                  description="站错边时绕回中心侧的速度"),
        ParamSpec("squeeze", "贴身压缩量(m)", "float", 0.00, 0.00, 0.25, 0.02,
                  description="到位后微前压量；r9证明squeeze致碰撞且降胜率，默认0=关闭"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.60, 0.25, 1.00, 0.05,
                  description="自身认知净空低于该值时放弃压迫回场（比herd_edge更高以零自出界）"),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.90, 0.60, 1.20, 0.05,
                  description="预测最近中心距低于该值时侧闪/后撤"),
        ParamSpec("corner_trigger", "角陷阱触发距离(m)", "float", 0.00, 0.00, 2.50, 0.05,
                  description="对手距顶点小于该值且贴边时偏向顶点压迫；0=关闭"),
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
            return search_action(obs, lim, speed=0.55)

        contact = contact_guard(obs, lim, gap=p["contact_gap"], horizon=0.20, face_point=opp.pos)
        if contact is not None:
            return contact

        center = arena_center(obs.arena)
        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        if info.signed > 0.05:
            out = unit(info.closest[0] - predict[0], info.closest[1] - predict[1])
        else:
            out = unit(predict[0] - center[0], predict[1] - center[1])

        if p["corner_trigger"] > 1e-6 and info.signed < 1.10:
            best = (0.0, 0.0, math.inf)
            for vx, vy in obs.arena.polygon:
                dd = math.hypot(vx - predict[0], vy - predict[1])
                if dd < best[2]:
                    best = (float(vx), float(vy), dd)
            if best[2] < p["corner_trigger"]:
                cout = unit(best[0] - predict[0], best[1] - predict[1])
                out = unit(0.35 * out[0] + 0.65 * cout[0], 0.35 * out[1] + 0.65 * cout[1])

        standoff = float(p["standoff"])
        press_point = (predict[0] - out[0] * standoff, predict[1] - out[1] * standoff)
        rel_x = obs.pos[0] - predict[0]
        rel_y = obs.pos[1] - predict[1]
        if rel_x * out[0] + rel_y * out[1] > 0.15:
            detour = (predict[0] - out[0] * (standoff + 1.40),
                      predict[1] - out[1] * (standoff + 1.40))
            return drive_to_point(obs, detour, lim, p["recenter_speed"],
                                  arrive_radius=0.25, face_point=opp.pos)

        intent = endgame_intent(obs, 10.0)
        speed = float(p["press_speed"]) * (1.0 + 0.35 * max(0.0, intent))
        dist_to_press = math.hypot(press_point[0] - obs.pos[0], press_point[1] - obs.pos[1])
        if dist_to_press > 0.25:
            return drive_to_point(obs, press_point, lim, speed,
                                  arrive_radius=0.25, face_point=opp.pos)

        squeeze_pt = (predict[0] - out[0] * max(standoff - p["squeeze"], 0.62),
                      predict[1] - out[1] * max(standoff - p["squeeze"], 0.62))
        return drive_to_point(obs, squeeze_pt, lim, clamp(speed * 0.6, 0.15, 0.50),
                              arrive_radius=0.10, face_point=opp.pos)
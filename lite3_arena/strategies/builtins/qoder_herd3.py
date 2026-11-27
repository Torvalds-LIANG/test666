"""Qoder 攻方向 · 定向驱赶（push-commitment 实验）。

核心思想：对居中对手不要每帧重算"最近边界"（会导致压迫方向乱跳、纠缠碰撞），
而是**承诺一个推进轴**（朝最近角/边界点），持续数秒沿该轴稳定压迫，
让对手在固定方向上被慢慢挤向死角，靠漂移/振荡累积出界。贴边后再切最近边界收尾。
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
class QoderHerd3(BuiltinStrategy):
    """定向驱赶：承诺推进轴稳定压迫 + 角目标 + 贴边收尾。"""

    id = "qoder_herd3"
    name = "Qoder·定向驱赶"
    description = "承诺一个推进轴朝最近角稳定压迫数秒，避免方向乱跳纠缠，贴边后切最近边界收尾。"
    tags = ("plugin", "qoder", "herding", "aggressive")
    _SALT = 0x0DDE_3C03

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.08, 0.80, 1.60, 0.05),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.85, 0.20, 1.00, 0.02),
        ParamSpec("lead_time", "封堵预判(s)", "float", 0.25, 0.00, 0.60, 0.05),
        ParamSpec("commit_time", "推进轴承诺时长(s)", "float", 5.0, 1.0, 12.0, 0.5,
                  description="选定推进方向后持续压迫多久再重新选向"),
        ParamSpec("finish_clearance", "收尾触发净空(m)", "float", 0.60, 0.30, 1.20, 0.05),
        ParamSpec("finish_standoff", "收尾间距(m)", "float", 1.00, 0.80, 1.30, 0.05),
        ParamSpec("corner_weight", "角目标权重", "float", 0.70, 0.00, 1.00, 0.05,
                  description="选推进轴时偏向最近顶点的程度(0=最近边界点,1=正对顶点)"),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.95, 0.30, 1.00, 0.05),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.30, 1.20, 0.05),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.95, 0.60, 1.30, 0.05),
    )

    def _reset_state(self, ctx) -> None:
        self._push_dir = None
        self._push_until = -1.0

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3)
        if guard is not None:
            self._push_dir = None
            return guard
        if opp is None:
            self._push_dir = None
            return search_action(obs, lim, speed=0.60)

        contact = contact_guard(obs, lim, gap=p["contact_gap"], horizon=0.32, face_point=opp.pos)
        if contact is not None:
            return contact

        center = arena_center(obs.arena)
        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        opp_clear = info.signed
        edge_out = (unit(info.closest[0] - predict[0], info.closest[1] - predict[1])
                    if opp_clear > 0.05 else
                    unit(predict[0] - center[0], predict[1] - center[1]))

        finishing = opp_clear < p["finish_clearance"]
        if finishing:
            # 贴边收尾：用最近边界方向，靠近顶点时偏向顶点逼死角。
            out = edge_out
            vx, vy, vd = _nearest_vertex(predict, obs.arena)
            if vd < 1.30 and opp_clear < 1.10:
                cout = unit(vx - predict[0], vy - predict[1])
                out = unit(0.35 * out[0] + 0.65 * cout[0], 0.35 * out[1] + 0.65 * cout[1])
            standoff = float(p["finish_standoff"])
            speed = float(p["press_speed"]) * 1.15
            self._push_dir = None
        else:
            # 居中/中场：承诺一个推进轴（朝最近角），稳定压迫数秒。
            if self._push_dir is None or obs.t > self._push_until:
                vx, vy, vd = _nearest_vertex(predict, obs.arena)
                cout = unit(vx - predict[0], vy - predict[1])
                w = float(p["corner_weight"])
                self._push_dir = unit((1 - w) * edge_out[0] + w * cout[0],
                                      (1 - w) * edge_out[1] + w * cout[1])
                self._push_until = obs.t + float(p["commit_time"])
            out = self._push_dir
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
"""Qoder 攻方向 · 驱赶+风筝混合（herding × kite）。

动机（r3~r5 数据）：
- F4 强化驱赶对 keep_distance/feint_bait 各 4-0-1，但对 pid_chaser 仅 2 胜、
  对 herd_edge 镜像 0-0-5 全平。驱赶是"推"，对主动追我的对手无效甚至对冲碰撞。
- pid_chaser 全场负 12 次，其中 keep_distance 靠"风筝"赢它 3 次：维持距离后撤，
  把追击者引向边界，让其自身惯性冲出去（opp_out，无需接触）。

本策略 = F4 驱赶（默认）+ 被追风筝（覆盖）：
1. 检测"对手正朝我冲来且我处在边界通道"（closing 大、朝向向我、后撤方向朝边）；
2. 风筝态：面朝对手后撤保持间距，把追击者往边界引；
3. 当我已贴边且对手咬得很近：最后一刻垂直侧闪（偏向净空更大一侧+回中分量），
   让追击者沿原冲锋轴线越过我冲出界；
4. 非被追态：回落到 F4 驱赶逻辑（角陷阱+速度领跑+安全间距收尾）。
全程 contact_guard/boundary_guard 兜底，先把"碰撞=0 分/自己出界"堵死。
"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
    boundary_guard,
    boundary_info,
    closing_speed,
    contact_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    opponent_clearance,
    opponent_distance,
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
class QoderHybrid(BuiltinStrategy):
    """驱赶+风筝混合：默认强化驱赶，被追逐时切换风筝侧闪诱其出界。"""

    id = "qoder_hybrid"
    name = "Qoder·驱赶风筝混合"
    description = "默认中心侧驱赶逼出界；被对手追冲时后撤风筝+贴边侧闪，借追击者惯性让其自出界。"
    tags = ("plugin", "qoder", "herding", "kite", "aggressive")
    _SALT = 0x0DDE_7B11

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
                  description="收尾阶段的压迫间距"),
        ParamSpec("corner_trigger", "角陷阱触发距离(m)", "float", 1.20, 0.00, 2.50, 0.05,
                  description="对手距顶点小于该值且贴边时偏向顶点压迫；0=关闭"),
        ParamSpec("corner_clearance", "角陷阱净空阈值(m)", "float", 1.10, 0.30, 2.00, 0.05,
                  description="对手净空低于该值才启用角陷阱"),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.95, 0.30, 1.00, 0.05,
                  description="站错边时绕回中心侧的速度"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.30, 1.20, 0.05,
                  description="驱赶态自身认知净空低于该值时放弃压迫回场"),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.96, 0.60, 1.30, 0.05,
                  description="预测最近中心距低于该值时侧闪/后撤"),
        ParamSpec("chase_close", "风筝触发接近速度(m/s)", "float", 0.30, 0.10, 0.80, 0.05,
                  description="双方距离缩小速度超过该值才考虑风筝（判定被追）"),
        ParamSpec("chase_dist", "风筝触发距离(m)", "float", 1.70, 1.00, 2.50, 0.05,
                  description="对手在该距离内朝我冲来才进入风筝"),
        ParamSpec("kite_retreat", "风筝后撤速度(m/s)", "float", 0.55, 0.20, 0.80, 0.05,
                  description="风筝态面朝对手后撤的速度（保持间距引其追）"),
        ParamSpec("dodge_clearance", "侧闪触发净空(m)", "float", 0.55, 0.35, 0.90, 0.05,
                  description="自身净空低于该值且对手咬近时执行侧闪"),
        ParamSpec("dodge_dist", "侧闪触发对手距离(m)", "float", 1.30, 0.80, 1.80, 0.05,
                  description="对手在该距离内才侧闪（太早闪会被读死）"),
        ParamSpec("dodge_speed", "侧闪速度(m/s)", "float", 0.95, 0.50, 1.20, 0.05,
                  description="最后一刻垂直侧闪的横向速度"),
    )

    def _reset_state(self, ctx: object) -> None:
        self._orbit_side = 1.0 if float(self._rng.random()) < 0.5 else -1.0

    def _kite(self, obs: Observation, opp, ux: float, uy: float, dist: float) -> Action:
        """被追风筝：后撤引向边界 + 贴边侧闪让追击者冲出界。"""
        p = self.params
        lim = self.limits
        contact = contact_guard(obs, lim, gap=0.82, horizon=0.26, face_point=opp.pos)
        if contact is not None:
            return contact

        my_info = boundary_info(obs.pos, obs.arena)
        my_clear = my_info.signed
        inward = my_info.inward
        tx = uy * self._orbit_side
        ty = -ux * self._orbit_side

        if my_clear < p["dodge_clearance"] and dist < p["dodge_dist"]:
            # 垂直于视线侧闪，选净空更大一侧；叠加回中分量确保自己不出去。
            pa = (obs.pos[0] + tx * 0.60, obs.pos[1] + ty * 0.60)
            pb = (obs.pos[0] - tx * 0.60, obs.pos[1] - ty * 0.60)
            side = 1.0 if obs.arena.signed_clearance(pa) >= obs.arena.signed_clearance(pb) else -1.0
            sx, sy = tx * side, ty * side
            speed = float(p["dodge_speed"])
            vel = (sx * speed + inward[0] * 0.30, sy * speed + inward[1] * 0.30)
            return action_from_world(obs, vel, lim, face_point=opp.pos)

        # 后撤保持间距，略带切向让追击者难以咬住直线。
        speed = float(p["kite_retreat"])
        vx = -ux * speed + tx * 0.40 * speed
        vy = -uy * speed + ty * 0.40 * speed
        if my_clear < 0.45:
            vx += inward[0] * 0.60
            vy += inward[1] * 0.60
        guard = boundary_guard(obs, lim, 0.30, face_point=opp.pos, tangent_bias=0.5)
        if guard is not None:
            return guard
        return action_from_world(obs, (vx, vy), lim, face_point=opp.pos)

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        if opp is None:
            guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3)
            if guard is not None:
                return guard
            return search_action(obs, lim, speed=0.60)

        # ---- 被追检测：对手朝我冲 + 我后撤方向朝边 → 风筝覆盖 ----
        dist = opponent_distance(obs, opp) or 9.9
        ux, uy = unit(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])
        closing = max(0.0, closing_speed(obs))
        toward = -(opp.vel[0] * ux + opp.vel[1] * uy)   # 对手速度在"指向我"方向分量
        my_info = boundary_info(obs.pos, obs.arena)
        outward_dot = ux * my_info.inward[0] + uy * my_info.inward[1]  # >0:后撤朝边
        opp_clear = opponent_clearance(obs, opp)
        if (closing > p["chase_close"] and dist < p["chase_dist"]
                and toward > 0.20 and outward_dot > 0.25
                and opp_clear is not None and opp_clear > 0.40):
            return self._kite(obs, opp, ux, uy, dist)

        # ---- 默认：F4 强化驱赶 ----
        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3)
        if guard is not None:
            return guard

        center = arena_center(obs.arena)
        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        opp_clear = info.signed

        if opp_clear < p["finish_clearance"]:
            standoff = float(p["finish_standoff"])
            speed = float(p["press_speed"]) * 1.15
        else:
            standoff = float(p["standoff"])
            speed = float(p["press_speed"])

        contact = contact_guard(obs, lim, gap=p["contact_gap"], horizon=0.30, face_point=opp.pos)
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
        return drive_to_point(obs, press, lim, speed,
                              arrive_radius=0.18, face_point=opp.pos)
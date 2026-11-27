"""Qoder 攻方向 · 自适应驱赶 GRAD（凹角净空梯度逃逸变体）。

动机（r20 诊断）：balanced 跨 4 seed_base×seeds5/10 的全部 16 次 self_out
100% 发生在 lshape 凹角场地（凸场地 square/circle/octagon 零自出）。原因是
boundary_guard 沿"最近边内法向"逃逸，在 L 形反射顶点附近该法向平行于另一条
 notch 边，切向分量反而把狗滑向凹角尖端 → 出界。

修复：用"净空梯度"（signed_clearance 有限差分，指向净空增长最快=最深内部）
作为逃逸主方向。凸场地平边处梯度≈内法向（行为不变）；凹角处梯度指向两条
 notch 边的对角外侧=开口主体，真正逃出陷阱。切向分量按梯度与内法向的对齐度
衰减（凹角对齐低→不切向滑入陷阱）。只用 Observation 场地几何，确定性、可复现，
对任意凹多边形通用（非种子过拟合）。其余参数同 balanced(press0.52+SM65+硬dash门控)。
"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
    boundary_info,
    contact_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    opponent_predict,
    search_action,
    unit,
    world_velocity,
)


def _grad_guard(obs: Observation, lim, margin: float, horizon: float,
                face_point, tangent_bias: float = 0.3,
                eps: float = 0.15, mix: float = 0.55) -> Action | None:
    """净空梯度边界兜底：凹角沿梯度对角逃逸，平边等价于标准内法向回中。"""
    arena = obs.arena
    info = boundary_info(obs.pos, arena)
    own = world_velocity(obs)
    px, py = float(obs.pos[0]), float(obs.pos[1])
    predicted = (px + own[0] * horizon, py + own[1] * horizon)
    eff = min(info.signed, arena.signed_clearance(predicted))
    if eff >= margin:
        return None
    urgency = clamp((margin - eff) / max(margin, 1e-6), 0.0, 1.0)
    nx, ny = info.inward
    gx = arena.signed_clearance((px + eps, py)) - arena.signed_clearance((px - eps, py))
    gy = arena.signed_clearance((px, py + eps)) - arena.signed_clearance((px, py - eps))
    gn = math.hypot(gx, gy)
    if gn > 1e-6:
        gxu, gyu = gx / gn, gy / gn
        align = max(0.0, nx * gxu + ny * gyu)
        ex, ey = unit((1.0 - mix) * nx + mix * gxu, (1.0 - mix) * ny + mix * gyu)
        tb = tangent_bias * align
        if tb > 1e-6:
            tx, ty = info.tangent
            ex, ey = unit(ex + tb * tx, ey + tb * ty)
        nx, ny = ex, ey
    if info.signed < 0.0:
        cx, cy = arena_center(arena)
        tx, ty = unit(cx - px, cy - py)
        nx, ny = unit(0.35 * nx + 0.65 * tx, 0.35 * ny + 0.65 * ty)
    speed = min(1.10, 0.45 + 0.75 * urgency)
    return action_from_world(obs, (nx * speed, ny * speed), lim, face_point=face_point)


@register_strategy
class QoderAdaptGrad(BuiltinStrategy):
    """自适应驱赶 GRAD：凹角净空梯度逃逸，专治 lshape self_out（balanced 唯一失分源）。"""

    id = "qoder_adapt_grad"
    name = "Qoder·自适应驱赶GRAD"
    description = "balanced基础上把边界兜底改为净空梯度逃逸：凹角对角逃出陷阱，平边行为不变，目标清零lshape自出界。"
    tags = ("plugin", "qoder", "herding", "adaptive", "balanced", "grad")
    _SALT = 0x0DDE_5AFE

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.15, 0.70, 1.60, 0.05,
                  description="默认压迫间距"),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.52, 0.15, 0.90, 0.05,
                  description="默认耐心压迫速度（r19筛选0.52多基平均wr最优）"),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.90, 0.60, 1.20, 0.05,
                  description="默认预测防撞间距"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.25, 1.00, 0.05,
                  description="自身净空低于该值回场自保（梯度逃逸；r16验证SM65负场最少）"),
        ParamSpec("guard_horizon", "边界预测时长(s)", "float", 0.30, 0.20, 0.70, 0.05,
                  description="边界兜底按当前速度外推的预测时长（默认0.30）"),
        ParamSpec("grad_eps", "净空梯度采样步长(m)", "float", 0.15, 0.05, 0.40, 0.05,
                  description="有限差分求净空梯度的步长"),
        ParamSpec("grad_mix", "梯度方向权重", "float", 0.55, 0.00, 1.00, 0.05,
                  description="逃逸方向中净空梯度占比（其余为最近边内法向）"),
        ParamSpec("lead_time", "封堵预判(s)", "float", 0.25, 0.00, 0.60, 0.05,
                  description="对手速度外推预判"),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.85, 0.30, 1.20, 0.05,
                  description="站错边绕回中心侧速度"),
        ParamSpec("orbit_squeeze", "orbit微前压量(m)", "float", 0.10, 0.00, 0.25, 0.02,
                  description="orbit模式到位后微前压量"),
        ParamSpec("orbit_gap", "orbit防撞间距(m)", "float", 0.80, 0.60, 1.20, 0.05,
                  description="orbit模式紧防撞间距"),
        ParamSpec("orbit_conf", "orbit判定累计(s)", "float", 1.20, 0.40, 3.00, 0.10,
                  description="切向运动累计超过该时长才判为orbit"),
        ParamSpec("dash_press", "dash惩罚压迫速度(m/s)", "float", 0.70, 0.40, 1.00, 0.05,
                  description="feint-dash惩罚态快压速度（保守更慢）"),
        ParamSpec("dash_gap", "dash惩罚防撞间距(m)", "float", 1.00, 0.70, 1.20, 0.05,
                  description="feint-dash惩罚态evasive防撞间距（保守更宽）"),
        ParamSpec("dash_speed", "dash判定对手速度(m/s)", "float", 0.80, 0.50, 1.00, 0.05,
                  description="对手朝我冲来速度超过该值判为dash（保守更高，少触发）"),
        ParamSpec("dash_safe_clear", "dash安全净空(m)", "float", 0.80, 0.40, 1.20, 0.05,
                  description="自身净空高于该值才允许dash快压惩罚（保守更高，贴边绝不快压）"),
    )

    def _reset_state(self, ctx: object) -> None:
        self._tan_ema = 0.5
        self._spd_ema = 0.3
        self._orbit_conf = 0.0
        self._dash_until = -1.0

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        guard = _grad_guard(obs, lim, float(p["safe_margin"]), float(p["guard_horizon"]),
                            face, tangent_bias=0.3,
                            eps=float(p["grad_eps"]), mix=float(p["grad_mix"]))
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.55)

        center = arena_center(obs.arena)
        rx, ry = unit(opp.pos[0] - center[0], opp.pos[1] - center[1])
        ovx, ovy = float(opp.vel[0]), float(opp.vel[1])
        spd = math.hypot(ovx, ovy)
        tan_ratio = abs(ovx * ry - ovy * rx) / (spd + 1e-6)
        ux, uy = unit(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])
        toward = -(ovx * ux + ovy * uy)
        dt = self._dt
        alpha = dt / (0.60 + dt)
        self._tan_ema += alpha * (tan_ratio - self._tan_ema)
        self._spd_ema += alpha * (spd - self._spd_ema)
        if tan_ratio > 0.78 and spd > 0.30:
            self._orbit_conf += dt
        else:
            self._orbit_conf = max(0.0, self._orbit_conf - dt * 1.5)
        if spd > p["dash_speed"] and toward > 0.40:
            self._dash_until = self._t + 0.50

        standoff = float(p["standoff"])
        press = float(p["press_speed"])
        gap = float(p["contact_gap"])
        squeeze = 0.0
        my_clear = boundary_info(obs.pos, obs.arena).signed
        if self._t < self._dash_until and my_clear > p["dash_safe_clear"]:
            press = float(p["dash_press"])
            gap = float(p["dash_gap"])
            standoff = 1.08
        elif self._orbit_conf > p["orbit_conf"]:
            gap = float(p["orbit_gap"])
            squeeze = float(p["orbit_squeeze"])
            standoff = 1.10

        contact = contact_guard(obs, lim, gap=gap, horizon=0.20, face_point=opp.pos)
        if contact is not None:
            return contact

        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        if info.signed > 0.05:
            out = unit(info.closest[0] - predict[0], info.closest[1] - predict[1])
        else:
            out = unit(predict[0] - center[0], predict[1] - center[1])

        press_point = (predict[0] - out[0] * standoff, predict[1] - out[1] * standoff)
        rel_x = obs.pos[0] - predict[0]
        rel_y = obs.pos[1] - predict[1]
        if rel_x * out[0] + rel_y * out[1] > 0.15:
            detour = (predict[0] - out[0] * (standoff + 1.40),
                      predict[1] - out[1] * (standoff + 1.40))
            return drive_to_point(obs, detour, lim, p["recenter_speed"],
                                  arrive_radius=0.25, face_point=opp.pos)

        intent = endgame_intent(obs, 10.0)
        speed = press * (1.0 + 0.35 * max(0.0, intent))
        dist_to_press = math.hypot(press_point[0] - obs.pos[0], press_point[1] - obs.pos[1])
        if dist_to_press > 0.25 or squeeze <= 1e-6:
            return drive_to_point(obs, press_point, lim, speed,
                                  arrive_radius=0.25, face_point=opp.pos)
        squeeze_pt = (predict[0] - out[0] * max(standoff - squeeze, 0.62),
                      predict[1] - out[1] * max(standoff - squeeze, 0.62))
        return drive_to_point(obs, squeeze_pt, lim, clamp(speed * 0.6, 0.15, 0.50),
                              arrive_radius=0.10, face_point=opp.pos)
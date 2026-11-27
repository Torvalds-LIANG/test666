"""Qoder 攻方向 · 自适应驱赶 HYST（凹角滞回恢复变体）。

动机（r20/r21 诊断）：balanced 全部 16 次 self_out 都在 lshape，且 min_clear≈-0.001m
（毫米级越线）、max_speed 仅 0.73~0.84、time_in_danger 8~13s、danger_entries 3~7。
凸场地 danger≈0、min_clear 0.65~0.95、零自出。→ 自出不是高速惯性 overshoot，也不是
逃逸方向错（r21 grad 改方向几乎无效：SO16→15），而是"压向边界→guard 退到刚过 margin→
立刻再压"的反复振荡，在凹角窄区累积感知/里程计漂移直到毫米级越线。

修复：边界兜底加滞回（hysteresis）。一旦 eff<margin 进入恢复态，沿净空梯度果断 ascent
（advance_face 全速 inward，speed 0.65~1.10）直到 info.signed≥margin+recover_buffer
（默认 0.65+0.35=1.0，深入开口主体）才退出恢复、恢复正常压迫。缓冲带打破振荡，
大幅降低 danger_entries/time_in_danger。只用 Observation 几何，确定性、对任意凹多边形通用。
其余参数同 balanced(press0.52+SM65+硬dash门控)。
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
    time_pressure,
    unit,
    world_velocity,
)


@register_strategy
class QoderAdaptHyst(BuiltinStrategy):
    """自适应驱赶 HYST：边界滞回恢复，凹角果断退到安全净空再压，专治 lshape 振荡自出。"""

    id = "qoder_adapt_hyst"
    name = "Qoder·自适应驱赶HYST"
    description = "balanced基础上边界兜底加滞回:触发后果断沿净空梯度退到margin+buffer(深入主体)再恢复压迫,打破凹角压-退振荡,目标清零lshape自出。"
    tags = ("plugin", "qoder", "herding", "adaptive", "balanced", "hysteresis")
    _SALT = 0x0DDE_5AFE

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.15, 0.70, 1.60, 0.05,
                  description="默认压迫间距"),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.52, 0.15, 0.90, 0.05,
                  description="默认耐心压迫速度（r19筛选0.52多基平均wr最优）"),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.90, 0.60, 1.20, 0.05,
                  description="默认预测防撞间距"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.25, 1.00, 0.05,
                  description="进入恢复态的净空阈值（滞回下沿）"),
        ParamSpec("recover_buffer", "恢复缓冲净空(m)", "float", 0.35, 0.00, 0.80, 0.05,
                  description="恢复态需退到 margin+buffer 才退出（滞回上沿，打破振荡）"),
        ParamSpec("guard_horizon", "边界预测时长(s)", "float", 0.30, 0.20, 0.70, 0.05,
                  description="进入恢复态按当前速度外推的预测时长"),
        ParamSpec("grad_eps", "净空梯度采样步长(m)", "float", 0.15, 0.05, 0.40, 0.05,
                  description="恢复 ascent 的净空梯度有限差分步长"),
        ParamSpec("recover_detour", "恢复绕对手切向量", "float", 0.80, 0.00, 1.60, 0.20,
                  description="恢复时采样 ascent±perp 候选按净空+离对手距离评分绕开对手(0=直退,仿Kimi _escape);r23筛选0.8恢复wr0.442+降碰撞"),
        ParamSpec("recover_sep_w", "恢复避对手权重", "float", 0.30, 0.00, 2.00, 0.10,
                  description="恢复候选评分中离对手距离的权重(净空权重恒3.0);提高→恢复绕对手更远→降恢复期碰撞"),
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
        ParamSpec("endgame_surge", "收尾增压系数", "float", 0.35, 0.00, 1.00, 0.05,
                  description="最后10s压迫速度增压 speed=press*(1+surge*intent);提高→收尾更猛逼opp_out转化超时平局,需验证不增自出"),
        ParamSpec("surge_ungated", "收尾增压无视比分", "float", 0.0, 0.0, 1.0, 1.0,
                  description="1=用time_pressure替代endgame_intent(平分末段也增压,绕过比分门控);0=默认只在落后时增压"),
    )

    def _reset_state(self, ctx: object) -> None:
        self._tan_ema = 0.5
        self._spd_ema = 0.3
        self._orbit_conf = 0.0
        self._dash_until = -1.0
        self._recovering = False

    def _hyst_guard(self, obs: Observation, lim, p, face) -> Action | None:
        arena = obs.arena
        info = boundary_info(obs.pos, arena)
        own = world_velocity(obs)
        px, py = float(obs.pos[0]), float(obs.pos[1])
        horizon = float(p["guard_horizon"])
        pred = (px + own[0] * horizon, py + own[1] * horizon)
        eff = min(info.signed, arena.signed_clearance(pred))
        margin = float(p["safe_margin"])
        target = margin + float(p["recover_buffer"])
        if not self._recovering:
            if eff >= margin:
                return None
            self._recovering = True
        if info.signed >= target:
            self._recovering = False
            return None
        eps = float(p["grad_eps"])
        gx = arena.signed_clearance((px + eps, py)) - arena.signed_clearance((px - eps, py))
        gy = arena.signed_clearance((px, py + eps)) - arena.signed_clearance((px, py - eps))
        gn = math.hypot(gx, gy)
        if gn > 1e-6:
            dx, dy = gx / gn, gy / gn
        else:
            dx, dy = info.inward
        if info.signed < 0.0:
            cx, cy = arena_center(arena)
            tx, ty = unit(cx - px, cy - py)
            dx, dy = unit(0.3 * dx + 0.7 * tx, 0.3 * dy + 0.7 * ty)
        detour = float(p["recover_detour"])
        if detour > 1e-6 and face is not None:
            perp_x, perp_y = -dy, dx
            best = None
            for w in (0.0, detour, -detour):
                cx2, cy2 = unit(dx + w * perp_x, dy + w * perp_y)
                fut = (px + cx2 * 0.65, py + cy2 * 0.65)
                clr = arena.signed_clearance(fut)
                sep = math.hypot(fut[0] - face[0], fut[1] - face[1])
                score = 3.0 * clr + float(p["recover_sep_w"]) * min(sep, 2.0)
                if best is None or score > best[0]:
                    best = (score, cx2, cy2)
            dx, dy = best[1], best[2]
        urgency = clamp((target - info.signed) / max(target, 1e-6), 0.0, 1.0)
        speed = min(1.10, 0.65 + 0.45 * urgency)
        return action_from_world(obs, (dx * speed, dy * speed), lim, advance_face=True)

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        guard = self._hyst_guard(obs, lim, p, face)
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
        if float(p["surge_ungated"]) > 0.5:
            intent = time_pressure(obs, 10.0)
        speed = press * (1.0 + float(p["endgame_surge"]) * max(0.0, intent))
        dist_to_press = math.hypot(press_point[0] - obs.pos[0], press_point[1] - obs.pos[1])
        if dist_to_press > 0.25 or squeeze <= 1e-6:
            return drive_to_point(obs, press_point, lim, speed,
                                  arrive_radius=0.25, face_point=opp.pos)
        squeeze_pt = (predict[0] - out[0] * max(standoff - squeeze, 0.62),
                      predict[1] - out[1] * max(standoff - squeeze, 0.62))
        return drive_to_point(obs, squeeze_pt, lim, clamp(speed * 0.6, 0.15, 0.50),
                              arrive_radius=0.10, face_point=opp.pos)
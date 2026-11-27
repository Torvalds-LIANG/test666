"""Qoder 攻方向 · 自适应驱赶 SAFE（宁可平不要输的保守变体）。

按裁判第二阶段指令预留：与 qoder_adapt 完全同几何/同在线分类/同压迫速度，
仅两处保守化，目标是在多 seed_base 上把负场/自出界压到最低，接受更多平局：
1. 边界回中更强：safe_margin 0.65（r16 验证负场最少的保守净空）；
2. dash 门控更严：dash_safe_clear 0.80（远离边界才允许快压）+ dash_speed 0.80（只惩罚极快冲撞）
   + dash_press 0.70 / dash_gap 1.00（快压更慢、躲闪更宽）。
其余参数与 qoder_adapt 一致（press 0.55 / gap 0.90 / orbit_squeeze 0.10），避免过度保守致被动挨打。
分类只用 Observation，确定性、可复现。专为"宁可平不要输"场景。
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
class QoderAdaptSafe(BuiltinStrategy):
    """自适应驱赶 SAFE：保守 dash 门控 + 强边界回中，宁可平不要输。"""

    id = "qoder_adapt_safe"
    name = "Qoder·自适应驱赶SAFE"
    description = "自适应驱赶的保守变体：更严 dash 门控与更强边界回中，多 seed_base 上压低负场/自出界，接受更多平局。"
    tags = ("plugin", "qoder", "herding", "adaptive", "safe")
    _SALT = 0x0DDE_5AFE

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.15, 0.70, 1.60, 0.05,
                  description="默认压迫间距"),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.55, 0.15, 0.90, 0.05,
                  description="默认耐心压迫速度（与adapt一致，避免过保守被动）"),
        ParamSpec("contact_gap", "防撞间距(m)", "float", 0.90, 0.60, 1.20, 0.05,
                  description="默认预测防撞间距"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.65, 0.25, 1.00, 0.05,
                  description="自身净空低于该值回场自保（保守更高；r16验证SM65负场最少）"),
        ParamSpec("guard_horizon", "边界预测时长(s)", "float", 0.30, 0.20, 0.70, 0.05,
                  description="边界兜底按当前速度外推的预测时长（默认0.30）"),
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

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3,
                               horizon=float(p["guard_horizon"]))
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.55)

        # ---- 在线行为分类（只用认知数据）----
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

        # ---- 模式选择 ----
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
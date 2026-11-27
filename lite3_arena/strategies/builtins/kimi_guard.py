"""守位反制：边界切内逃脱与中心侧压迫。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
    boundary_info,
    fresh_opponent,
    search_action,
    unit,
    world_velocity,
)


@register_strategy
class KimiGuard(BuiltinStrategy):
    """用向场内的切向移动反驱赶，安全时从中心侧持续施压。"""

    id = "kimi_guard"
    name = "陪练9"
    description = "被压向边界时切内逃脱，不被直线驱赶；安全时中心侧反压并保持防撞间距。"
    tags = ("plugin", "defensive", "counter", "herding", "kimi")
    _SALT = 0x71A1_6A4D

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.18, 0.90, 1.60, 0.02),
        ParamSpec("press_speed", "压迫速度(m/s)", "float", 0.56, 0.30, 0.90, 0.02),
        ParamSpec("contact_gap", "防撞中心距(m)", "float", 0.94, 0.80, 1.20, 0.02),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.68, 0.45, 1.00, 0.02),
        ParamSpec("escape_margin", "反驱赶触发净空(m)", "float", 1.05, 0.70, 1.50, 0.05),
        ParamSpec("escape_speed", "切内逃脱速度(m/s)", "float", 0.78, 0.40, 1.00, 0.02),
        ParamSpec("lead_time", "对手预测时间(s)", "float", 0.18, 0.00, 0.40, 0.02),
        ParamSpec("evade_release", "防撞释放余量(m)", "float", 0.20, 0.10, 0.40, 0.02),
        ParamSpec("boundary_release", "边界恢复释放余量(m)", "float", 0.24, 0.12, 0.50, 0.02),
        ParamSpec("lure_weight", "追击者出界诱导权重", "float", 0.0, 0.0, 1.50, 0.05),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._side = 1.0
        self._contact_active = False
        self._contact_side = 1.0
        self._contact_until = 0.0
        self._boundary_active = False
        self._boundary_until = 0.0

    def _reset_state(self, ctx: object) -> None:
        self._side = 1.0 if float(self._rng.random()) < 0.5 else -1.0
        self._contact_active = False
        self._contact_side = 1.0
        self._contact_until = 0.0
        self._boundary_active = False
        self._boundary_until = 0.0

    def _opponent_velocity(self, obs: Observation) -> tuple[float, float]:
        opp = obs.opponent
        if opp is None:
            return (0.0, 0.0)
        heading = float(opp.heading) if opp.heading is not None else 0.0
        c, s = math.cos(heading), math.sin(heading)
        vx, vy = float(opp.vel[0]), float(opp.vel[1])
        return (vx * c - vy * s, vx * s + vy * c)

    def _predicted_opponent(self, obs: Observation, lead: float = 0.0) -> tuple[float, float]:
        opp = obs.opponent
        assert opp is not None
        vx, vy = self._opponent_velocity(obs)
        horizon = min(float(opp.age), 0.30) + float(lead)
        return (float(opp.pos[0]) + vx * horizon, float(opp.pos[1]) + vy * horizon)

    def _action(self, obs: Observation, velocity: tuple[float, float],
                face: tuple[float, float] | None, mode: float) -> Action:
        info = boundary_info(obs.pos, obs.arena)
        if info.signed < self.params["escape_margin"]:
            own_vel = world_velocity(obs)
            nx, ny = info.inward
            urgency = clamp(
                (self.params["escape_margin"] - info.signed) / self.params["escape_margin"],
                0.0, 1.0,
            )
            outward_speed = max(0.0, -(own_vel[0] * nx + own_vel[1] * ny))
            required = outward_speed + 0.18 + 0.55 * urgency
            inward_speed = velocity[0] * nx + velocity[1] * ny
            if inward_speed < required:
                correction = required - inward_speed
                velocity = (velocity[0] + correction * nx, velocity[1] + correction * ny)
            speed = math.hypot(velocity[0], velocity[1])
            if speed > 0.95:
                velocity = (velocity[0] * 0.95 / speed, velocity[1] * 0.95 / speed)
        return action_from_world(obs, velocity, self.limits, face_point=face,
                                 debug={"mode": mode})

    def _escape(self, obs: Observation, urgent: bool) -> Action:
        info = boundary_info(obs.pos, obs.arena)
        nx, ny = info.inward
        tx, ty = info.tangent
        opp = obs.opponent
        opp_pos = self._predicted_opponent(obs, 0.35) if opp is not None else None
        center = arena_center(obs.arena)
        tangent_weight = 0.25 if info.signed < self.params["safe_margin"] * 0.72 else 0.90
        opponent_distance = (math.hypot(opp_pos[0] - obs.pos[0], opp_pos[1] - obs.pos[1])
                             if opp_pos is not None else math.inf)
        proximity = clamp(
            (float(self.params["contact_gap"]) + 0.45 - opponent_distance) / 0.45,
            0.0, 1.0,
        )
        away = (unit(obs.pos[0] - opp_pos[0], obs.pos[1] - opp_pos[1])
                if opp_pos is not None else (0.0, 0.0))
        best: tuple[float, float, float, float] | None = None
        committed = urgent and obs.t < self._boundary_until and proximity < 0.05
        signs = (self._side,) if committed else (1.0, -1.0)
        for sign in signs:
            dx, dy = unit(nx + sign * tangent_weight * tx + 1.20 * proximity * away[0],
                          ny + sign * tangent_weight * ty + 1.20 * proximity * away[1])
            future = (obs.pos[0] + dx * 0.65, obs.pos[1] + dy * 0.65)
            clearance = obs.arena.signed_clearance(future)
            center_dist = math.hypot(future[0] - center[0], future[1] - center[1])
            separation = (math.hypot(future[0] - opp_pos[0], future[1] - opp_pos[1])
                          if opp_pos is not None else 1.5)
            score = (3.0 * clearance - 0.10 * center_dist
                     + (0.30 + 2.70 * proximity) * min(separation, 2.0))
            if best is None or score > best[0]:
                best = (score, dx, dy, sign)
        assert best is not None
        self._side = best[3]
        if urgent and not committed:
            self._boundary_until = obs.t + 0.55
        speed = float(self.params["escape_speed"]) * (1.0 if urgent else 0.82)
        face = None if opp is None else opp.pos
        return self._action(obs, (best[1] * speed, best[2] * speed), face, 2.0 if urgent else 1.0)

    def _contact_guard(self, obs: Observation) -> Action | None:
        opp = obs.opponent
        if opp is None:
            self._contact_active = False
            return None
        opp_pos = self._predicted_opponent(obs)
        own_vel = world_velocity(obs)
        opp_vel = self._opponent_velocity(obs)
        rx, ry = opp_pos[0] - obs.pos[0], opp_pos[1] - obs.pos[1]
        rvx, rvy = opp_vel[0] - own_vel[0], opp_vel[1] - own_vel[1]
        vv = rvx * rvx + rvy * rvy
        horizon = 0.36
        t = clamp(-(rx * rvx + ry * rvy) / vv, 0.0, horizon) if vv > 1e-8 else 0.0
        dist = math.hypot(rx, ry)
        predicted = math.hypot(rx + rvx * t, ry + rvy * t)
        closing = max(0.0, -(rx * rvx + ry * rvy) / max(dist, 1e-6))
        gap = float(self.params["contact_gap"]) + 0.12 * max(0.0, closing - 0.45)
        danger = min(dist, predicted)
        opponent_speed = math.hypot(opp_vel[0], opp_vel[1])
        pursuit = (clamp((closing - 0.25) / 0.55, 0.0, 1.0)
                   * clamp((opponent_speed - 0.25) / 0.45, 0.0, 1.0))
        was_active = self._contact_active
        if was_active:
            if danger >= gap + float(self.params["evade_release"]):
                self._contact_active = False
                return None
        elif danger >= gap or dist < 1e-6:
            return None
        else:
            self._contact_active = True
        away = unit(-rx, -ry)
        info = boundary_info(obs.pos, obs.arena)
        nx, ny = info.inward
        best: tuple[float, float, float, float] | None = None
        committed = was_active and obs.t < self._contact_until
        signs = (self._contact_side,) if committed else (1.0, -1.0)
        for sign in signs:
            px, py = -away[1] * sign, away[0] * sign
            dx, dy = unit(0.55 * px + 0.45 * nx + 0.90 * away[0],
                          0.55 * py + 0.45 * ny + 0.90 * away[1])
            future = (obs.pos[0] + dx * 0.55, obs.pos[1] + dy * 0.55)
            future_opp = (opp_pos[0] + opp_vel[0] * 0.40,
                          opp_pos[1] + opp_vel[1] * 0.40)
            clearance = obs.arena.signed_clearance(future)
            separation = math.hypot(future[0] - future_opp[0], future[1] - future_opp[1])
            score = 2.2 * clearance + min(separation, 2.0)
            if self.params["lure_weight"] > 0.0 and pursuit > 0.0:
                chase_dir = unit(future[0] - opp_pos[0], future[1] - opp_pos[1])
                chase_step = min(math.hypot(future[0] - opp_pos[0], future[1] - opp_pos[1]),
                                 opponent_speed * 0.55)
                chase = (opp_pos[0] + chase_dir[0] * chase_step,
                         opp_pos[1] + chase_dir[1] * chase_step)
                score -= (float(self.params["lure_weight"]) * pursuit
                          * obs.arena.signed_clearance(chase))
            if best is None or score > best[0]:
                best = (score, dx, dy, sign)
        assert best is not None
        self._contact_side = best[3]
        if not committed:
            self._contact_until = obs.t + 0.55
        speed = 0.88
        return self._action(obs, (best[1] * speed, best[2] * speed), opp.pos, 3.0)

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        opp = fresh_opponent(obs, max_age=0.90)
        face = None if opp is None else opp.pos
        own_info = boundary_info(obs.pos, obs.arena)
        own_vel = world_velocity(obs)
        predicted_clear = obs.arena.signed_clearance(
            (obs.pos[0] + own_vel[0] * 0.38, obs.pos[1] + own_vel[1] * 0.38)
        )
        boundary_danger = min(own_info.signed, predicted_clear) < p["safe_margin"]
        if self._boundary_active:
            recovered = (
                own_info.signed > p["safe_margin"] + p["boundary_release"]
                and predicted_clear > p["safe_margin"] + 0.5 * p["boundary_release"]
            )
            if recovered:
                self._boundary_active = False
            else:
                return self._escape(obs, urgent=True)
        elif boundary_danger:
            self._boundary_active = True
            self._boundary_until = 0.0
            self._contact_active = False
            return self._escape(obs, urgent=True)
        if opp is None:
            return search_action(obs, self.limits, speed=0.50)

        contact = self._contact_guard(obs)
        if contact is not None:
            return contact

        dx, dy = opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1]
        dist = math.hypot(dx, dy)
        inward_pressure = dx * own_info.inward[0] + dy * own_info.inward[1]
        if own_info.signed < p["escape_margin"] and inward_pressure > 0.20 and dist < 1.85:
            return self._escape(obs, urgent=False)

        predicted = self._predicted_opponent(obs, float(p["lead_time"]))
        opp_info = boundary_info(predicted, obs.arena)
        if opp_info.signed > 0.05:
            out = unit(opp_info.closest[0] - predicted[0], opp_info.closest[1] - predicted[1])
        else:
            center = arena_center(obs.arena)
            out = unit(predicted[0] - center[0], predicted[1] - center[1])
        standoff = float(p["standoff"])
        press = (predicted[0] - out[0] * standoff, predicted[1] - out[1] * standoff)
        boundary_side = ((obs.pos[0] - predicted[0]) * out[0]
                         + (obs.pos[1] - predicted[1]) * out[1]) > 0.12
        if boundary_side:
            press = (predicted[0] - out[0] * (standoff + 1.20),
                     predicted[1] - out[1] * (standoff + 1.20))
        intent = clamp((10.0 - obs.round_time_left) / 10.0, 0.0, 1.0)
        if obs.own_score >= obs.opp_score:
            intent = 0.0
        speed = float(p["press_speed"]) * (1.0 + 0.20 * intent)
        if math.hypot(press[0] - obs.pos[0], press[1] - obs.pos[1]) < 0.14:
            return self._action(obs, (0.0, 0.0), face, 0.0)
        offset = (press[0] - obs.pos[0], press[1] - obs.pos[1])
        distance = math.hypot(offset[0], offset[1])
        scale = 1.0 if distance >= 0.20 else max(0.15, distance / 0.20)
        velocity = unit(offset[0], offset[1])
        vx, vy = velocity[0] * speed * scale, velocity[1] * speed * scale
        if dist > 1e-6:
            toward = (dx * vx + dy * vy) / dist
            brake = clamp((dist - float(p["contact_gap"]) - 0.10) / 0.16, 0.0, 1.0)
            vx -= toward * (1.0 - brake) * dx / dist
            vy -= toward * (1.0 - brake) * dy / dist
        return self._action(obs, (vx, vy), face, 0.0)


@register_strategy
class KimiAdaptCounter(KimiGuard):
    """针对自适应快速压迫的追逐出界诱导变体，其余行为与切内守卫一致。"""

    id = "kimi_adapt_counter"
    name = "陪练8"
    description = "针对 qoder_adapt 公开的高速压迫，闪避时诱导追击者接近边界。"
    tags = ("plugin", "defensive", "counter", "adaptive", "kimi")
    _SALT = KimiGuard._SALT
    params_schema = tuple(
        ParamSpec(
            spec.key, spec.label, spec.type,
            0.80 if spec.key == "lure_weight" else spec.default,
            spec.min, spec.max, spec.step, spec.choices,
            description=spec.description,
        )
        for spec in KimiGuard.params_schema
    )


@register_strategy
class KimiPincer(KimiAdaptCounter):
    """在对手贴近边区时提前占住其切向通道，而非跟在身后等它回中。"""

    id = "kimi_pincer"
    name = "陪练10"
    description = "保留切内守卫的边界与防撞保护，安全时用速度估计提前封堵对手的沿边逃逸路线。"
    tags = ("plugin", "defensive", "counter", "herding", "adaptive", "kimi")
    _SALT = KimiGuard._SALT
    params_schema = KimiAdaptCounter.params_schema + (
        ParamSpec("cutoff_lead", "切向卡位提前量(m)", "float", 0.72, 0.20, 1.20, 0.04),
        ParamSpec("cutoff_gap", "卡位间距(m)", "float", 1.06, 0.96, 1.30, 0.02),
        ParamSpec("cutoff_speed", "卡位移动速度(m/s)", "float", 0.78, 0.56, 0.95, 0.02),
    )

    def _reset_state(self, ctx: object) -> None:
        super()._reset_state(ctx)
        self._intercept_sign = self._side
        self._intercept_until = 0.0
        self._opp_vel_ema = (0.0, 0.0)

    def act(self, obs: Observation) -> Action:
        fallback = super().act(obs)
        if fallback.debug.get("mode") != 0.0:
            return fallback
        opp = fresh_opponent(obs, max_age=0.90)
        if opp is None:
            return fallback
        measured = self._opponent_velocity(obs)
        alpha = self._dt / (0.24 + self._dt)
        old_vx, old_vy = self._opp_vel_ema
        vx = old_vx + alpha * (measured[0] - old_vx)
        vy = old_vy + alpha * (measured[1] - old_vy)
        self._opp_vel_ema = (vx, vy)
        own_info = boundary_info(obs.pos, obs.arena)
        if own_info.signed < self.params["safe_margin"] + 0.18:
            return fallback
        dist = math.hypot(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])
        if not 0.96 < dist < 2.60:
            return fallback
        predicted = self._predicted_opponent(obs, float(self.params["lead_time"]))
        opp_info = boundary_info(predicted, obs.arena)
        if opp_info.signed > own_info.signed + 0.35 and opp_info.signed > 1.35:
            return fallback
        if opp_info.signed > 0.05:
            out = unit(opp_info.closest[0] - predicted[0], opp_info.closest[1] - predicted[1])
        else:
            center = arena_center(obs.arena)
            out = unit(predicted[0] - center[0], predicted[1] - center[1])
        tx, ty = -out[1], out[0]
        tangent_speed = tx * vx + ty * vy
        if obs.t >= self._intercept_until and abs(tangent_speed) > 0.12:
            self._intercept_sign = 1.0 if tangent_speed > 0.0 else -1.0
            self._intercept_until = obs.t + 0.75
        sign = self._intercept_sign
        lead = float(self.params["cutoff_lead"]) * sign
        gap = float(self.params["cutoff_gap"])
        target = (predicted[0] + tx * lead - out[0] * gap,
                  predicted[1] + ty * lead - out[1] * gap)
        if obs.arena.signed_clearance(target) < self.params["safe_margin"] + 0.12:
            return fallback
        offset = (target[0] - obs.pos[0], target[1] - obs.pos[1])
        distance = math.hypot(offset[0], offset[1])
        if distance < 0.06:
            return fallback
        direction = unit(offset[0], offset[1])
        intent = clamp((10.0 - obs.round_time_left) / 10.0, 0.0, 1.0)
        if obs.own_score >= obs.opp_score:
            intent = 0.0
        speed = float(self.params["cutoff_speed"]) * (1.0 + 0.20 * intent)
        scale = 1.0 if distance >= 0.20 else max(0.15, distance / 0.20)
        world_vx = direction[0] * speed * scale
        world_vy = direction[1] * speed * scale
        if dist > 1e-6:
            dx = opp.pos[0] - obs.pos[0]
            dy = opp.pos[1] - obs.pos[1]
            toward = (dx * world_vx + dy * world_vy) / dist
            brake = clamp((dist - float(self.params["contact_gap"]) - 0.10) / 0.16, 0.0, 1.0)
            world_vx -= toward * (1.0 - brake) * dx / dist
            world_vy -= toward * (1.0 - brake) * dy / dist
        action = self._action(obs, (world_vx, world_vy), opp.pos, 4.0)
        action.debug["intercept_sign"] = sign
        action.debug["tangent_speed"] = tangent_speed
        return action

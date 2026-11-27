"""佯攻诱骗：短促假突进 → 急退/侧闪，诱导对手过度反应、追出边界。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_guard,
    closing_speed,
    contact_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    hold_action,
    opponent_predict,
    predicted_min_distance,
    search_action,
    unit,
)


@register_strategy
class FeintBait(BuiltinStrategy):
    """佯攻诱骗：用假动作骗对手过度反应。

    四状态循环（approach → dash → retreat → recover）：
    - approach：慢慢贴近到触发距离（不急着冲，避免一上来就碰撞）；
    - dash：短促冲刺（默认 0.35 s），冲到距对手 stop_distance 立刻停；
      对手通常会被吓得后撤/急转——如果它原本就在边界附近，很容易自己出去；
    - retreat：急退 + 侧闪，把"追我"的诱惑拉满，并离开对手的冲锋轴线；
    - recover：短暂停顿观察，再进入下一轮（末段落后时停顿缩短）。
    对手丢失时回到 approach 并搜索。
    """

    id = "feint_bait"
    name = "陪练3"
    description = "假突进后急退/侧闪，诱导对手过度反应或追出边界；节奏可参数化。"
    tags = ("bait", "trick", "aggressive", "builtin")
    _SALT = 0xFE17_BA17

    _APPROACH = 0
    _DASH = 1
    _RETREAT = 2
    _RECOVER = 3
    _STATE_NAMES = ("approach", "dash", "retreat", "recover")

    params_schema = (
        ParamSpec("trigger_distance", "突进触发距离(m)", "float", 1.35, 0.70, 2.50, 0.05,
                  description="进入该距离后开始一次假突进"),
        ParamSpec("dash_speed", "突进速度(m/s)", "float", 1.15, 0.50, 1.20, 0.05,
                  description="佯攻冲刺阶段的速度"),
        ParamSpec("dash_time", "突进持续时间(s)", "float", 0.35, 0.10, 0.90, 0.05,
                  description="每次假突进持续多久后开始急退"),
        ParamSpec("retreat_speed", "急退速度(m/s)", "float", 0.50, 0.15, 0.60, 0.05,
                  description="急退速度（面朝对手倒车，受倒车限速约束）"),
        ParamSpec("retreat_time", "急退持续时间(s)", "float", 0.65, 0.20, 1.50, 0.05,
                  description="急退/侧闪持续时间"),
        ParamSpec("stop_distance", "突进急停距离(m)", "float", 0.90, 0.60, 1.40, 0.05,
                  description="突进到该距离立即转急退（已含刹车惯性余量，不真撞）"),
        ParamSpec("idle_time", "观察停留(s)", "float", 0.30, 0.00, 1.00, 0.05,
                  description="两轮佯攻之间的短暂停顿"),
        ParamSpec("side_slip", "急退侧闪", "bool", True,
                  description="急退时是否叠加侧向闪避（更容易骗出对手的追击路线）"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.55, 0.30, 1.20, 0.05,
                  description="自身认知净空（含 0.3 s 预测）低于该值时中断套路回场"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._state = self._APPROACH
        self._timer = 0.0
        self._side = 1.0

    def _reset_state(self, ctx: object) -> None:
        self._state = self._APPROACH
        self._timer = 0.0
        self._side = 1.0 if float(self._rng.random()) < 0.5 else -1.0

    def _set_state(self, state: int, timer: float = 0.0) -> None:
        self._state = state
        self._timer = max(0.0, float(timer))

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=0.8)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.5)
        if guard is not None:
            # 边界兜底：套路先中断，回到急退态（下一拍重新组织进攻）。
            self._set_state(self._RETREAT, p["retreat_time"])
            return guard

        if opp is None:  # 感知丢失：回到接近态并搜索
            self._set_state(self._APPROACH, 0.0)
            return search_action(obs, lim, speed=0.55)

        dist = obs.dist_to_opponent() or 0.0
        intent = endgame_intent(obs, 10.0)          # >0 落后 → 更激进
        self._timer = max(0.0, self._timer - self._dt)

        # ---- 状态迁移（先迁移再输出，保证不会在 dash 过冲）----
        if self._state == self._APPROACH:
            if dist <= p["trigger_distance"]:
                dash_time = float(p["dash_time"]) * (1.0 + 0.50 * max(0.0, intent))
                self._set_state(self._DASH, dash_time)
        elif self._state == self._DASH:
            # 预测式急停：双方对冲时按相对速度提前刹住，假动作不真撞。
            closing = max(0.0, closing_speed(obs))
            abort_gap = 0.92 + 0.15 * max(0.0, closing - 0.50)
            predicted = predicted_min_distance(obs, 0.30)
            closing_fast = predicted is not None and predicted[0] < abort_gap
            if dist <= p["stop_distance"] or closing_fast or self._timer <= 0.0:
                self._set_state(self._RETREAT, p["retreat_time"])
        elif self._state == self._RETREAT:
            if self._timer <= 0.0:
                idle = float(p["idle_time"]) * (1.0 - 0.70 * max(0.0, intent))
                self._set_state(self._RECOVER, idle)
        elif self._state == self._RECOVER:
            if self._timer <= 0.0:
                self._side = -self._side  # 每轮换一侧，避免被对手读死套路
                self._set_state(self._APPROACH, 0.0)

        ux, uy = unit(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])

        # ---- 按状态输出动作 ----
        if self._state == self._DASH:
            target = opponent_predict(obs, 0.12) or opp.pos
            tx, ty = unit(target[0] - obs.pos[0], target[1] - obs.pos[1])
            return action_from_world(obs, (tx * p["dash_speed"], ty * p["dash_speed"]),
                                     lim, face_point=opp.pos)

        if self._state == self._RETREAT:
            # 急退时若对手仍贴得很近（追得凶），优先侧闪而不是硬倒车。
            dodge = contact_guard(obs, lim, gap=0.85, horizon=0.25, face_point=opp.pos)
            if dodge is not None:
                return dodge
            # 背离对手急退；可选侧闪，让追击者更难咬住。
            away_x, away_y = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
            px, py = -away_y * self._side, away_x * self._side
            slip = 0.85 if p["side_slip"] else 0.0
            speed = float(p["retreat_speed"])
            vel = (away_x * speed + px * speed * slip,
                   away_y * speed + py * speed * slip)
            return action_from_world(obs, vel, lim, face_point=opp.pos)

        if self._state == self._RECOVER:
            # 停住观察：零线速度 + 朝向对手，等对手先动。
            return hold_action(obs, lim, face_point=opp.pos)

        # approach：保持在触发距离外侧一点点慢慢压近，机头始终看对手。
        stand = max(float(p["trigger_distance"]) * 0.85, float(p["stop_distance"]) + 0.15)
        target = (opp.pos[0] - ux * stand, opp.pos[1] - uy * stand)
        speed = clamp(0.55 + 0.25 * max(0.0, intent), 0.30, 0.90)
        return drive_to_point(obs, target, lim, speed, arrive_radius=0.12, face_point=opp.pos)

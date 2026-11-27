"""状态机诱骗：巡视 → 贴近 → 佯攻 → 撤退 → 切边（参数化各状态阈值/持续时间）。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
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
class FsmBait(BuiltinStrategy):
    """有限状态机诱骗：五状态循环，把"套路"拆成可调参数。

    状态机（明确写出来的 5 个状态，便于调试与扩展）::

        PATROL  --看到对手/末段-->  CLOSE  --进入 feint_range-->  FEINT
        FEINT   --超时或到急停距离-->  RETREAT  --retreat_time 到-->  FLANK
        FLANK   --flank_time 到-->  CLOSE / PATROL

    - PATROL：朝对手缓慢接近并保持 FOV 扫描（对手丢失则回中心搜索）；
    - CLOSE：压到佯攻触发距离，机头始终看对手；
    - FEINT：向对手预判位置突进（假动作）；
    - RETREAT：急退 + 侧闪；
    - FLANK：沿对手侧向绕行切边，然后重新贴近。
    pressure_level 是 1/2/3 的整体速度倍率（保守/标准/激进）；
    边界净空不足时立刻回 PATROL 并回场。
    """

    id = "fsm_bait"
    name = "陪练4"
    description = "巡视→贴近→佯攻→撤退→切边五状态机；阈值与各状态持续时间均可调。"
    tags = ("bait", "fsm", "aggressive", "builtin")
    _SALT = 0xF5A_0BA17

    #: 状态常量（也用于 debug 输出）
    PATROL = 0
    CLOSE = 1
    FEINT = 2
    RETREAT = 3
    FLANK = 4
    STATE_NAMES = ("patrol", "close", "feint", "retreat", "flank")

    params_schema = (
        ParamSpec("close_range", "贴近触发距离(m)", "float", 1.70, 1.00, 2.50, 0.05,
                  description="巡视/切边状态下进入贴近状态的距离"),
        ParamSpec("feint_range", "佯攻触发距离(m)", "float", 1.05, 0.60, 1.60, 0.05,
                  description="贴近到该距离以内开始佯攻突进"),
        ParamSpec("dash_distance", "突进急停距离(m)", "float", 0.80, 0.55, 1.20, 0.05,
                  description="佯攻冲到该距离立即转入撤退"),
        ParamSpec("feint_time", "佯攻持续时间(s)", "float", 0.30, 0.10, 0.80, 0.05,
                  description="FEINT 状态最长持续时间"),
        ParamSpec("retreat_time", "撤退持续时间(s)", "float", 0.70, 0.20, 1.50, 0.05,
                  description="RETREAT 状态持续时间"),
        ParamSpec("flank_time", "切边持续时间(s)", "float", 0.90, 0.20, 1.80, 0.05,
                  description="FLANK 状态持续时间"),
        ParamSpec("flank_side", "切边方向", "choice", "auto",
                  choices=("auto", "left", "right"),
                  description="auto=每轮换边；left/right=固定方向"),
        ParamSpec("pressure_level", "压迫等级", "int", 2, 1, 3, 1,
                  description="整体速度倍率：1=保守(×0.85)，2=标准，3=激进(×1.2)"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.50, 0.30, 1.20, 0.05,
                  description="自身认知净空低于该值时中断状态机回场"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._state = self.PATROL
        self._timer = 0.0
        self._side = 1.0
        self._flank_count = 0

    def _reset_state(self, ctx: object) -> None:
        self._state = self.PATROL
        self._timer = 0.0
        self._side = 1.0 if float(self._rng.random()) < 0.5 else -1.0
        self._flank_count = 0

    # ---- 内部小工具 ----
    def _set_state(self, state: int, timer: float = 0.0) -> None:
        self._state = state
        self._timer = max(0.0, float(timer))

    def _speed_mult(self) -> float:
        return (0.85, 1.00, 1.20)[int(self.params["pressure_level"]) - 1]

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        mult = self._speed_mult()
        self._timer = max(0.0, self._timer - self._dt)

        opp = fresh_opponent(obs, max_age=0.8)
        face = None if opp is None else opp.pos
        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.4)
        if guard is not None:
            if self._state != self.PATROL:
                self._flank_count = 0
            self._set_state(self.PATROL, 0.0)
            return guard
        if opp is None:
            self._set_state(self.PATROL, 0.0)
            return search_action(obs, lim, speed=0.55)

        dist = obs.dist_to_opponent() or 0.0
        intent = endgame_intent(obs, 12.0)  # >0 落后 → 更激进
        ux, uy = unit(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])

        # ---- 状态迁移 ----
        if self._state == self.PATROL:
            if dist < float(p["close_range"]) or intent > 0.30:
                self._set_state(self.CLOSE, 0.0)
        elif self._state == self.CLOSE:
            if dist <= float(p["feint_range"]):
                feint_t = float(p["feint_time"]) * (1.0 + 0.40 * max(0.0, intent))
                self._set_state(self.FEINT, feint_t)
        elif self._state == self.FEINT:
            # 预测式提前撤退：假动作不能真撞（接近越快预留越大）。
            closing = max(0.0, closing_speed(obs))
            abort_gap = 0.92 + 0.15 * max(0.0, closing - 0.50)
            predicted = predicted_min_distance(obs, 0.30)
            closing_fast = predicted is not None and predicted[0] < abort_gap
            if self._timer <= 0.0 or dist <= float(p["dash_distance"]) or closing_fast:
                self._set_state(self.RETREAT, float(p["retreat_time"]))
        elif self._state == self.RETREAT:
            if self._timer <= 0.0:
                self._flank_count += 1
                self._set_state(self.FLANK, float(p["flank_time"]))
        else:  # FLANK
            if self._timer <= 0.0:
                if p["flank_side"] == "auto":
                    self._side = -self._side
                if dist < float(p["close_range"]):
                    self._set_state(self.CLOSE, 0.0)
                else:
                    self._set_state(self.PATROL, 0.0)

        # 巡逻/切边会从对手身边经过：预测到对冲先侧闪。
        # （贴近态由"进入佯攻"转场接管，佯攻态由上面的预测急停接管，避免三重抖动。）
        if self._state in (self.PATROL, self.FLANK, self.RETREAT):
            contact = contact_guard(obs, lim, gap=0.86, horizon=0.28, face_point=opp.pos)
            if contact is not None:
                return contact

        # ---- 按状态输出 ----
        if self._state == self.PATROL:
            # 巡视：朝对手缓慢接近（保持距离感），同时左右扫视。
            stand = max(float(p["close_range"]) * 0.95, 1.2)
            target = (opp.pos[0] - ux * stand, opp.pos[1] - uy * stand)
            act = drive_to_point(obs, target, lim, clamp(0.55 * mult, 0.20, 0.80),
                                 arrive_radius=0.20, face_point=opp.pos)
            act.wz = clamp(act.wz + 0.45 * math.sin(obs.t * 1.7), -lim.wz_max, lim.wz_max)
            return act

        if self._state == self.CLOSE:
            stand = max(float(p["feint_range"]) * 0.90, float(p["dash_distance"]) + 0.10)
            target = (opp.pos[0] - ux * stand, opp.pos[1] - uy * stand)
            return drive_to_point(obs, target, lim, clamp(0.75 * mult, 0.25, 0.95),
                                  arrive_radius=0.25, face_point=opp.pos)

        if self._state == self.FEINT:
            target = opponent_predict(obs, 0.12) or opp.pos
            tx, ty = unit(target[0] - obs.pos[0], target[1] - obs.pos[1])
            speed = clamp(1.10 * mult, 0.60, 1.20)
            return action_from_world(obs, (tx * speed, ty * speed), lim, face_point=opp.pos,
                                     debug={"state": float(self._state)})

        if self._state == self.RETREAT:
            away_x, away_y = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
            px, py = -away_y * self._side, away_x * self._side
            speed = clamp(0.55 * mult, 0.20, 0.60)
            vel = (away_x * speed + px * speed * 0.80,
                   away_y * speed + py * speed * 0.80)
            return action_from_world(obs, vel, lim, face_point=opp.pos,
                                     debug={"state": float(self._state)})

        # FLANK：绕到对手侧面切边（保持 close_range 附近），为下一次贴近找角度。
        px, py = -uy * self._side, ux * self._side
        stand = max(float(p["feint_range"]) * 0.90, 0.85)
        target = (opp.pos[0] - ux * stand + px * stand * 0.9,
                  opp.pos[1] - uy * stand + py * stand * 0.9)
        speed = clamp(0.80 * mult, 0.25, 1.00)
        if math.hypot(target[0] - obs.pos[0], target[1] - obs.pos[1]) < 0.18:
            return hold_action(obs, lim, face_point=opp.pos)
        return drive_to_point(obs, target, lim, speed, arrive_radius=0.18, face_point=opp.pos)

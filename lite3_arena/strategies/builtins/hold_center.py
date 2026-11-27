"""中心守位策略：抢占内圈、面向对手、过近侧让、危险回中。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
    arena_inradius,
    boundary_guard,
    contact_guard,
    drive_to_point,
    endgame_intent,
    fresh_opponent,
    hold_action,
    search_action,
    unit,
)


@register_strategy
class HoldCenter(BuiltinStrategy):
    """占据场地中心（内圈）的守位型策略。

    意图：中心是全场到边界距离最大的位置，占住它就等于把风险丢给对手。
    - 平时站在"安全中心"附近的守位圈内，机头始终指向对手（保持感知）；
    - 对手进入让位距离时，沿垂直方向侧移 + 后撤，避免正面碰撞（碰撞双方 0 分）；
    - 认知净空小于安全阈值时，优先回中自保；
    - 回合末段落后时，允许离开中心向对手方向前出压迫（由 aggression 控制）。
    """

    id = "hold_center"
    name = "陪练6"
    description = "占据场地中心（内圈）面向对手；距离过近时侧向让位，边界危险时回中自保。"
    tags = ("defensive", "position", "baseline", "builtin")
    _SALT = 0x10C0FFEE

    params_schema = (
        ParamSpec("hold_radius", "守位半径占比", "float", 0.25, 0.0, 0.8, 0.05,
                  description="以内切圆半径为 1 的中心守位圈；0=死守中心，0.8=贴近内圈"),
        ParamSpec("min_separation", "让位距离(m)", "float", 1.10, 0.55, 1.60, 0.05,
                  description="与对手的认知距离小于该值时侧向让位，避免碰撞"),
        ParamSpec("sidestep_speed", "让位速度(m/s)", "float", 0.45, 0.10, 0.60, 0.05,
                  description="让位时的侧移速度"),
        ParamSpec("return_speed", "回中速度(m/s)", "float", 0.70, 0.15, 1.20, 0.05,
                  description="偏离守位圈后回到中心的速度"),
        ParamSpec("aggression", "末段压迫系数", "float", 0.40, 0.0, 1.0, 0.05,
                  description="回合末段落后时离开中心、主动压迫对手的程度"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.60, 0.30, 1.20, 0.05,
                  description="认知净空（含 0.3 s 预测）低于该值时优先回中自保"),
    )

    def __init__(self, **params: float) -> None:
        super().__init__(**params)
        self._yield_side = 1.0

    def _reset_state(self, ctx: object) -> None:
        self._yield_side = 1.0

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        # 中心守位允许使用稍旧一点的对手测量（最多 1.2 s），比追踪类更耐丢帧。
        opp = fresh_opponent(obs, max_age=1.2)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face)
        if guard is not None:
            return guard

        if opp is None:  # 感知丢失：回中心并旋转搜索
            return search_action(obs, lim, speed=0.55)

        # 预测式防撞：按双方相对速度提前 0.3 s 判断，避免"贴脸才发现"。
        contact = contact_guard(obs, lim, gap=0.82, face_point=opp.pos)
        if contact is not None:
            return contact

        # 让位方向带迟滞：只有明显偏到一侧才换向，避免左右抖动。
        bearing = obs.bearing_to_opponent()
        if bearing is not None and abs(bearing) > 0.20:
            self._yield_side = 1.0 if bearing > 0.0 else -1.0

        dist = obs.dist_to_opponent()
        if dist is not None and dist < p["min_separation"]:
            # 过近：远离分量 + 垂直侧移，保持面向对手（不把屁股留给对方）。
            ux, uy = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
            px, py = -uy * self._yield_side, ux * self._yield_side
            speed = p["sidestep_speed"]
            vel = (ux * speed + px * speed, uy * speed + py * speed)
            return action_from_world(obs, vel, lim, face_point=opp.pos)

        # 极近距离的硬兜底（对手高速冲过来时侧让可能来不及）。
        contact = contact_guard(obs, lim, gap=0.70, face_point=opp.pos)
        if contact is not None:
            return contact

        center = arena_center(obs.arena)
        radius = p["hold_radius"] * arena_inradius(obs.arena)
        intent = endgame_intent(obs, 10.0)  # >0: 落后；<0: 领先

        # 守位目标：安全中心；末段落后时向对手方向前出（不超过守位圈）。
        target = center
        if intent > 0.0 and radius > 1e-6:
            toward = unit(opp.pos[0] - center[0], opp.pos[1] - center[1])
            reach = radius * p["aggression"] * intent
            target = (center[0] + toward[0] * reach, center[1] + toward[1] * reach)

        offset = math.hypot(target[0] - obs.pos[0], target[1] - obs.pos[1])
        if offset > max(0.18, radius * 0.5):
            return drive_to_point(obs, target, lim, p["return_speed"],
                                  arrive_radius=0.20, face_point=opp.pos)
        # 已占住中心：零线速度（引擎当刹车），只做朝向保持。
        return hold_action(obs, lim, face_point=opp.pos)

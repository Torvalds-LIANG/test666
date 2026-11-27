"""直线压迫策略：朝对手直线推进，脉冲式"冲刺-停顿"，高风险易碰撞。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_guard,
    closing_speed,
    contact_guard,
    endgame_intent,
    fresh_opponent,
    hold_action,
    opponent_predict,
    predicted_min_distance,
    pulse_active,
    search_action,
    unit,
)


@register_strategy
class Bulldoze(BuiltinStrategy):
    """直线压迫：最"莽"的策略，用速度和气势把对手顶向边界。

    玩法（风险自负）：
    - 默认脉冲式节奏：冲刺 ``burst_s`` 秒 → 停顿 ``rest_s`` 秒，给对手
      "他还来不来"的压力，也给自己留出修正机会；
    - 冲刺时朝对手预判位置直线推进，机头一直对着对手；
    - 与对手认知距离小于 ``stop_distance`` 时立即刹停（默认 0.85 m，
      已经预留了一阶惯性 + 30 ms 执行延迟的刹车距离；调到 0.6 m 以下
      就会真的撞上——这正是本策略高风险、可调出碰撞的玩法）；
    - 自身边界净空低于 safe_margin 时放弃冲刺回场（不主动自杀）。
    """

    id = "bulldoze"
    name = "陪练1"
    description = "朝对手直线推进的脉冲冲刺压迫；高风险易碰撞，可调冲刺/停顿节奏。"
    tags = ("aggressive", "charge", "risky", "builtin")
    _SALT = 0xB011_D0BE

    params_schema = (
        ParamSpec("speed", "冲刺速度(m/s)", "float", 1.10, 0.40, 1.20, 0.05,
                  description="冲刺阶段的前进速度"),
        ParamSpec("rhythm", "冲刺节奏", "choice", "pulse",
                  choices=("pulse", "constant"),
                  description="pulse=冲刺/停顿交替；constant=不停顿持续推进"),
        ParamSpec("burst_s", "冲刺时长(s)", "float", 0.90, 0.20, 2.00, 0.05,
                  description="每个脉冲的冲刺持续时间"),
        ParamSpec("rest_s", "停顿时长(s)", "float", 0.35, 0.10, 1.50, 0.05,
                  description="脉冲之间的停顿时间（刹车保持朝向）"),
        ParamSpec("stop_distance", "急停距离(m)", "float", 0.85, 0.55, 1.50, 0.05,
                  description="与对手小于该距离立即刹停；已含刹车惯性余量，"
                              "调到 0.6 m 以下会真的撞上（可复现对撞 bug）"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.45, 0.25, 1.00, 0.05,
                  description="自身认知净空低于该值时放弃冲刺回场"),
    )

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=0.8)
        face = None if opp is None else opp.pos

        # 自保优先：冲刺方向如果要把自己带出界就先回场。
        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.55)

        dist = obs.dist_to_opponent()
        if dist is None:
            return hold_action(obs, lim, face_point=opp.pos)

        # 已经贴到安全距离：纯刹停 + 面向对手（不再前压——缓慢蠕动会一路
        # 蹭到胶囊接触距离，是早期版本 100% 对撞的元凶）。
        if dist <= p["stop_distance"]:
            return hold_action(obs, lim, face_point=opp.pos)

        # 预测式急刹：按相对速度外推，双方对冲时提前停住（撞了双方 0 分）。
        # 接近速度越快，预留的刹车距离越大（对冲 2 m/s 时约提前 1 m 停）。
        closing = max(0.0, closing_speed(obs))
        abort_gap = 0.92 + 0.15 * max(0.0, closing - 0.50)
        predicted = predicted_min_distance(obs, 0.35)
        if predicted is not None and predicted[0] < abort_gap:
            # 光刹车会变成"站桩靶"：对方冲过来时侧闪，保持不被撞出去。
            dodge = contact_guard(obs, lim, gap=0.85, horizon=0.30, face_point=opp.pos)
            return dodge if dodge is not None else hold_action(obs, lim, face_point=opp.pos)

        # 末段落后时减少停顿、加大冲刺压力。
        intent = endgame_intent(obs, 10.0)
        rest = float(p["rest_s"]) * (1.0 - 0.60 * max(0.0, intent))
        active = (p["rhythm"] == "constant") or pulse_active(
            obs.t, float(p["burst_s"]), rest,
            offset=float(p["burst_s"]),  # 开局先蓄力一个停顿，不抢跑
        )
        if not active:
            dodge = contact_guard(obs, lim, gap=0.85, horizon=0.30, face_point=opp.pos)
            return dodge if dodge is not None else hold_action(obs, lim, face_point=opp.pos)

        target = opponent_predict(obs, 0.15) or opp.pos
        ux, uy = unit(target[0] - obs.pos[0], target[1] - obs.pos[1])
        speed = float(p["speed"]) * (1.0 + 0.10 * max(0.0, intent))
        return action_from_world(obs, (ux * speed, uy * speed), lim, face_point=opp.pos)

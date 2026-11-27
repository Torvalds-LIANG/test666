"""驱赶出界：站在中心一侧逼近，把对手往最近的边界外侧挤压（不接触）。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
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
class HerdEdge(BuiltinStrategy):
    """驱赶出界（herding）：靠站位把对手"挤"向边界，而不是撞出去。

    核心几何：
    - 找到对手最近的边界点，得到"外侧"方向 ``out``；
    - 压迫站位 = 对手位置 - out × standoff，即站在对手与场地中心之间；
    - 始终朝这个"对手背后的位置"移动：对手往哪退，压迫点就跟到哪，
      等于一步步把它往墙边逼（不接触，避免双方 0 分的碰撞）；
    - 如果我跑到了对手的"边界侧"（会把对手往场内赶），先绕回中心侧；
    - 自身贴边时放弃压迫、回场自保。
    """

    id = "herd_edge"
    name = "陪练5"
    description = "从中心一侧逼近，把对手向最近的边界外侧挤压（不接触的站位压迫）。"
    tags = ("positional", "herding", "control", "builtin")
    _SALT = 0x4E3D_ED6E

    params_schema = (
        ParamSpec("standoff", "压迫间距(m)", "float", 1.10, 0.70, 1.60, 0.05,
                  description="保持在与对手 standoff 的距离上施压，不接触"),
        ParamSpec("press_speed", "压迫推进速度(m/s)", "float", 0.55, 0.15, 0.90, 0.05,
                  description="追逐压迫站位点的速度（越大压迫越紧）"),
        ParamSpec("lead_time", "封堵预判时间(s)", "float", 0.25, 0.00, 0.60, 0.05,
                  description="按对手速度提前领跑，封住其逃跑路线"),
        ParamSpec("recenter_speed", "绕回中心侧速度(m/s)", "float", 0.85, 0.30, 1.20, 0.05,
                  description="发现自己站错边时绕回中心侧的速度"),
        ParamSpec("squeeze", "贴身压缩量(m)", "float", 0.10, 0.00, 0.25, 0.02,
                  description="到位后向对手方向再前压的极小距离"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.50, 0.25, 1.00, 0.05,
                  description="自身认知净空（含 0.3 s 预测）低于该值时放弃压迫回场"),
    )

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=1.0)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face, tangent_bias=0.3)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.55)

        # 预测式防撞：只挡"对方冲我来"的情况（正常 0.55 m/s 压迫不会触发）。
        contact = contact_guard(obs, lim, gap=0.76, horizon=0.20, face_point=opp.pos)
        if contact is not None:
            return contact

        center = arena_center(obs.arena)
        # 对手预判位置：补偿感知延迟，提前卡位。
        predict = opponent_predict(obs, p["lead_time"]) or opp.pos
        info = boundary_info(predict, obs.arena)
        if info.signed > 0.05:
            # 外侧 = 从对手指向最近边界点的方向（CCW 场地的最近边法向的反方向）。
            out = unit(info.closest[0] - predict[0], info.closest[1] - predict[1])
        else:  # 认知位置已在场外/贴边：用"中心→对手"方向当外侧
            out = unit(predict[0] - center[0], predict[1] - center[1])

        standoff = float(p["standoff"])
        press_point = (predict[0] - out[0] * standoff, predict[1] - out[1] * standoff)
        # 我相对对手的"边界侧"分量：>0 说明我在边界那一侧，压迫方向反了。
        rel_x = obs.pos[0] - predict[0]
        rel_y = obs.pos[1] - predict[1]
        on_boundary_side = (rel_x * out[0] + rel_y * out[1]) > 0.15

        if on_boundary_side:
            # 先沿外圈绕回中心侧：目标点比正常压迫点更深地退向场内。
            detour = (predict[0] - out[0] * (standoff + 1.40),
                      predict[1] - out[1] * (standoff + 1.40))
            return drive_to_point(obs, detour, lim, p["recenter_speed"],
                                  arrive_radius=0.25, face_point=opp.pos)

        intent = endgame_intent(obs, 10.0)  # 末段落后时加速挤压
        speed = float(p["press_speed"]) * (1.0 + 0.35 * max(0.0, intent))
        dist_to_press = math.hypot(press_point[0] - obs.pos[0],
                                   press_point[1] - obs.pos[1])
        if dist_to_press > 0.25:
            return drive_to_point(obs, press_point, lim, speed,
                                  arrive_radius=0.25, face_point=opp.pos)

        # 已占住压迫位：向对手方向做 squeeze 级别的微小前压（仍保持 standoff 安全距离）。
        squeeze_pt = (predict[0] - out[0] * max(standoff - p["squeeze"], 0.62),
                      predict[1] - out[1] * max(standoff - p["squeeze"], 0.62))
        return drive_to_point(obs, squeeze_pt, lim, clamp(speed * 0.6, 0.15, 0.50),
                              arrive_radius=0.10, face_point=opp.pos)

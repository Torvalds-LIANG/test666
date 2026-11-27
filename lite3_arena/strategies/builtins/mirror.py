"""镜像策略：复制/镜像对手的运动，用来测试对手是否会被"跟随"激怒。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    arena_center,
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
class Mirror(BuiltinStrategy):
    """镜像 / 跟随策略：把对手的动作"反射"回来。

    三种模式（mode）：
    - ``mirror``：以场地质心做点对称——对手往哪走，我就走到它的对称位置，
      两狗始终关于中心镜像；
    - ``follow``：复制对手的速度方向（平行跟随），并保持 hold_distance；
    - ``opposite``：复制对手速度的反方向（它进我退）。
    face_mode 决定机头朝对手还是朝运动方向。这类策略常用于测试
    对手是否会被"被跟随/被镜像"激化而出现过度反应（例如 panic_evader）。
    """

    id = "mirror"
    name = "陪练11"
    description = "复制或镜像对手的运动（对称/跟随/反向），测试对手是否被跟刺激怒。"
    tags = ("tool", "follow", "experimental", "builtin")
    _SALT = 0x3141_5926

    params_schema = (
        ParamSpec("mode", "镜像模式", "choice", "mirror",
                  choices=("mirror", "follow", "opposite"),
                  description="mirror=关于场地中心点对称；follow=同向跟随；opposite=反向"),
        ParamSpec("gain", "运动增益", "float", 0.90, 0.30, 1.50, 0.05,
                  description="复制对手速度的倍数（越大反应越夸张）"),
        ParamSpec("hold_distance", "跟随距离(m)", "float", 1.20, 0.60, 2.50, 0.05,
                  description="follow/opposite 模式下尽量保持的间距"),
        ParamSpec("face_mode", "机头朝向", "choice", "opponent",
                  choices=("opponent", "motion"),
                  description="opponent=始终看向对手；motion=看向自己的运动方向"),
        ParamSpec("endgame_boost", "末段增益", "float", 0.20, 0.00, 0.60, 0.05,
                  description="回合末段落后时额外增加的增益比例"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.50, 0.30, 1.20, 0.05,
                  description="自身认知净空低于该值时优先回场"),
    )

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        opp = fresh_opponent(obs, max_age=0.8)
        face = None if opp is None else opp.pos

        guard = boundary_guard(obs, lim, p["safe_margin"], face_point=face)
        if guard is not None:
            return guard
        if opp is None:
            return search_action(obs, lim, speed=0.55)

        # 预测式防撞：镜像/跟随都可能把两狗"吸"到一起，提前侧闪。
        contact = contact_guard(obs, lim, gap=0.80, face_point=opp.pos)
        if contact is not None:
            return contact

        intent = endgame_intent(obs, 10.0)
        scale = float(p["gain"]) * (1.0 + float(p["endgame_boost"]) * max(0.0, intent))
        face_point = opp.pos if p["face_mode"] == "opponent" else None
        advance = p["face_mode"] == "motion"

        if p["mode"] == "mirror":
            center = arena_center(obs.arena)
            target = (2.0 * center[0] - opp.pos[0], 2.0 * center[1] - opp.pos[1])
            # 对称点若贴边（场地不对称时可能发生），向中心收一点再走。
            if obs.arena.signed_clearance(target) < 0.25:
                target = (0.5 * (target[0] + center[0]), 0.5 * (target[1] + center[1]))
            # 镜像模式也保留安全间距：双方同时靠近场地中心时先拉开距离。
            dist = obs.dist_to_opponent() or 0.0
            if dist < float(p["hold_distance"]):
                away = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
                push = clamp((float(p["hold_distance"]) - dist) * 1.20, 0.0, 1.20)
                return action_from_world(obs, (away[0] * push, away[1] * push), lim,
                                         face_point=face_point)
            if math.hypot(target[0] - obs.pos[0], target[1] - obs.pos[1]) > 0.12:
                act = drive_to_point(obs, target, lim, clamp(scale * 0.95, 0.15, 1.20),
                                     arrive_radius=0.20, face_point=face_point)
                if advance:
                    dx, dy = target[0] - obs.pos[0], target[1] - obs.pos[1]
                    act = action_from_world(obs, (dx, dy), lim, advance_face=True)
                return act
            return hold_action(obs, lim, face_point=face_point)

        # follow / opposite：速度复制 + 间距维持
        dx = obs.pos[0] - opp.pos[0]
        dy = obs.pos[1] - opp.pos[1]
        dist = math.hypot(dx, dy)
        away = unit(dx, dy)
        av = (float(opp.vel[0]), float(opp.vel[1]))
        if p["mode"] == "follow":
            vel = (av[0] * scale, av[1] * scale)
            if dist < p["hold_distance"]:
                push = (p["hold_distance"] - dist) * 1.20
                vel = (vel[0] + away[0] * push, vel[1] + away[1] * push)
        else:  # opposite
            vel = (-av[0] * scale, -av[1] * scale)
            if dist < p["hold_distance"] * 0.80:
                push = (p["hold_distance"] * 0.80 - dist) * 1.20
                vel = (vel[0] + away[0] * push, vel[1] + away[1] * push)

        contact = contact_guard(obs, lim, gap=0.60, face_point=opp.pos)
        if contact is not None:
            return contact
        return action_from_world(obs, vel, lim,
                                 face_point=face_point, advance_face=advance)
"""过度反应型：对手一靠近就剧烈转身逃跑——故意留下"自己跑出界"的 bug 演示。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_info,
    fresh_opponent,
    time_pressure,
    unit,
)


@register_strategy
class PanicEvader(BuiltinStrategy):
    """过度反应型（bug 演示）：把"怕"演到极致。

    玩法定位：这是给对手"卡 bug"的靶子。
    - 对手进入 trigger_distance（默认 1.6 m）就立刻背对它转身全速逃跑，
      并叠加剧烈转向抖动（panic_turn / jitter），动作非常夸张；
    - 逃跑方向 = 背离对手；``edge_awareness``（默认仅 0.25）会混入一点
      朝场地内部的修正——**故意调低**，所以它经常把自己跑出边界。
      把该参数调高可以让它"没那么蠢"，用于对照实验；
    - 对手丢失时缓慢游走，随机小碎步（用确定性 RNG）；
    - 设计上不保证不出界——这正是"待卡 bug 的对手"。
    """

    id = "panic_evader"
    name = "陪练13"
    description = "对手一靠近就剧烈转身逃跑，边界意识很弱：故意留 bug 的靶子策略。"
    tags = ("bug_demo", "reactive", "weak", "builtin")
    _SALT = 0x1A21C000

    params_schema = (
        ParamSpec("trigger_distance", "恐慌触发距离(m)", "float", 1.60, 0.60, 3.00, 0.05,
                  description="与对手小于该距离立刻进入恐慌逃逸"),
        ParamSpec("panic_speed", "逃跑速度(m/s)", "float", 0.85, 0.30, 1.20, 0.05,
                  description="恐慌逃逸的移动速度"),
        ParamSpec("panic_turn", "恐慌转向幅度(rad/s)", "float", 2.20, 0.50, 2.60, 0.05,
                  description="恐慌时额外叠加的剧烈转向角速度"),
        ParamSpec("edge_awareness", "边界意识", "float", 0.25, 0.00, 1.00, 0.05,
                  description="逃跑时混入多少朝场内修正；默认偏低 → 容易自己出界"),
        ParamSpec("jitter", "慌乱抖动", "float", 0.40, 0.00, 1.00, 0.05,
                  description="恐慌时随机转向抖动的幅度"),
        ParamSpec("calm_speed", "平静游走速度(m/s)", "float", 0.35, 0.10, 0.80, 0.05,
                  description="对手远离时的随机游走速度"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._jitter = 0.0
        self._timer = 0.0
        self._calm_angle = 0.0

    def _reset_state(self, ctx: object) -> None:
        self._jitter = 0.0
        self._timer = 0.0
        self._calm_angle = float(self._rng.uniform(-math.pi, math.pi))

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits
        self._timer -= self._dt

        # 每 0.15~0.35 s 换一次抖动，制造"手忙脚乱"的观感（仍确定性可复现）。
        if self._timer <= 0.0:
            self._jitter = float(self._rng.uniform(-1.0, 1.0))
            self._timer = float(self._rng.uniform(0.15, 0.35))

        opp = fresh_opponent(obs, max_age=0.9)
        dist = obs.dist_to_opponent() if opp is not None else None

        if opp is None or dist is None or dist > p["trigger_distance"]:
            # 平静游走：朝当前朝向小步移动，方向缓慢随机漂移（确定性）。
            self._calm_angle += float(self._rng.uniform(-0.9, 0.9)) * self._dt
            cx, cy = math.cos(self._calm_angle), math.sin(self._calm_angle)
            act = action_from_world(obs, (cx * p["calm_speed"], cy * p["calm_speed"]),
                                    lim, advance_face=True)
            act.wz = clamp(act.wz + 0.35, -lim.wz_max, lim.wz_max)
            return act

        # ---- 恐慌：背对对手转身逃跑（剧烈转向 + 抖动）----
        away_x, away_y = unit(obs.pos[0] - opp.pos[0], obs.pos[1] - opp.pos[1])
        speed = float(p["panic_speed"]) * (1.0 + 0.15 * time_pressure(obs, 10.0))

        if p["edge_awareness"] > 1e-6:
            # 边界意识：越贴边混入越多朝内修正；默认只有 0.25，所以经常来不及。
            info = boundary_info(obs.pos, obs.arena)
            danger = clamp(1.0 - info.signed / 0.80, 0.0, 1.0)
            blend = float(p["edge_awareness"]) * danger * 2.0
            nx, ny = info.inward
            away_x, away_y = unit(away_x + nx * blend, away_y + ny * blend)

        # 背对逃跑：机头朝逃跑方向，叠加剧烈转向抖动。
        act = action_from_world(obs, (away_x * speed, away_y * speed),
                                lim, advance_face=True)
        act.wz = clamp(
            act.wz + float(p["panic_turn"]) * (0.35 + 0.65 * self._jitter),
            -lim.wz_max, lim.wz_max,
        )
        return act

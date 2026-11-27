"""随机游走：随机方向 + 随机姿态的弱基线（保留边界自保开关）。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import clamp, register_strategy
from lite3_arena.strategies.builtins._common import (
    BuiltinStrategy,
    action_from_world,
    boundary_guard,
    contact_guard,
    time_pressure,
)


@register_strategy
class RandomWalk(BuiltinStrategy):
    """随机游走：最弱基线，用来验证"谁都能赢它"的合理性。

    - 每隔 change_interval 秒重新随机一个世界系移动方向与速度；
    - 叠加一个随机角速度抖动（turn_jitter），因此姿态也会乱转；
    - 默认开启边界自保（avoid_edge=True）避免纯自杀；关掉后就是
      "无脑随机 → 自己走出去"的极端弱基线，可用于测试规则引擎；
    - 随机数全部来自 ``make_rng(ctx.seed, salt)``，同种子完全可复现。
    """

    id = "random_walk"
    name = "陪练25"
    description = "随机方向 + 随机姿态的弱基线；可关闭边界自保用于规则/裁判测试。"
    tags = ("baseline", "random", "weak", "builtin")
    _SALT = 0x2A2D_0303

    params_schema = (
        ParamSpec("speed", "平均移动速度(m/s)", "float", 0.60, 0.10, 1.00, 0.05,
                  description="每个随机片段的目标移动速度"),
        ParamSpec("change_interval", "换向间隔(s)", "float", 1.20, 0.40, 4.00, 0.05,
                  description="隔多久重新随机一次移动方向"),
        ParamSpec("turn_jitter", "角速度抖动幅度", "float", 0.80, 0.00, 1.50, 0.05,
                  description="随机叠加的偏航角速度幅度（0=不抖，越大越抽风）"),
        ParamSpec("avoid_edge", "边界自保", "bool", True,
                  description="开启后接近边界会自动转向场内；关闭=纯自杀弱基线"),
        ParamSpec("avoid_opponent", "随机避让对手", "bool", True,
                  description="开启后预测到即将撞上对手会随机侧闪；关闭=更容易发生碰撞"),
        ParamSpec("safe_margin", "边界自保净空(m)", "float", 0.50, 0.25, 1.00, 0.05,
                  description="触发边界转向的认知净空（含 0.3 s 预测）"),
    )

    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._dir = (1.0, 0.0)
        self._speed = 0.5
        self._wz = 0.0
        self._timer = 0.0

    def _reset_state(self, ctx: object) -> None:
        self._dir = (1.0, 0.0)
        self._speed = 0.0
        self._wz = 0.0
        self._timer = 0.0  # 0 → 第一次 act 立刻采样一个随机片段

    def _resample(self, obs: Observation) -> None:
        p = self.params
        pressure = time_pressure(obs, 10.0)
        angle = float(self._rng.uniform(-math.pi, math.pi))
        self._dir = (math.cos(angle), math.sin(angle))
        self._speed = float(p["speed"]) * float(self._rng.uniform(0.35, 1.00)) * (
            1.0 + 0.20 * pressure
        )
        self._wz = float(p["turn_jitter"]) * float(self._rng.uniform(-1.0, 1.0)) * 0.9
        self._timer = float(p["change_interval"]) * float(self._rng.uniform(0.60, 1.40)) * (
            1.0 - 0.25 * pressure
        )

    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits

        self._timer -= self._dt
        if self._timer <= 0.0:
            self._resample(obs)

        if bool(p["avoid_edge"]):
            guard = boundary_guard(obs, lim, p["safe_margin"])
            if guard is not None:
                self._timer = 0.0  # 下一次决策重新抽方向
                return guard

        if bool(p["avoid_opponent"]):
            # 随机游走不追求战斗，但也没必要白白撞上去（碰撞双方 0 分）。
            dodge = contact_guard(obs, lim, gap=0.78)
            if dodge is not None:
                self._timer = 0.0
                return dodge

        act = action_from_world(
            obs, (self._dir[0] * self._speed, self._dir[1] * self._speed),
            lim, advance_face=True,
        )
        act.wz = clamp(act.wz + self._wz, -lim.wz_max, lim.wz_max)
        return act

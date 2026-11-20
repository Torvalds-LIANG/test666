"""示例用户插件：影子跟随（复制此文件改成你的策略即可）。

这个文件演示了写一个**不修改平台代码**的策略插件需要的一切：

1. ``@register_strategy`` 注册（id 全局唯一，snake_case）；
2. 用 ``params_schema`` 声明参数（Web UI 会自动生成滑条/下拉框，
   CLI 用 ``--a 策略id:参数=值`` 覆盖，非法参数会被拒绝或裁剪）；
3. ``reset(ctx)`` 里用 ``make_rng(ctx.seed, salt)`` 派生确定性随机流，
   保证"同种子 → 同结果"；
4. ``act(obs)`` 只依赖 ``Observation``（不得读取真实状态/引擎内部）：
   处理 ``obs.opponent is None``（搜索）、感知过期、边界危险；
5. 输出前做基本限幅（引擎还会按 RobotProfile 再裁剪一次）。

放置方式：把本文件复制到 ``plugins/strategies/`` 下（已经在里面了），
启动 app / CLI 时会自动加载；也可以在自己的脚本里显式调用::

    from lite3_arena.strategies.base import load_plugins, create_strategy
    from lite3_arena.core.types import StrategySpec
    load_plugins("plugins/strategies")
    strategy = create_strategy(StrategySpec(id="example_shadow"))

验证：``pytest tests/test_strategies_*.py -k plugin``。
"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec, wrap_angle
from lite3_arena.strategies.base import Strategy, clamp, make_rng, register_strategy


def _unit(dx: float, dy: float) -> tuple[float, float]:
    """局部小工具：单位向量（零向量退化为 +x，保证输出永远有限）。"""
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (1.0, 0.0)
    return (dx / length, dy / length)


@register_strategy
class ExampleShadow(Strategy):
    """示例插件——影子跟随：躲在对手身后 standoff 米处，被边界挤到时回中。

    玩法定位：一个温和的"跟随型"对手。它不主动碰撞，只保持在对手背后：
    对手转身它侧闪，对手贴边它稍微收一点距离。
    """

    id = "example_shadow"
    name = "示例·影子跟随"
    description = "示例插件：跟在对手身后保持固定间距，遇边界危险自动回中（可复制改造）。"
    tags = ("plugin", "example", "follow")

    params_schema = (
        ParamSpec("standoff", "跟随间距(m)", "float", 1.10, 0.60, 2.50, 0.05,
                  description="与对手保持的中心距"),
        ParamSpec("speed", "移动速度(m/s)", "float", 0.65, 0.20, 1.20, 0.05,
                  description="跟随移动的速度"),
        ParamSpec("orbit_side", "侧向偏好", "choice", "left",
                  choices=("left", "right"),
                  description="被对手正对时向哪一侧绕"),
        ParamSpec("safe_margin", "边界安全净空(m)", "float", 0.50, 0.30, 1.20, 0.05,
                  description="认知净空低于该值时朝场地中心回中"),
    )

    # ---- 生命周期 ----
    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._rng = make_rng(0, 0x5AD0)   # default：reset 前调用 act 也安全
        self._turn_bias = 0.0

    def reset(self, ctx) -> None:  # type: ignore[no-untyped-def]
        """每个回合开始：清空状态 + 用 ctx.seed 派生确定性随机流。"""
        # self_id / round_index 都参与 salt：两只狗、各回合的随机流互不相同。
        salt = 0x5AD0 ^ (ctx.self_id + 1) * 100003 ^ (ctx.round_index + 1) * 7919
        self._rng = make_rng(ctx.seed, salt)
        self._turn_bias = float(self._rng.uniform(-0.5, 0.5))
        self._last_heading = 0.0

    # ---- 主循环 ----
    def act(self, obs: Observation) -> Action:
        # 1) 边界危险优先：认知净空太小就朝场地中心回中（策略安全第一条）。
        clearance = float(obs.boundary_clearance())
        if clearance < float(self.params["safe_margin"]):
            cx, cy = obs.arena.centroid
            ux, uy = _unit(cx - obs.pos[0], cy - obs.pos[1])
            # 机体指令 = 世界速度旋转到机体系：R(-heading) @ v_world
            c, s = math.cos(obs.heading), math.sin(obs.heading)
            speed = 0.8
            vx_world, vy_world = ux * speed, uy * speed
            return Action(
                vx=clamp(vx_world * c + vy_world * s, -0.6, 1.2),
                vy=clamp(-vx_world * s + vy_world * c, -0.5, 0.5),
                wz=0.0,
            )

        # 2) 对手丢失：原地缓慢旋转扫描（前向 FOV 会扫过全场）。
        if obs.opponent is None:
            spin = 1.2 if int(obs.t * 0.5) % 2 == 0 else -1.2
            return Action(vx=0.0, vy=0.0, wz=spin)

        # 3) 感知过期（超过 0.8 s 没更新）：不盲信旧位置，先转向最后已知方向。
        opp = obs.opponent
        if opp.age > 0.8:
            bearing = obs.bearing_to_opponent() or 0.0
            return Action(vx=0.0, vy=0.0,
                          wz=clamp(2.2 * wrap_angle(bearing), -2.6, 2.6))

        # 4) 正常跟随：目标点在对手背后（沿"我→对手"方向退 standoff）。
        dx = opp.pos[0] - obs.pos[0]
        dy = opp.pos[1] - obs.pos[1]
        dist = math.hypot(dx, dy)
        ux, uy = _unit(dx, dy)
        standoff = float(self.params["standoff"])
        side = 1.0 if self.params["orbit_side"] == "left" else -1.0
        if dist < standoff * 0.75:
            # 太近了：侧向滑开，绝不撞上去（碰撞双方 0 分）。
            vx_world, vy_world = -uy * side, ux * side
        elif dist > standoff * 1.25:
            vx_world, vy_world = ux, uy
        else:
            # 距离合适：围绕对手缓慢侧移，保持"影子"感。
            vx_world, vy_world = -uy * side * 0.7, ux * side * 0.7
        speed = float(self.params["speed"])
        vx_world *= speed
        vy_world *= speed

        # 目标朝向 = 对手方向（保持看着它），叠加一点点随机偏置让走位不呆板。
        desired_heading = math.atan2(dy, dx) + self._turn_bias * 0.2
        wz = clamp(2.2 * wrap_angle(desired_heading - obs.heading), -2.6, 2.6)

        # 5) 世界速度 → 机体系（只依赖 Observation，可复现、可上真机）。
        c, s = math.cos(obs.heading), math.sin(obs.heading)
        vx = vx_world * c + vy_world * s
        vy = -vx_world * s + vy_world * c
        max_vx = 1.2
        return Action(vx=clamp(vx, -0.6, max_vx),
                      vy=clamp(vy, -0.5, 0.5),
                      wz=wz)

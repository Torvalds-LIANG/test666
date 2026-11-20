"""CORE 测试共享工具：Dummy 策略与快速对局配置构造。

关键设计：**不污染全局策略注册表**
----------------------------------
``lite3_arena.strategies.base`` 的注册表是进程级全局状态，其他 teammate 的测试会
遍历 ``list_strategies()`` 校验内置策略元数据。因此本文件中的 Dummy 策略
**不** 使用 ``@register_strategy``，而是通过 :func:`patch_dummy_strategies`
monkeypatch ``lite3_arena.core.match.create_strategy`` 注入；只有 CORE 测试的
engine 构造会看到它们，全局注册表保持干净。

本文件名字匹配 ``test_core_*.py`` 以便 pytest 收集，但**不定义 test_ 函数**。
所有测试用对局都显式缩短回合时长，保证整套 CORE 测试在数秒内完成。
"""
from __future__ import annotations

from typing import Any

import pytest

from lite3_arena.core import arenas, profiles
from lite3_arena.core.types import (
    Action,
    AgentConfig,
    MatchConfig,
    RobotProfile,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
    StrategySpec,
)
from lite3_arena.strategies.base import Strategy, make_rng

__all__ = [
    "ChaseStrategy",
    "SpinStrategy",
    "EvadeStrategy",
    "RandomWalkStrategy",
    "RaisingStrategy",
    "InvalidReturnStrategy",
    "StandingStrategy",
    "DUMMY_STRATEGIES",
    "create_dummy_strategy",
    "patch_dummy_strategies",
    "fast_rules",
    "make_config",
    "make_agents",
]


def _bearing_action(obs: Any, sign: float = 1.0, vx: float = 0.8) -> Action:
    if obs.opponent is None:
        return Action(vx=0.0, vy=0.0, wz=0.6)
    bearing = obs.bearing_to_opponent()
    assert bearing is not None
    wz = max(-1.5, min(1.5, sign * 2.0 * bearing))
    return Action(vx=vx, vy=0.0, wz=wz)


class ChaseStrategy(Strategy):
    """追逐：朝对方前进（用于制造碰撞/出界）。"""

    id = "coretest_chase"
    name = "测试追逐"
    description = "朝对手直线前进"
    params_schema = ()

    def act(self, obs: Any) -> Action:
        return _bearing_action(obs, sign=1.0, vx=0.9)


class SpinStrategy(Strategy):
    """原地转：不移动，用于制造超时/被撞。"""

    id = "coretest_spin"
    name = "测试原地转"
    description = "原地旋转"
    params_schema = ()

    def act(self, obs: Any) -> Action:
        return Action(wz=0.9)


class EvadeStrategy(Strategy):
    """逃跑：背对对方跑（轴承相反）。"""

    id = "coretest_evade"
    name = "测试逃跑"
    description = "向背离对手方向移动"
    params_schema = ()

    def act(self, obs: Any) -> Action:
        if obs.opponent is None:
            return Action(vx=0.5, wz=1.2)
        return _bearing_action(obs, sign=-1.0, vx=0.7)


class RandomWalkStrategy(Strategy):
    """真随机策略：act 内使用 make_rng(ctx.seed) 派生随机流（检验确定性）。"""

    id = "coretest_random"
    name = "测试随机游走"
    description = "每步随机速度指令"
    params_schema = ()

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._rng = None

    def reset(self, ctx: Any) -> None:  # noqa: D401
        self._rng = make_rng(ctx.seed, salt=17)

    def act(self, obs: Any) -> Action:
        rng = self._rng
        assert rng is not None
        return Action(
            vx=float(rng.uniform(-0.5, 1.0)),
            vy=float(rng.uniform(-0.3, 0.3)),
            wz=float(rng.uniform(-1.5, 1.5)),
        )


class RaisingStrategy(Strategy):
    """永远抛异常：检验策略异常隔离。"""

    id = "coretest_raising"
    name = "测试异常策略"
    description = "act() 总是抛 RuntimeError"
    params_schema = ()

    def act(self, obs: Any) -> Action:
        raise RuntimeError("测试用异常：act 崩溃")


class InvalidReturnStrategy(Strategy):
    """返回非法动作（None / NaN）：检验引擎容错。"""

    id = "coretest_invalid"
    name = "测试非法返回"
    description = "act() 返回 None 或 NaN 速度"
    params_schema = ()

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self._counter = 0

    def reset(self, ctx: Any) -> None:
        self._counter = 0

    def act(self, obs: Any) -> Any:  # type: ignore[override]
        self._counter += 1
        if self._counter % 2 == 0:
            return Action(vx=float("nan"), vy=0.0, wz=0.0)
        return None


class ThrustStrategy(Strategy):
    """朝机头方向满速前进（配合 fixed 出生点制造越界）。"""

    id = "coretest_thrust"
    name = "测试朝前冲"
    description = "以最大速度朝当前朝向直冲"
    params_schema = ()

    def act(self, obs: Any) -> Action:
        return Action(vx=1.0, vy=0.0, wz=0.0)


class StandingStrategy(Strategy):
    """完全静止：用于可预测的超时/碰撞场景。"""

    id = "coretest_stand"
    name = "测试静止"
    description = "始终零速"
    params_schema = ()

    def act(self, obs: Any) -> Action:
        return Action()


#: Dummy 策略 id → 类（供 monkeypatch 工厂使用）。
DUMMY_STRATEGIES: dict[str, type[Strategy]] = {
    cls.id: cls
    for cls in (
        ChaseStrategy,
        SpinStrategy,
        EvadeStrategy,
        RandomWalkStrategy,
        RaisingStrategy,
        InvalidReturnStrategy,
        StandingStrategy,
        ThrustStrategy,
    )
}


def create_dummy_strategy(spec: StrategySpec) -> Strategy:
    """替代 ``base.create_strategy`` 的测试工厂：按 spec 创建 Dummy 策略。"""
    if not isinstance(spec, StrategySpec):
        spec = StrategySpec.from_dict(spec)
    cls = DUMMY_STRATEGIES.get(spec.id)
    if cls is None:
        raise ValueError(f"未知测试策略 id: {spec.id!r}；已注册：{sorted(DUMMY_STRATEGIES)}")
    return cls(**dict(spec.params))


def patch_dummy_strategies(monkeypatch: pytest.MonkeyPatch) -> None:
    """把 ``lite3_arena.core.match.create_strategy`` 换成 Dummy 工厂（不污染全局注册表）。"""
    import lite3_arena.core.match as match_module

    monkeypatch.setattr(match_module, "create_strategy", create_dummy_strategy)


def fast_rules(rounds: int = 1, round_seconds: float = 1.0,
               inter_round_seconds: float = 0.0, **overrides: Any) -> RulesConfig:
    """构造短时长测试规则（默认 1 回合×1 s、无回合间隔）。"""
    max_match = max(30.0, rounds * (round_seconds + inter_round_seconds) * 2.0 + 10.0)
    rules = RulesConfig(
        contact_mode="fault",
        boundary_mode="body",
        round_seconds=round_seconds,
        rounds=rounds,
        inter_round_seconds=inter_round_seconds,
        timeout_outcome="draw",
        sudden_death=False,
        max_match_seconds=max_match,
    )
    for key, value in overrides.items():
        if not hasattr(rules, key):
            raise AttributeError(f"RulesConfig 没有字段 {key!r}")
        setattr(rules, key, value)
    return rules


def make_agents(a: str = "coretest_chase", b: str = "coretest_spin",
                robot: str | RobotProfile = "lite3_pro",
                sensor: str | SensorProfile = "ideal",
                params_a: dict[str, Any] | None = None,
                params_b: dict[str, Any] | None = None,
                name_a: str = "A", name_b: str = "B") -> tuple[AgentConfig, AgentConfig]:
    """构造两只狗的配置（策略 id 可以是测试 Dummy）。"""
    return (
        AgentConfig(strategy=StrategySpec(a, dict(params_a or {})),
                    robot=profiles.get_robot(robot),
                    sensor=profiles.get_sensor(sensor),
                    display_name=name_a),
        AgentConfig(strategy=StrategySpec(b, dict(params_b or {})),
                    robot=profiles.get_robot(robot),
                    sensor=profiles.get_sensor(sensor),
                    display_name=name_b),
    )


def make_config(arena: str = "square_4m",
                a: str = "coretest_chase", b: str = "coretest_spin",
                *, seed: int = 42,
                rules: RulesConfig | None = None,
                sensor: str | SensorProfile = "ideal",
                robot: str | RobotProfile = "lite3_pro",
                spawn: str | SpawnConfig = "symmetric",
                backend: str = "planar",
                viz_hz: float = 30.0,
                control_hz: float = 50.0,
                dt: float = 0.01,
                max_sim_seconds: float = 60.0) -> MatchConfig:
    """构造一个短小、确定的测试对局配置。"""
    return MatchConfig(
        arena=arenas.get_arena(arena),
        agents=make_agents(a, b, robot=robot, sensor=sensor),
        rules=rules if rules is not None else fast_rules(),
        spawn=profiles.get_spawn(spawn),
        seed=seed,
        backend=backend,
        viz_hz=viz_hz,
        control_hz=control_hz,
        dt=dt,
        max_sim_seconds=max_sim_seconds,
    )

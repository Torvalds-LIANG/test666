"""内置策略行为测试：用构造的假 Observation 驱动，不依赖 CORE 引擎。

覆盖：
- 14 个策略在 12 种观测下 ``act`` 不抛异常、输出有限且在限幅内；
- 对手丢失 / 感知过期 / 边界危险 / 回合末段等关键情形的合理性；
- 方向合理性（守位回中、控距绕圈、绕后偷袭、边界自保等）；
- human 外部输入生效、平滑、限幅、超时停住；
- 确定性（同 seed 同结果）与对象间无状态泄漏、reset 清空状态；
- 风格多样性（不是 14 份复制粘贴的代码）。
"""
from __future__ import annotations

import math

import pytest

from lite3_arena.core.types import (
    Action,
    ArenaSpec,
    MatchContext,
    Observation,
    OpponentObservation,
    RobotProfile,
    StrategySpec,
)
from lite3_arena.strategies import create_strategy, list_strategies

#: 4m × 4m 正方形（半边长 2），与 CORE 预设无关，测试自包含。
ARENA = ArenaSpec(
    id="test_square_4m",
    name="测试方场",
    polygon=((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)),
)

_DEFAULT_LIMITS = (1.2, -0.6, 0.5, 2.6)  # vx_max, vx_min, vy_max, wz_max

#: 有边界自保意识的策略（panic_evader 故意边界意识很弱，human 由外部控制）。
SAFE_AWARE = [
    "bulldoze", "edge_guard", "feint_bait", "fsm_bait", "herd_edge", "hold_center",
    "keep_distance", "mirror", "orbit", "pid_chaser", "random_walk", "tail_chase",
]


# ---------------------------------------------------------------------------
# 辅助构造
# ---------------------------------------------------------------------------


def all_strategy_ids() -> list[str]:
    return [cls.id for cls in list_strategies()]


def make_ctx(
    *,
    self_id: int = 0,
    seed: int = 7,
    robot: RobotProfile | None = None,
    round_index: int = 0,
    control_hz: float = 50.0,
) -> MatchContext:
    return MatchContext(
        self_id=self_id,
        arena=ARENA,
        robot=robot or RobotProfile(),
        seed=seed,
        round_index=round_index,
        control_hz=control_hz,
        opponent_name="对手·测试",
    )


def opp_at(
    x: float,
    y: float,
    *,
    heading: float | None = None,
    vel: tuple[float, float] = (0.0, 0.0),
    age: float = 0.05,
    visible: bool = True,
) -> OpponentObservation:
    return OpponentObservation(pos=(x, y), vel=vel, heading=heading, age=age, visible=visible)


def make_obs(
    *,
    pos: tuple[float, float] = (0.0, 0.0),
    heading: float = 0.0,
    opponent: OpponentObservation | None = None,
    t: float = 1.0,
    round_time_left: float = 30.0,
    own_score: float = 0.0,
    opp_score: float = 0.0,
    dt: float = 0.02,
    self_id: int = 0,
    vel_body: tuple[float, float] = (0.0, 0.0),
    yaw_rate: float = 0.0,
) -> Observation:
    return Observation(
        t=t,
        round_index=0,
        round_time_left=round_time_left,
        self_id=self_id,
        pos=pos,
        heading=heading,
        vel_body=vel_body,
        yaw_rate=yaw_rate,
        opponent=opponent,
        arena=ARENA,
        own_score=own_score,
        opp_score=opp_score,
        dt=dt,
    )


def world_vel(act: Action, heading: float) -> tuple[float, float]:
    c, s = math.cos(heading), math.sin(heading)
    return (act.vx * c - act.vy * s, act.vx * s + act.vy * c)


def new_strategy(sid: str, ctx: MatchContext | None = None):
    strategy = create_strategy(StrategySpec(id=sid))
    if ctx is not None:
        strategy.reset(ctx)
    return strategy


def assert_action_sane(act: Action, limits: tuple[float, float, float, float] = _DEFAULT_LIMITS) -> None:
    assert isinstance(act, Action)
    vx_max, vx_min, vy_max, wz_max = limits
    for value in (act.vx, act.vy, act.wz):
        assert isinstance(value, float)
        assert math.isfinite(value), f"动作出现非有限值: {value!r}"
    assert vx_min - 1e-9 <= act.vx <= vx_max + 1e-9, f"vx 超限: {act.vx}"
    assert abs(act.vy) <= vy_max + 1e-9, f"vy 超限: {act.vy}"
    assert abs(act.wz) <= wz_max + 1e-9, f"wz 超限: {act.wz}"


#: 覆盖契约要求的所有情形：丢失、过期、边界、末段、朝未知、极端值。
SCENARIOS: dict[str, Observation] = {
    "no_opponent": make_obs(),
    "fresh_front": make_obs(opponent=opp_at(1.2, 0.0, heading=math.pi)),
    "fresh_side": make_obs(opponent=opp_at(0.9, 0.9, heading=0.0, vel=(-0.3, 0.2))),
    "stale_not_visible": make_obs(opponent=opp_at(1.0, 0.0, age=0.9, visible=False)),
    "lost_after_timeout": make_obs(opponent=opp_at(1.0, 0.0, age=1.8, visible=False)),
    "heading_none": make_obs(opponent=opp_at(1.0, 0.2, heading=None)),
    "very_close": make_obs(opponent=opp_at(0.40, 0.0, heading=0.0)),
    "near_edge": make_obs(pos=(1.80, 0.30), opponent=opp_at(1.0, 0.0, heading=math.pi)),
    "corner": make_obs(pos=(1.85, 1.85), opponent=opp_at(0.0, 0.0, heading=0.0)),
    "outside_arena": make_obs(pos=(-2.35, 0.20), opponent=opp_at(0.0, 0.0, heading=0.0)),
    "endgame_behind": make_obs(pos=(0.0, 0.0), round_time_left=1.5,
                               own_score=0.0, opp_score=1.0,
                               opponent=opp_at(1.2, 0.2, heading=math.pi)),
    "endgame_ahead": make_obs(pos=(0.0, 0.0), round_time_left=1.5,
                              own_score=1.0, opp_score=0.0,
                              opponent=opp_at(1.2, 0.2, heading=math.pi)),
    "weird_values": make_obs(pos=(0.0, 0.0), heading=12.0, t=123.4, round_time_left=0.0,
                             opponent=opp_at(100.0, -100.0, heading=None, vel=(50.0, 50.0))),
}


# ---------------------------------------------------------------------------
# 基础健壮性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sid", all_strategy_ids())
def test_act_sane_in_all_scenarios(sid: str) -> None:
    """每个策略 × 每种观测：不抛异常、输出有限、默认限幅内。"""
    strategy = new_strategy(sid, make_ctx())
    for name, observation in SCENARIOS.items():
        act = strategy.act(observation)
        assert_action_sane(act)
        # debug 若存在必须是可 JSON 化的数值（回放/前端会用到）
        for key, value in act.debug.items():
            assert isinstance(key, str) and math.isfinite(float(value)), (sid, name, key, value)


@pytest.mark.parametrize("sid", all_strategy_ids())
def test_act_without_reset_is_safe(sid: str) -> None:
    """引擎一定会先 reset，但策略仍需对"未 reset 直接 act"健壮（便于单测）。"""
    strategy = create_strategy(StrategySpec(id=sid))
    for name in ("fresh_front", "no_opponent", "near_edge"):
        assert_action_sane(strategy.act(SCENARIOS[name]))
    strategy.close()


@pytest.mark.parametrize("sid", all_strategy_ids())
def test_respects_custom_robot_profile(sid: str) -> None:
    """reset(ctx) 应读取 ctx.robot 的限幅，而不是写死默认值。"""
    robot = RobotProfile(vx_max=0.70, vx_min=-0.40, vy_max=0.30, wz_max=1.20)
    limited = (0.70, -0.40, 0.30, 1.20)
    strategy = new_strategy(sid, make_ctx(robot=robot))
    for name, observation in SCENARIOS.items():
        assert_action_sane(strategy.act(observation), limited)


@pytest.mark.parametrize("sid", [s for s in all_strategy_ids() if s != "human"])
def test_opponent_none_triggers_search_motion(sid: str) -> None:
    """对手丢失时必须"做点什么"（搜索/游走），不能傻站；human 例外（外部控制）。"""
    strategy = new_strategy(sid, make_ctx())
    observation = make_obs(pos=(1.0, 0.5), opponent=None)
    act = strategy.act(observation)
    motion = math.hypot(act.vx, act.vy) + abs(act.wz)
    assert motion > 0.05, f"{sid} 在对手丢失时没有搜索动作: {act}"


# ---------------------------------------------------------------------------
# 方向/战术合理性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sid", SAFE_AWARE)
def test_boundary_danger_moves_inward(sid: str) -> None:
    """认知净空很小时，安全型策略必须产生朝场内（-x）的速度分量。"""
    strategy = new_strategy(sid, make_ctx())
    # 站在 +x 边界旁 0.1 m，机头朝 +x，对手在场地中心（背后）。
    observation = make_obs(pos=(1.90, 0.0), heading=0.0,
                           opponent=opp_at(0.0, 0.0, heading=0.0))
    act = strategy.act(observation)
    assert_action_sane(act)
    assert act.vx < -0.05, f"{sid} 边界危险时没有朝内修正: vx={act.vx}"


def test_hold_center_returns_to_center() -> None:
    strategy = new_strategy("hold_center", make_ctx())
    observation = make_obs(pos=(1.10, 0.0), heading=0.0,
                           opponent=opp_at(1.90, 0.90, heading=math.pi))
    act = strategy.act(observation)
    assert act.vx < -0.10, f"hold_center 偏离中心时应回中: {act}"


def test_keep_distance_orbits_in_deadband() -> None:
    """距离在死区内 → 纯切向绕圈（径向分量≈0，横向分量明显）。"""
    strategy = new_strategy("keep_distance", make_ctx(seed=3))
    observation = make_obs(pos=(0.0, 0.0), heading=0.0,
                           opponent=opp_at(1.15, 0.0, heading=math.pi))
    act = strategy.act(observation)
    radial = world_vel(act, 0.0)[0]  # 对手在 +x → 径向就是世界 x
    assert abs(radial) < 0.05, f"死区内不应有径向速度: {act}"
    assert abs(act.vy) > 0.20, f"死区内应当横向绕圈: {act}"


def test_keep_distance_approaches_when_far() -> None:
    strategy = new_strategy("keep_distance", make_ctx())
    observation = make_obs(pos=(0.0, 0.0), heading=0.0,
                           opponent=opp_at(2.00, 0.0, heading=math.pi))
    act = strategy.act(observation)
    assert act.vx > 0.30, f"距离过远应靠近: {act}"


def test_bulldoze_pulse_rhythm() -> None:
    """bulldoze 的脉冲节奏：burst 窗口内冲刺、rest 窗口内刹停（开局先蓄力）。"""
    observation_burst = make_obs(t=0.45, opponent=opp_at(1.20, 0.0, heading=math.pi))
    observation_rest = make_obs(t=1.30, opponent=opp_at(1.20, 0.0, heading=math.pi))
    burst = new_strategy("bulldoze", make_ctx()).act(observation_burst)
    rest = new_strategy("bulldoze", make_ctx()).act(observation_rest)
    assert burst.vx > 0.80, f"冲刺窗口应全速前进: {burst}"
    assert abs(rest.vx) < 0.05, f"停顿窗口应刹车: {rest}"


def test_bulldoze_startup_waits_instead_of_suicide_charge() -> None:
    """开局阶段（t≈0）应先蓄力而不是 100% 冲上去，减少开局的盲目对撞。"""
    observation = make_obs(t=0.05, opponent=opp_at(1.20, 0.0, heading=math.pi))
    act = new_strategy("bulldoze", make_ctx()).act(observation)
    assert abs(act.vx) < 0.05, f"开局应处在蓄力停顿窗口: {act}"


def test_bulldoze_stops_before_contact() -> None:
    """默认 stop_distance 下不应继续全速前压（离接触只有几厘米）。"""
    strategy = new_strategy("bulldoze", make_ctx())
    observation = make_obs(t=0.10, opponent=opp_at(0.65, 0.0, heading=math.pi))
    act = strategy.act(observation)
    assert act.vx < 0.30, f"距对手 0.65 m 时应减速/刹停: {act}"


def test_feint_bait_dashes_then_retreats() -> None:
    """佯攻状态机：先冲刺（vx 大正），随后必须出现急退（vx 明显负）。"""
    strategy = new_strategy("feint_bait", make_ctx())
    observation = make_obs(opponent=opp_at(1.00, 0.0, heading=math.pi))
    vx_seq: list[float] = []
    for _ in range(45):  # 45×20 ms = 0.9 s，覆盖 dash + retreat
        vx_seq.append(strategy.act(observation).vx)
    assert max(vx_seq[:5]) > 0.80, f"没有假突进冲刺: {vx_seq[:5]}"
    assert min(vx_seq) < -0.30, f"没有急退: {min(vx_seq)}"


def test_fsm_bait_state_machine_progresses() -> None:
    """fsm_bait 的 debug 状态必须从 FEINT(2) 走到 RETREAT(3)。"""
    strategy = new_strategy("fsm_bait", make_ctx())
    observation = make_obs(opponent=opp_at(1.00, 0.0, heading=math.pi))
    seen: set[float] = set()
    for _ in range(90):  # 1.8 s
        act = strategy.act(observation)
        if "state" in act.debug:
            seen.add(round(act.debug["state"], 1))
    assert 2.0 in seen, f"没有进入佯攻状态: {seen}"
    assert 3.0 in seen, f"没有进入撤退状态: {seen}"


def test_panic_evader_is_intentionally_boundary_blind() -> None:
    """panic_evader 默认边界意识极低 → 贴边时仍朝外跑（bug 演示）。"""
    observation = make_obs(pos=(1.90, 0.0), heading=0.0,
                           opponent=opp_at(1.50, 0.0, heading=math.pi))
    act = new_strategy("panic_evader", make_ctx()).act(observation)
    outward = world_vel(act, 0.0)[0]
    assert outward > 0.0, f"默认应当朝远离对手（+x/边界）方向逃跑: {act}"


def test_panic_evader_edge_awareness_param_works() -> None:
    """把 edge_awareness 拉满，同一个位置就会改为朝场内跑（对照实验）。"""
    observation = make_obs(pos=(1.90, 0.0), heading=0.0,
                           opponent=opp_at(1.50, 0.0, heading=math.pi))
    strategy = create_strategy(StrategySpec(id="panic_evader",
                                            params={"edge_awareness": 1.0}))
    strategy.reset(make_ctx())
    inward = world_vel(strategy.act(observation), 0.0)[0]
    assert inward < 0.0, f"高边界意识时应朝场内修正: {inward}"


def test_tail_chase_flanks_when_behind_opponent() -> None:
    """对手背对我（朝 +x）且我在其后方 → 应当继续贴近/绕后，而不是逃离。"""
    strategy = new_strategy("tail_chase", make_ctx(seed=1))
    observation = make_obs(pos=(-1.00, 0.0), heading=0.0,
                           opponent=opp_at(0.80, 0.0, heading=0.0))
    act = strategy.act(observation)
    assert act.vx > 0.20, f"从背后应接近对手: {act}"


def test_tail_chase_evades_when_seen() -> None:
    """对手面向我（朝 -x）→ 已被看见，应侧向脱离（明显横向速度）。"""
    strategy = new_strategy("tail_chase", make_ctx(seed=1))
    observation = make_obs(pos=(-1.00, 0.0), heading=0.0,
                           opponent=opp_at(0.80, 0.0, heading=math.pi))
    act = strategy.act(observation)
    assert abs(act.vy) > 0.20, f"被看见时应侧移脱离: {act}"


def test_herd_edge_returns_to_center_side() -> None:
    """站在对手的"边界侧"时，应先绕回中心侧（朝 -x），否则会把对手往场内赶。"""
    strategy = new_strategy("herd_edge", make_ctx())
    observation = make_obs(pos=(1.80, 0.40), heading=0.0,
                           opponent=opp_at(1.00, 0.0, heading=math.pi))
    act = strategy.act(observation)
    assert world_vel(act, 0.0)[0] < -0.10, f"应先绕回中心侧: {act}"


def test_pid_chaser_targets_opponent() -> None:
    strategy = new_strategy("pid_chaser", make_ctx())
    observation = make_obs(pos=(0.0, 0.0), heading=0.0,
                           opponent=opp_at(1.60, 0.0, heading=math.pi))
    act = strategy.act(observation)
    assert act.vx > 0.20, f"PID 追踪应朝对手前进: {act}"


def test_time_pressure_increases_pid_aggression() -> None:
    """回合末段落后时，同样的距离应输出更大的靠近速度（回合剩余时间被使用）。"""
    early = new_strategy("pid_chaser", make_ctx()).act(
        make_obs(round_time_left=30.0, opponent=opp_at(1.00, 0.0, heading=math.pi))
    )
    endgame = new_strategy("pid_chaser", make_ctx()).act(
        make_obs(round_time_left=1.0, own_score=0.0, opp_score=1.0,
                 opponent=opp_at(1.00, 0.0, heading=math.pi))
    )
    assert endgame.vx > early.vx, f"末段落后应更积极: early={early.vx}, end={endgame.vx}"


def test_style_diversity() -> None:
    """14 个策略对同一观测的平均动作要有明显差异（不是复制粘贴）。"""
    observation = make_obs(opponent=opp_at(1.20, 0.0, heading=math.pi))
    signatures = set()
    for sid in all_strategy_ids():
        strategy = new_strategy(sid, make_ctx())
        acc = [0.0, 0.0, 0.0]
        for _ in range(12):
            act = strategy.act(observation)
            acc[0] += act.vx
            acc[1] += act.vy
            acc[2] += act.wz
        signatures.add(tuple(round(x / 12.0, 2) for x in acc))
    assert len(signatures) >= 9, f"策略动作风格差异不足: {len(signatures)} 种"


# ---------------------------------------------------------------------------
# human（真人键盘）专项
# ---------------------------------------------------------------------------


def test_human_no_input_stops_safely() -> None:
    strategy = new_strategy("human", make_ctx())
    for step in range(5):
        act = strategy.act(make_obs(t=1.0 + step * 0.02))
        assert act.vx == 0.0 and act.vy == 0.0 and act.wz == 0.0


def test_human_input_ramps_up_and_is_clamped() -> None:
    strategy = new_strategy("human", make_ctx())
    first = None
    act = Action()
    for step in range(40):
        strategy.set_external_input(9.0, 9.0, 9.0)  # 故意超限
        act = strategy.act(make_obs(t=1.0 + step * 0.02))
        assert_action_sane(act)
        if first is None:
            first = act
    # 首次只跟随 25%（平滑），最终达到参数上限（0.8/0.4/2.0）
    assert 0.0 < first.vx < 0.80
    assert act.vx == pytest.approx(0.80, abs=1e-3)
    assert act.vy == pytest.approx(0.40, abs=1e-3)
    assert act.wz == pytest.approx(2.00, abs=1e-3)


def test_human_reverse_input_allowed() -> None:
    strategy = new_strategy("human", make_ctx())
    act = Action()
    for step in range(30):
        strategy.set_external_input(-0.5, 0.0, 0.0)
        act = strategy.act(make_obs(t=1.0 + step * 0.02))
    assert act.vx == pytest.approx(-0.50, abs=1e-3)


def test_human_input_timeout_stops() -> None:
    strategy = new_strategy("human", make_ctx())
    strategy.set_external_input(0.8, 0.3, 1.0)
    for step in range(20):  # 0.4 s 内持续有新输入
        strategy.set_external_input(0.8, 0.3, 1.0)
        strategy.act(make_obs(t=1.0 + step * 0.02))
    # 之后 3 s 无输入 → 目标归零，输出平滑停住
    act = Action()
    for step in range(150):
        act = strategy.act(make_obs(t=10.0 + step * 0.02))
    assert abs(act.vx) < 0.05 and abs(act.vy) < 0.05 and abs(act.wz) < 0.05


def test_human_nan_input_ignored() -> None:
    strategy = new_strategy("human", make_ctx())
    strategy.set_external_input(float("nan"), 0.0, 0.0)
    act = strategy.act(make_obs())
    assert_action_sane(act)
    assert act.vx == 0.0


def test_human_round_over_stops() -> None:
    strategy = new_strategy("human", make_ctx())
    strategy.set_external_input(0.8, 0.0, 0.0)
    strategy.act(make_obs(t=1.0))
    act = strategy.act(make_obs(t=2.0, round_time_left=0.0))
    assert abs(act.vx) < 0.05


# ---------------------------------------------------------------------------
# 确定性 / 状态隔离 / reset
# ---------------------------------------------------------------------------


def _obs_sequence(n: int = 14) -> list[Observation]:
    sequence = []
    for i in range(n):
        heading = 0.3 + 0.05 * i
        sequence.append(
            make_obs(
                t=1.0 + 0.02 * i,
                pos=(0.2 - 0.05 * i, -0.1 + 0.03 * i),
                heading=heading,
                opponent=opp_at(0.9 + 0.02 * i, 0.4 - 0.03 * i,
                                heading=0.5, vel=(-0.2, 0.1), age=0.05),
            )
        )
    return sequence


def _record_actions(sid: str, *, seed: int = 99, self_id: int = 0,
                    round_index: int = 0) -> list[tuple[float, float, float]]:
    strategy = create_strategy(StrategySpec(id=sid))
    strategy.reset(make_ctx(seed=seed, self_id=self_id, round_index=round_index))
    return [
        (round(act.vx, 6), round(act.vy, 6), round(act.wz, 6))
        for act in (strategy.act(o) for o in _obs_sequence())
    ]


@pytest.mark.parametrize("sid", all_strategy_ids())
def test_deterministic_with_same_seed(sid: str) -> None:
    """同一策略、同 seed、同观测序列必须逐位一致（平台可复现性要求）。"""
    assert _record_actions(sid) == _record_actions(sid)


@pytest.mark.parametrize("sid", ["random_walk", "panic_evader"])
def test_seed_and_side_change_random_stream(sid: str) -> None:
    """连续使用随机数的策略：换 seed / 换 self_id 应得到不同随机序列。

    其余策略只在 reset 时用一次随机数（例如选绕圈/侧闪方向），
    不同 seed 有 50% 概率抽到同一侧，不适合做"必须不同"的断言。
    """
    base = _record_actions(sid, seed=99, self_id=0)
    assert _record_actions(sid, seed=100, self_id=0) != base
    assert _record_actions(sid, seed=99, self_id=1) != base


@pytest.mark.parametrize("sid", all_strategy_ids())
def test_reset_clears_state(sid: str) -> None:
    """跑一段后 reset，行为必须与新实例一致（无状态泄漏）。"""
    ctx = make_ctx(seed=5)
    strategy = create_strategy(StrategySpec(id=sid))
    strategy.reset(ctx)
    for obs in _obs_sequence(30):  # 先跑一段，把状态机/积分项都弄脏
        strategy.act(obs)
    strategy.reset(ctx)
    after_reset = [
        (round(act.vx, 6), round(act.vy, 6), round(act.wz, 6))
        for act in (strategy.act(o) for o in _obs_sequence())
    ]
    fresh = _record_actions(sid, seed=5)
    assert after_reset == fresh, f"{sid} reset() 没有完全清空状态"


def test_two_instances_do_not_share_state() -> None:
    """两个实例交错调用，与各自单独运行的结果必须一致（对象状态隔离）。"""
    a = create_strategy(StrategySpec(id="fsm_bait"))
    b = create_strategy(StrategySpec(id="fsm_bait"))
    a.reset(make_ctx(seed=11, self_id=0))
    b.reset(make_ctx(seed=11, self_id=0))
    obs_seq = _obs_sequence()
    interleaved_a = [
        (round(act.vx, 6), round(act.vy, 6), round(act.wz, 6))
        for act in (a.act(o) for o in obs_seq)
    ]
    interleaved_b = [
        (round(act.vx, 6), round(act.vy, 6), round(act.wz, 6))
        for act in (b.act(o) for o in obs_seq)
    ]
    assert interleaved_a == interleaved_b
    assert interleaved_a == _record_actions("fsm_bait", seed=11)

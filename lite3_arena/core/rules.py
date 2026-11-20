"""回合/比赛判定与计分（DESIGN §1.2 固定优先级）。

每个物理步按**固定顺序**检查（顺序不可变，测试会锁定）：

1. **碰撞（collision）**：两狗胶囊体接触 → 回合结束，双方 0 分；
   ``contact_mode="push"`` 时普通接触不终止回合，但法向相对速度
   > ``push_collision_speed_mps`` 的高速对撞仍判碰撞。
2. **移动失效（mobility_failure）**：仅物理后端（如 MuJoCo 摔倒）或
   策略连续异常（引擎置位）会产生；失效方 0 分，对方 1 分。
3. **越界（out）**：按 ``boundary_mode`` 判定；单方越界 → 对方 1 分；
   双方同一步越界 → 双方 0 分（both_out）。
4. **超时（timeout）**：回合时间到 → 默认 0:0；``timeout_outcome="judge_center"``
   时"距场地质心更近者"得 1 分。

本模块只依赖 types / geometry（不 import 引擎实现），可在测试里用脚本化
:class:`~lite3_arena.core.types.DogState` 直接驱动。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lite3_arena.core.geometry import (
    body_to_world,
    capsule_capsule_contact,
    capsule_polygon_clearance,
    distance,
    dot,
    sub,
)
from lite3_arena.core.types import (
    ArenaSpec,
    DogState,
    RobotProfile,
    RulesConfig,
    make_event,
)

__all__ = [
    "RoundDecision",
    "StepEvaluation",
    "OUTCOME_POINTS",
    "OUTCOME_TEXT",
    "boundary_clearance",
    "is_out",
    "contact_geometry",
    "contact_closing_speed",
    "judge_round_step",
    "timeout_decision",
    "points_for",
    "winner_for",
    "outcome_text",
]

#: 结局 → 得分（0 号狗, 1 号狗）。
OUTCOME_POINTS: dict[str, tuple[float, float]] = {
    "a_out": (0.0, 1.0),
    "b_out": (1.0, 0.0),
    "collision": (0.0, 0.0),
    "both_out": (0.0, 0.0),
    "a_fell": (0.0, 1.0),
    "b_fell": (1.0, 0.0),
    "timeout_draw": (0.0, 0.0),
    "timeout_judge_a": (1.0, 0.0),
    "timeout_judge_b": (0.0, 1.0),
}

#: 结局 → 胜者（None = 平局/双方均不得分）。
OUTCOME_WINNER: dict[str, int | None] = {
    "a_out": 1,
    "b_out": 0,
    "collision": None,
    "both_out": None,
    "a_fell": 1,
    "b_fell": 0,
    "timeout_draw": None,
    "timeout_judge_a": 0,
    "timeout_judge_b": 1,
}

#: 结局 → 中文简写（报告/事件用）。
OUTCOME_TEXT: dict[str, str] = {
    "a_out": "A 出界",
    "b_out": "B 出界",
    "collision": "碰撞（双方 0 分）",
    "both_out": "双方同时出界",
    "a_fell": "A 移动失效",
    "b_fell": "B 移动失效",
    "timeout_draw": "超时平局",
    "timeout_judge_a": "超时判 A 胜",
    "timeout_judge_b": "超时判 B 胜",
}


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundDecision:
    """一次回合终止判定。"""

    outcome: str
    winner: int | None
    points: tuple[float, float]
    reason: str
    events: tuple[dict[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class StepEvaluation:
    """一步判定的完整结果：本步是否终止回合 + 两只狗的边界净空（供指标统计）。

    ``clearances`` 与 ``boundary_mode`` 一致（center=中心带符号距离；
    margin=中心到内缩安全线的距离；body=胶囊体到边界净空），均为"内部为正"。
    """

    decision: RoundDecision | None
    clearances: tuple[float, float]


# ---------------------------------------------------------------------------
# 边界
# ---------------------------------------------------------------------------


def boundary_clearance(dog: DogState, robot: RobotProfile, arena: ArenaSpec,
                       rules: RulesConfig) -> float:
    """按 ``rules.boundary_mode`` 计算该狗的带符号边界净空（内部为正）。"""
    mode = rules.boundary_mode
    if mode == "center":
        return arena.signed_clearance(dog.pos)
    if mode == "margin":
        return arena.signed_clearance(dog.pos) - rules.boundary_margin_m
    return capsule_polygon_clearance(
        dog.pos, dog.heading, robot.capsule_half_length, robot.capsule_radius,
        arena.polygon,
    )


def is_out(clearance: float) -> bool:
    """净空 < 0 即出界。"""
    return clearance < 0.0


# ---------------------------------------------------------------------------
# 碰撞
# ---------------------------------------------------------------------------


def contact_geometry(dogs: tuple[DogState, DogState],
                     robots: tuple[RobotProfile, RobotProfile]
                     ) -> Any:
    """两狗胶囊体接触几何（gap<0 表示穿透）。"""
    a, b = dogs
    ra, rb = robots
    return capsule_capsule_contact(
        a.pos, a.heading, ra.capsule_half_length, ra.capsule_radius,
        b.pos, b.heading, rb.capsule_half_length, rb.capsule_radius,
    )


def contact_closing_speed(dogs: tuple[DogState, DogState],
                          robots: tuple[RobotProfile, RobotProfile],
                          normal: tuple[float, float]) -> float:
    """沿接触法线的相对接近速度（>0 表示正在靠近）。"""
    v0 = body_to_world(dogs[0].heading, dogs[0].vel_body)
    v1 = body_to_world(dogs[1].heading, dogs[1].vel_body)
    return dot(sub(v0, v1), normal)


# ---------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------


def _collision_decision(t: float, gap: float, closing: float, mode: str) -> RoundDecision:
    text = "碰撞：两狗发生接触，本回合双方均不得分（0:0）"
    event = make_event(
        t, "contact", (0, 1), text,
        gap=round(float(gap), 6), closing_speed=round(float(closing), 6),
        contact_mode=mode,
    )
    return RoundDecision(
        outcome="collision", winner=None, points=(0.0, 0.0),
        reason=text, events=(event,),
    )


def _mobility_decision(t: float, failed: list[int]) -> RoundDecision:
    if len(failed) == 2:
        text = "双方同时移动失效（摔倒/翻倒），本回合 0:0"
        event = make_event(t, "mobility_failure", (0, 1), text, both=True)
        return RoundDecision(outcome="both_out", winner=None, points=(0.0, 0.0),
                             reason=text, events=(event,))
    loser = failed[0]
    winner = 1 - loser
    who = "A" if loser == 0 else "B"
    text = f"{who} 移动失效（摔倒/翻倒），对方得 1 分"
    outcome = "a_fell" if loser == 0 else "b_fell"
    event = make_event(t, "mobility_failure", (loser,), text, dog=loser)
    return RoundDecision(outcome=outcome, winner=winner,
                         points=(0.0, 1.0) if loser == 0 else (1.0, 0.0),
                         reason=text, events=(event,))


def _out_decision(t: float, out_flags: tuple[bool, bool],
                  clearances: tuple[float, float]) -> RoundDecision | None:
    both = out_flags[0] and out_flags[1]
    if both:
        text = "双方同一步越界，本回合 0:0"
        event = make_event(t, "both_out", (0, 1), text,
                           clearances=[round(clearances[0], 4), round(clearances[1], 4)])
        return RoundDecision(outcome="both_out", winner=None, points=(0.0, 0.0),
                             reason=text, events=(event,))
    if not (out_flags[0] or out_flags[1]):
        return None
    loser = 0 if out_flags[0] else 1
    winner = 1 - loser
    who = "A" if loser == 0 else "B"
    text = f"{who} 越界出界（净空 {clearances[loser]:.3f} m），对方得 1 分"
    event = make_event(t, "out", (loser,), text, dog=loser,
                       clearance=round(clearances[loser], 4))
    outcome = "a_out" if loser == 0 else "b_out"
    return RoundDecision(outcome=outcome, winner=winner,
                         points=(0.0, 1.0) if loser == 0 else (1.0, 0.0),
                         reason=text, events=(event,))


def timeout_decision(*, t: float, round_t: float, dogs: tuple[DogState, DogState],
                     robots: tuple[RobotProfile, RobotProfile], rules: RulesConfig,
                     arena: ArenaSpec, reason: str | None = None) -> RoundDecision:
    """超时判定（draw 或 jud ge_center）。"""
    if rules.timeout_outcome == "judge_center":
        cx, cy = arena.centroid
        d0 = distance(dogs[0].pos, (cx, cy))
        d1 = distance(dogs[1].pos, (cx, cy))
        if d0 + 1e-9 < d1:
            text = f"超时（{round_t:.2f} s）：A 距场地质心更近，判 A 得 1 分"
            outcome, winner, points = "timeout_judge_a", 0, (1.0, 0.0)
        elif d1 + 1e-9 < d0:
            text = f"超时（{round_t:.2f} s）：B 距场地质心更近，判 B 得 1 分"
            outcome, winner, points = "timeout_judge_b", 1, (0.0, 1.0)
        else:
            text = f"超时（{round_t:.2f} s）：双方距场地质心相同，0:0"
            outcome, winner, points = "timeout_draw", None, (0.0, 0.0)
        if reason:
            text = f"{text}（{reason}）"
        event = make_event(t, "timeout", (0, 1), text,
                           outcome=outcome, dist_center=[round(d0, 4), round(d1, 4)])
        return RoundDecision(outcome=outcome, winner=winner, points=points,
                             reason=text, events=(event,))
    text = f"超时（{round_t:.2f} s）：本回合双方 0 分"
    if reason:
        text = f"{text}（{reason}）"
    event = make_event(t, "timeout", (0, 1), text, outcome="timeout_draw")
    return RoundDecision(outcome="timeout_draw", winner=None, points=(0.0, 0.0),
                         reason=text, events=(event,))


def judge_round_step(*, t: float, round_t: float,
                     dogs: tuple[DogState, DogState],
                     robots: tuple[RobotProfile, RobotProfile],
                     rules: RulesConfig, arena: ArenaSpec,
                     contact_pairs: tuple[tuple[int, int], ...] = (),
                     mobility_ok: tuple[bool, bool] | None = None,
                     force_timeout: bool = False) -> StepEvaluation:
    """按固定优先级判定一个物理步是否终止回合。

    参数
    ----
    t: 本局累计仿真时间（事件时间戳）。
    round_t: 当前回合已进行时间。
    dogs: 两只狗的真实状态。
    robots: 两只狗的机器人档案。
    rules / arena: 规则与场地。
    contact_pairs: 物理后端本步的接触对。
    mobility_ok: 覆盖两只狗的移动有效性（引擎用于注入"策略连续异常"故障）；
        为 None 时使用 ``dogs[i].mobility_ok``。
    force_timeout: 强制按超时判定（整场时间上限保护用）。

    返回
    ----
    :class:`StepEvaluation`：``decision=None`` 表示回合继续；
    ``clearances`` 是本步两只狗按 ``boundary_mode`` 计算的净空。
    """
    ra, rb = robots
    clearances = (
        boundary_clearance(dogs[0], ra, arena, rules),
        boundary_clearance(dogs[1], rb, arena, rules),
    )
    mob = (bool(dogs[0].mobility_ok), bool(dogs[1].mobility_ok)) if mobility_ok is None \
        else (bool(mobility_ok[0]), bool(mobility_ok[1]))

    # ---- 1) 碰撞（最高优先级）----
    if contact_pairs:
        info = contact_geometry(dogs, robots)
        closing = contact_closing_speed(dogs, robots, info.normal)
        if rules.contact_mode == "fault":
            return StepEvaluation(_collision_decision(t, info.gap, closing, "fault"),
                                  clearances)
        # push 模式：只有高速对撞才判碰撞
        if info.gap <= 0.0 and closing > rules.push_collision_speed_mps:
            decision = _collision_decision(t, info.gap, closing, "push")
            return StepEvaluation(decision, clearances)

    # ---- 2) 移动失效 ----
    failed = [i for i in (0, 1) if not mob[i]]
    if failed:
        return StepEvaluation(_mobility_decision(t, failed), clearances)

    # ---- 3) 越界 ----
    out_flags = (is_out(clearances[0]), is_out(clearances[1]))
    decision = _out_decision(t, out_flags, clearances)
    if decision is not None:
        return StepEvaluation(decision, clearances)

    # ---- 4) 超时 ----
    if force_timeout or round_t >= rules.round_seconds - 1e-9:
        return StepEvaluation(
            timeout_decision(t=t, round_t=round_t, dogs=dogs, robots=robots,
                             rules=rules, arena=arena),
            clearances,
        )
    return StepEvaluation(None, clearances)


# ---------------------------------------------------------------------------
# 计分辅助
# ---------------------------------------------------------------------------


def points_for(outcome: str) -> tuple[float, float]:
    """结局对应比分（未知结局按 0:0）。"""
    return OUTCOME_POINTS.get(outcome, (0.0, 0.0))


def winner_for(outcome: str) -> int | None:
    """结局对应胜者（未知/平局返回 None）。"""
    return OUTCOME_WINNER.get(outcome, None)


def outcome_text(outcome: str) -> str:
    """结局中文简写。"""
    return OUTCOME_TEXT.get(outcome, outcome)

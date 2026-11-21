"""MatchEngine：对局编排、回合状态机、帧录制与指标（DESIGN §11.5.1）。

职责划分
--------
- **物理**：委托 :class:`~lite3_arena.core.dynamics.DynamicsBackend`（默认 planar）；
- **感知**：委托 :class:`~lite3_arena.core.sensors.PerceptionPipeline`（策略只拿到 Observation）；
- **规则**：委托 :mod:`lite3_arena.core.rules`（固定优先级：碰撞→移动失效→越界→超时）；
- **本模块**：随机流编排、回合/比赛状态机、策略调用与异常隔离、出生点采样、
  viz 帧录制、指标统计、``MatchResult`` / ``Replay`` 构造。

状态机：``ready → running → (round_end → running)* → match_end``。
``Snapshot.events`` 只包含**本次 step 新增**的事件；``finished=True`` 后继续调用
``step()`` 不改变结果（幂等）。

确定性与异常隔离
----------------
- 全部随机数来自 :class:`~lite3_arena.core.rng.MatchRandom`（同 seed ⇒ 同结果）；
- ``strategy.act()`` 抛异常/返回非法值：本步按全零 ``Action()`` 处理并记录
  ``strategy_error`` 事件；同一狗连续异常 >5 次 → 该狗移动失效（按摔倒判负），
  回合结束后计数清零；对局永不因策略异常而崩溃。
"""
from __future__ import annotations

import json
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from lite3_arena.core import arenas as arenas_lib
from lite3_arena.core import profiles
from lite3_arena.core import rules as rules_lib
from lite3_arena.core.dynamics import DynamicsBackend, create_backend
from lite3_arena.core.geometry import (
    capsule_capsule_contact,
    capsule_polygon_clearance,
    clamp,
    distance,
    wrap_angle,
)
from lite3_arena.core.rng import MatchRandom
from lite3_arena.core.sensors import PerceptionPipeline
from lite3_arena.core.types import (
    SCHEMA_MATCH,
    SCHEMA_REPLAY,
    Action,
    AgentConfig,
    ArenaSpec,
    DogState,
    FrameRecord,
    MatchConfig,
    MatchContext,
    MatchResult,
    Replay,
    RobotProfile,
    RoundResult,
    RulesConfig,
    Snapshot,
    SpawnConfig,
    StrategySpec,
    make_event,
)
from lite3_arena.strategies.base import Strategy, create_strategy, ensure_builtins_loaded

__all__ = [
    "MatchEngine",
    "make_engine",
    "load_match_config",
    "match_config_from_dict",
    "sample_initial_poses",
    "sample_poses",
]

logger = logging.getLogger(__name__)

#: 策略返回值的安全包络（超限值由后端按 RobotProfile 严格裁剪；这里只防 NaN/巨值）。
_ACTION_ENVELOPE = 10.0
#: 连续异常超过该次数后判定该狗移动失效（DESIGN §11.5.1：>5 次）。
_MAX_CONSECUTIVE_ERRORS = 5
#: 危险区阈值（m，DESIGN §7：< 0.30 m 记为危险）。
DANGER_CLEARANCE_M = 0.30
#: 判定"在移动"的速度阈值（m/s）。
MOVING_SPEED_MPS = 0.05
#: 一段比赛最多允许的突然死亡加赛回合数（安全上限）。
_MAX_SUDDEN_DEATH_ROUNDS = 12


# ===========================================================================
# 出生点采样（DESIGN §4.4）
# ===========================================================================


def _pose_clearance(pose: tuple[float, float, float], robot: RobotProfile,
                    arena: ArenaSpec) -> float:
    """出生位姿的胶囊体边界净空（内部为正）。"""
    return capsule_polygon_clearance(
        (pose[0], pose[1]), pose[2], robot.capsule_half_length, robot.capsule_radius,
        arena.polygon,
    )


def _poses_ok(p0: tuple[float, float, float], p1: tuple[float, float, float],
              robots: tuple[RobotProfile, RobotProfile], arena: ArenaSpec,
              min_clearance: float) -> bool:
    """两只狗都在场内、各自满足净空要求、且初始不接触。"""
    if _pose_clearance(p0, robots[0], arena) < min_clearance:
        return False
    if _pose_clearance(p1, robots[1], arena) < min_clearance:
        return False
    contact = capsule_capsule_contact(
        (p0[0], p0[1]), p0[2], robots[0].capsule_half_length, robots[0].capsule_radius,
        (p1[0], p1[1]), p1[2], robots[1].capsule_half_length, robots[1].capsule_radius,
    )
    return contact.gap > 0.05


def _facing_poses(p0_xy: tuple[float, float], p1_xy: tuple[float, float],
                  rng: Any, jitter_heading_rad: float) -> tuple[tuple[float, float, float],
                                                                tuple[float, float, float]]:
    """两狗互相面对（+ 朝向抖动）。"""
    ang = math.atan2(p1_xy[1] - p0_xy[1], p1_xy[0] - p0_xy[0])
    j0 = float(rng.normal(0.0, jitter_heading_rad)) if jitter_heading_rad > 0 else 0.0
    j1 = float(rng.normal(0.0, jitter_heading_rad)) if jitter_heading_rad > 0 else 0.0
    return ((p0_xy[0], p0_xy[1], wrap_angle(ang + j0)),
            (p1_xy[0], p1_xy[1], wrap_angle(ang + math.pi + j1)))


def _min_facing_separation(robots: tuple[RobotProfile, RobotProfile]) -> float:
    """两狗"面朝对方"时初始不接触所需的最小中心距（胶囊端到端）。"""
    # 面朝对方时两条胶囊轴线共线且相向：中心距 < 2*(half_length + radius) 就接触
    return 2.0 * max(r.capsule_half_length + r.capsule_radius for r in robots) + 0.10


def _candidate_centers(arena: ArenaSpec, limit: int = 16) -> list[tuple[float, float]]:
    """网格采样场地内"净空较大"的候选中心点（降序，互相保持一定距离）。"""
    min_x, min_y, max_x, max_y = arena.bounds
    grid = 24
    found: list[tuple[float, float, float]] = []
    for i in range(grid + 1):
        for j in range(grid + 1):
            x = min_x + (max_x - min_x) * i / grid
            y = min_y + (max_y - min_y) * j / grid
            if not arena.contains((x, y)):
                continue
            clearance = arena.signed_clearance((x, y))
            found.append((clearance, x, y))
    found.sort(key=lambda item: -item[0])
    picked: list[tuple[float, float]] = []
    for _clearance, x, y in found:
        if all(distance((x, y), p) >= 0.4 for p in picked):
            picked.append((x, y))
        if len(picked) >= limit:
            break
    return picked


def _fallback_pair(arena: ArenaSpec, spawn: SpawnConfig,
                   robots: tuple[RobotProfile, RobotProfile], rng: Any,
                   clearance_min: float) -> tuple[tuple[float, float, float],
                                                  tuple[float, float, float]]:
    """最后的兜底：在场内净空较大的点附近按 16 个方向 / 若干间距尝试放置。"""
    centers = _candidate_centers(arena)
    if not centers:
        raise RuntimeError(f"场地 {arena.id!r} 没有可用出生位置")
    min_sep = _min_facing_separation(robots)
    seps = (max(float(spawn.separation_m), 1.5 * min_sep),
            max(1.2 * min_sep, 0.5 * float(spawn.separation_m)),
            min_sep)
    angle0 = float(rng.uniform(-math.pi, math.pi))
    for center in centers:
        for k in range(16):
            angle = angle0 + k * (math.pi / 8.0)
            ax, ay = math.cos(angle), math.sin(angle)
            for sep in seps:
                p0_xy = (center[0] - 0.5 * sep * ax, center[1] - 0.5 * sep * ay)
                p1_xy = (center[0] + 0.5 * sep * ax, center[1] + 0.5 * sep * ay)
                p0, p1 = _facing_poses(p0_xy, p1_xy, rng, 0.0)
                if _poses_ok(p0, p1, robots, arena, clearance_min):
                    return p0, p1
    raise RuntimeError(
        f"场地 {arena.id!r} 无法采样出生点（场地过窄或净空要求过高）"
    )


#: 出生点采样相关的 warning 去重（避免锦标赛里每个回合打印一次）。
_SPAWN_WARNED: set[tuple[str, str]] = set()


def _warn_once(key: tuple[str, str], message: str, *args: Any) -> None:
    if key in _SPAWN_WARNED:
        return
    if len(_SPAWN_WARNED) > 256:  # 防御：用户场地很多时避免无限增长
        _SPAWN_WARNED.clear()
    _SPAWN_WARNED.add(key)
    logger.warning(message, *args)


def _sample_symmetric(arena: ArenaSpec, spawn: SpawnConfig,
                      robots: tuple[RobotProfile, RobotProfile],
                      rng: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """对称出生：绕质心对称放置、朝向对方；净空不足则缩小间距/放松净空重采样。

    角度按 16 个方向轮转覆盖（窄长场地/质心在走廊的场地只靠随机小扰动会
    永远采样不到可行方向）；仍失败时按 DESIGN §4.4 退化到随机出生。
    """
    cx, cy = arena.centroid
    base_angle = float(rng.uniform(-math.pi, math.pi))
    jitter_h = math.radians(spawn.jitter_heading_deg)
    min_sep = _min_facing_separation(robots)
    strict = float(spawn.min_boundary_clearance_m)
    # 逐级放松净空要求（窄场地如 hourglass/lshape 无法满足 0.45 m 身体净空）
    levels = (strict, max(0.20, strict * 0.6), 0.20, 0.08, 0.02)
    for level in levels:
        for attempt in range(48):
            sep = max(min_sep, float(spawn.separation_m) * (0.92 ** attempt))
            angle = base_angle + 2.0 * math.pi * ((attempt % 16) / 16.0)
            if attempt >= 16:
                angle += float(rng.uniform(-0.18, 0.18))
            ax, ay = math.cos(angle), math.sin(angle)
            jx0, jy0 = (float(rng.normal(0.0, spawn.jitter_pos_m)),
                        float(rng.normal(0.0, spawn.jitter_pos_m)))
            jx1, jy1 = (float(rng.normal(0.0, spawn.jitter_pos_m)),
                        float(rng.normal(0.0, spawn.jitter_pos_m)))
            p0_xy = (cx - 0.5 * sep * ax + jx0, cy - 0.5 * sep * ay + jy0)
            p1_xy = (cx + 0.5 * sep * ax + jx1, cy + 0.5 * sep * ay + jy1)
            p0, p1 = _facing_poses(p0_xy, p1_xy, rng, jitter_h)
            if _poses_ok(p0, p1, robots, arena, level):
                if level < strict - 1e-9:
                    _warn_once(
                        (arena.id, "symmetric_relax"),
                        "场地 %s 无法满足对称出生的净空要求 %.2f m，已放宽到 %.2f m",
                        arena.id, strict, level,
                    )
                return p0, p1

    # 退化方案：随机出生（其内部同样逐级放松净空，最后还有兜底）
    _warn_once((arena.id, "symmetric_random"),
               "场地 %s 对称出生不可行，已退化为随机出生采样", arena.id)
    try:
        return _sample_random(arena, spawn, robots, rng)
    except RuntimeError:
        result = _fallback_pair(arena, spawn, robots, rng, clearance_min=0.02)
        _warn_once((arena.id, "symmetric_fallback"),
                   "场地 %s 使用兜底出生点采样（对称布局不可行）", arena.id)
        return result


def _sample_random(arena: ArenaSpec, spawn: SpawnConfig,
                   robots: tuple[RobotProfile, RobotProfile],
                   rng: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """随机出生：多边形包围盒内按净空拒绝采样，两狗互相面对（净空逐级放松）。"""
    min_x, min_y, max_x, max_y = arena.bounds
    jitter_h = math.radians(spawn.jitter_heading_deg)
    min_sep = _min_facing_separation(robots)
    strict = float(spawn.min_boundary_clearance_m)
    for level in (strict, max(0.20, strict * 0.6), 0.20, 0.08, 0.02):
        for _ in range(240):
            p0_xy = (float(rng.uniform(min_x, max_x)), float(rng.uniform(min_y, max_y)))
            p1_xy = (float(rng.uniform(min_x, max_x)), float(rng.uniform(min_y, max_y)))
            if distance(p0_xy, p1_xy) < min_sep:
                continue
            p0, p1 = _facing_poses(p0_xy, p1_xy, rng, jitter_h)
            if _poses_ok(p0, p1, robots, arena, level):
                if level < strict - 1e-9:
                    _warn_once(
                        (arena.id, "random_relax"),
                        "场地 %s 无法满足随机出生的净空要求 %.2f m，已放宽到 %.2f m",
                        arena.id, strict, level,
                    )
                return p0, p1
    return _fallback_pair(arena, spawn, robots, rng, clearance_min=0.02)


def _sample_near_edge(arena: ArenaSpec, spawn: SpawnConfig,
                      robots: tuple[RobotProfile, RobotProfile],
                      rng: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """近边界出生：一只狗贴边（用于缺陷搜索），另一只在其内侧、朝向它。"""
    edges = _polygon_edges_cached(arena)
    jitter_h = math.radians(spawn.jitter_heading_deg)
    r0 = robots[0]
    extent0 = r0.capsule_half_length + r0.capsule_radius
    target_clear = max(0.05, spawn.min_boundary_clearance_m * 0.2)
    min_sep = _min_facing_separation(robots)
    for _ in range(120):
        (ax, ay), (bx, by) = edges[int(rng.integers(0, len(edges)))]
        t = float(rng.uniform(0.15, 0.85))
        ex, ey = ax + (bx - ax) * t, ay + (by - ay) * t
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            continue
        # CCW 多边形：边的左法向指向内部
        nx, ny = -dy / length, dx / length
        p0_xy = (ex + nx * (extent0 + target_clear), ey + ny * (extent0 + target_clear))
        sep = max(min_sep, float(spawn.separation_m))
        p1_xy = (p0_xy[0] - nx * sep, p0_xy[1] - ny * sep)
        p0, p1 = _facing_poses(p0_xy, p1_xy, rng, jitter_h)
        if _poses_ok(p0, p1, robots, arena, 0.02) and _pose_clearance(
                p0, robots[0], arena) < spawn.min_boundary_clearance_m:
            return p0, p1
    # 兜底：用对称出生
    return _sample_symmetric(arena, spawn, robots, rng)


_EDGE_CACHE: dict[int, list[tuple[tuple[float, float], tuple[float, float]]]] = {}


def _polygon_edges_cached(arena: ArenaSpec) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """多边形边列表（按场地对象缓存，避免每回合重复构造）。"""
    key = id(arena)
    cached = _EDGE_CACHE.get(key)
    if cached is None:
        poly = arena.polygon
        n = len(poly)
        cached = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
        if len(_EDGE_CACHE) > 64:  # 防御：避免用户场地无限增长
            _EDGE_CACHE.clear()
        _EDGE_CACHE[key] = cached
    return cached


def sample_poses(arena: ArenaSpec, spawn: SpawnConfig,
                 robots: tuple[RobotProfile, RobotProfile], rng: Any
                 ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """按 ``SpawnConfig.mode`` 采样两只狗的初始位姿（同 seed 可复现）。"""
    mode = spawn.mode
    if mode == "fixed":
        return _sample_fixed(arena, spawn, robots)
    if mode == "symmetric":
        return _sample_symmetric(arena, spawn, robots, rng)
    if mode == "random":
        return _sample_random(arena, spawn, robots, rng)
    if mode == "near_edge":
        return _sample_near_edge(arena, spawn, robots, rng)
    raise ValueError(f"未知出生点模式: {mode!r}")


def _sample_fixed(arena: ArenaSpec, spawn: SpawnConfig,
                  robots: tuple[RobotProfile, RobotProfile]
                  ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """固定出生点：优先 ``spawn.fixed``，否则使用场地自带的 ``ArenaSpec.spawns``。"""
    fixed = spawn.fixed if spawn.fixed is not None else arena.spawns
    if fixed is None:
        raise ValueError("spawn.mode='fixed' 但未提供 spawn.fixed / arena.spawns")
    poses = tuple((float(x), float(y), wrap_angle(float(h))) for x, y, h in fixed)
    if len(poses) != 2:  # pragma: no cover - types 已校验
        raise ValueError("fixed 出生点必须是 2 个 (x,y,heading)")
    for i, (pose, robot) in enumerate(zip(poses, robots)):
        if _pose_clearance(pose, robot, arena) < 0.0:
            raise ValueError(
                f"固定出生点 #{i} {pose} 不在场地 {arena.id!r} 内（或身体已越界）"
            )
    if capsule_capsule_contact(
            (poses[0][0], poses[0][1]), poses[0][2], robots[0].capsule_half_length,
            robots[0].capsule_radius,
            (poses[1][0], poses[1][1]), poses[1][2], robots[1].capsule_half_length,
            robots[1].capsule_radius).gap <= 0.0:
        raise ValueError("固定出生点让两只狗一开始就接触，请调整 spawn.fixed")
    return poses  # type: ignore[return-value]


def sample_initial_poses(config: MatchConfig, rng: Any
                         ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """按 ``MatchConfig.spawn`` 采样初始位姿（MatchEngine 内部使用）。"""
    robots = (config.agents[0].robot, config.agents[1].robot)
    return sample_poses(config.arena, config.spawn, robots, rng)


# ===========================================================================
# 指标容器
# ===========================================================================


def _new_dog_metrics() -> dict[str, Any]:
    return {
        "distance": 0.0,
        "speed_sum": 0.0,
        "max_speed": 0.0,
        "moving_time": 0.0,
        "min_clearance": math.inf,
        "danger_time": 0.0,
        "danger_entries": 0,
        "in_danger": False,
        "idle_time": 0.0,
        "yaw_reversals": 0,
        "yaw_sign": 0,
        "cmd_delta_sum": 0.0,
        "cmd_count": 0,
        "last_cmd": None,
        "prev_pos": (0.0, 0.0),
        "contact_steps": 0,
    }


# ===========================================================================
# MatchEngine
# ===========================================================================


class MatchEngine:
    """一场 1v1 对局的编排引擎。"""

    def __init__(self, config: MatchConfig) -> None:
        if not isinstance(config, MatchConfig):
            raise TypeError("MatchEngine 需要 MatchConfig")
        self.config: MatchConfig = config
        self._rules: RulesConfig = config.rules
        self._robots: tuple[RobotProfile, RobotProfile] = (
            config.agents[0].robot, config.agents[1].robot,
        )
        self._rng = MatchRandom(int(config.seed))
        self._dt = float(config.dt)
        # 控制周期：control_hz 应能整除物理步频；否则四舍五入到最近的整数步
        stride = int(round((1.0 / float(config.control_hz)) / self._dt))
        self._control_stride = max(1, stride)
        self._control_dt = self._control_stride * self._dt
        if abs(self._control_dt - 1.0 / float(config.control_hz)) > 1e-6:
            logger.warning(
                "control_hz=%.3f 不能被物理步频 %.1f Hz 整除，实际控制周期 %.4f s",
                config.control_hz, 1.0 / self._dt, self._control_dt,
            )

        # ---- 策略（注册表可能尚未加载内置策略；ensure 会容忍缺失）----
        ensure_builtins_loaded()
        self._strategies: tuple[Strategy, Strategy] = (
            create_strategy(config.agents[0].strategy),
            create_strategy(config.agents[1].strategy),
        )
        # ---- 物理与感知 ----
        self._backend: DynamicsBackend = create_backend(config)
        self._perception = PerceptionPipeline(config)

        # ---- 运行状态 ----
        self._started = False
        self._status: str = "ready"
        self._t = 0.0
        self._step_count = 0
        self._round_index = 0
        self._round_t = 0.0
        self._inter_round_t = 0.0
        self._scores: list[float] = [0.0, 0.0]
        self._rounds: list[RoundResult] = []
        self._result: MatchResult | None = None
        self._frames: list[FrameRecord] = []
        self._step_events: list[dict[str, Any]] = []
        self._last_frame: FrameRecord | None = None
        self._frame_accum = 0.0
        self._frame_period = 1.0 / float(config.viz_hz)
        self._cmds: tuple[Action, Action] = (Action(), Action())
        self._error_counts: list[int] = [0, 0]
        self._forced_fail: list[bool] = [False, False]
        self._extra_rounds = 0
        self._pending_round = False
        self._force_finish = False
        self._finish_reason = ""
        self._active_time = 0.0
        self._metrics: list[dict[str, Any]] = [_new_dog_metrics(), _new_dog_metrics()]
        self._pair: dict[str, Any] = {
            "closest": math.inf,
            "near_miss": 0,
            "in_near": False,
            "contact_steps": 0,
        }

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------
    @property
    def strategies(self) -> tuple[Strategy, Strategy]:
        """两只狗的策略实例（A/B 独立）。"""
        return self._strategies

    @property
    def dogs(self) -> tuple[DogState, DogState]:
        """当前真实状态（含引擎注入的移动失效覆盖；给渲染/规则用，不给策略）。"""
        return self._effective_dogs()

    @property
    def result(self) -> MatchResult | None:
        """比赛结果；未结束时为 None。"""
        return self._result

    @property
    def finished(self) -> bool:
        """比赛是否已结束。"""
        return self._status == "match_end" and self._result is not None

    @property
    def status(self) -> str:
        """引擎状态：ready / running / round_end / match_end。"""
        return self._status

    @property
    def t(self) -> float:
        """当前仿真时间（秒，含回合间隔）。"""
        return self._t

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return (f"<MatchEngine seed={self.config.seed} status={self._status} "
                f"t={self._t:.2f} round={self._round_index}>")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def reset(self) -> Snapshot:
        """重置整场比赛（含第 1 回合出生/策略 reset），返回 ready 快照。"""
        self._t = 0.0
        self._step_count = 0
        self._round_index = 0
        self._round_t = 0.0
        self._inter_round_t = 0.0
        self._scores = [0.0, 0.0]
        self._rounds.clear()
        self._result = None
        self._frames.clear()
        self._last_frame = None
        self._step_events = []
        self._frame_accum = 0.0
        self._error_counts = [0, 0]
        self._forced_fail = [False, False]
        self._extra_rounds = 0
        self._pending_round = False
        self._force_finish = False
        self._finish_reason = ""
        self._active_time = 0.0
        self._metrics = [_new_dog_metrics(), _new_dog_metrics()]
        self._pair = {"closest": math.inf, "near_miss": 0, "in_near": False,
                      "contact_steps": 0}
        self._cmds = (Action(), Action())
        self._started = True
        self._status = "ready"

        start_events: list[dict[str, Any]] = [
            make_event(
                0.0, "match_start", (0, 1),
                f"比赛开始：{self.config.arena.name}（seed={self.config.seed}）",
                seed=int(self.config.seed),
                arena_id=self.config.arena.id,
                rounds=int(self._rules.rounds),
                backend=str(self.config.backend),
            )
        ]
        start_events.extend(self._begin_round(0))
        self._step_events = start_events
        self._record_frame(0.0, start_events)
        self._frame_accum = 0.0
        return self.snapshot()

    def close(self) -> None:
        """释放策略/后端资源（可重复调用）。"""
        for i, strategy in enumerate(self._strategies):
            try:
                strategy.close()
            except Exception as exc:  # pragma: no cover - 防御
                logger.warning("策略 close() 异常 dog=%d: %s", i, exc)
        try:
            self._backend.close()
        except Exception as exc:  # pragma: no cover - 防御
            logger.warning("物理后端 close() 异常: %s", exc)

    # ------------------------------------------------------------------
    # 单步推进
    # ------------------------------------------------------------------
    def step(self) -> Snapshot:
        """推进一个物理步 ``config.dt``，返回该步快照。"""
        # 已结束：幂等返回（不改变结果、不再产生事件）
        if self._status == "match_end":
            self._step_events = []
            self._last_frame = None
            return self.snapshot()

        if not self._started:
            self.reset()
            self._step_events = []
            self._last_frame = None

        self._step_events = []
        self._last_frame = None

        if self._status == "ready":
            self._status = "running"
        if self._status == "round_end":
            return self._step_inter_round()

        # ---- 1) 控制周期：调用策略 ----
        if self._step_count % self._control_stride == 0:
            self._poll_strategies()

        # ---- 2) 物理推进 ----
        self._t += self._dt
        self._round_t += self._dt
        self._active_time += self._dt
        self._backend.step(self._cmds, self._dt)
        raw_dogs = self._backend.dogs

        # ---- 3) 感知更新（策略下一步会看到本步的真实状态估计）----
        self._perception.update(self._t, raw_dogs)

        # ---- 4) 规则判定（含边界净空，供指标统计）----
        contacts = self._backend.contact_pairs()
        effective = self._effective_dogs()
        evaluation = rules_lib.judge_round_step(
            t=self._t,
            round_t=self._round_t,
            dogs=effective,
            robots=self._robots,
            rules=self._rules,
            arena=self.config.arena,
            contact_pairs=contacts,
        )
        decision = evaluation.decision
        # 整场安全上限：本步规则未终止时，强制按超时结束当前回合
        safety_reason = self._safety_limit_reason()
        if decision is None and safety_reason is not None:
            decision = rules_lib.timeout_decision(
                t=self._t, round_t=self._round_t, dogs=effective,
                robots=self._robots, rules=self._rules, arena=self.config.arena,
                reason=safety_reason,
            )
            self._force_finish = True
            self._finish_reason = safety_reason

        # ---- 5) 指标统计（用真实状态 + 本步净空）----
        self._update_metrics(raw_dogs, contacts, evaluation.clearances)

        # ---- 6) 帧录制 + 回合结束 ----
        self._frame_accum += self._dt
        events = self._step_events
        if decision is not None:
            events.extend(decision.events)
            self._apply_round_end(decision, events)
        if decision is not None or self._frame_accum >= self._frame_period - 1e-9:
            self._record_frame(self._t, events)
            # 时间累加式采样：扣减一个周期，保证长期平均帧率等于 viz_hz
            self._frame_accum = max(0.0, self._frame_accum - self._frame_period)
        self._step_count += 1
        return self.snapshot()

    def run(self, on_snapshot: Callable[[Snapshot], None] | None = None,
            max_steps: int | None = None) -> MatchResult:
        """跑完整场比赛（自动 reset；未结束时逐物理步推进）。

        ``on_snapshot`` 每个物理步回调一次（含回合结束/比赛结束快照）；
        ``max_steps`` 为保护上限，达到后强制结束比赛（``stats.finish_reason="max_steps"``）。
        """
        if not self._started:
            self.reset()
        steps = 0
        while not self.finished:
            if max_steps is not None and steps >= max_steps:
                self._finish_reason = "max_steps"
                self._force_finish = True
                self._finish_match("max_steps", self._step_events)
                break
            snap = self.step()
            steps += 1
            if on_snapshot is not None:
                on_snapshot(snap)
        assert self._result is not None  # while 条件保证
        return self._result

    # ------------------------------------------------------------------
    # 回合开始/结束
    # ------------------------------------------------------------------
    def _begin_round(self, round_index: int) -> list[dict[str, Any]]:
        """开始一个新回合：出生、重置后端/感知/策略，返回 round_start 事件列表。"""
        self._round_index = int(round_index)
        self._round_t = 0.0
        self._inter_round_t = 0.0
        self._error_counts = [0, 0]
        self._forced_fail = [False, False]
        self._cmds = (Action(), Action())
        for m in self._metrics:
            m["in_danger"] = False
            m["yaw_sign"] = 0
            m["last_cmd"] = None
        self._pair["in_near"] = False

        poses = sample_initial_poses(self.config, self._rng.spawn_rng(round_index))
        proc_rng = self._rng.proc_rng(round_index)
        self._backend.reset(self.config, poses, proc_rng)
        self._perception.reset(
            round_index, poses,
            (self._rng.sensor_rng(0, round_index), self._rng.sensor_rng(1, round_index)),
            self._t,
        )
        event = make_event(
            self._t, "round_start", (0, 1),
            f"第 {round_index + 1} 回合开始",
            round_index=int(round_index),
            poses=[[round(p[0], 4), round(p[1], 4), round(p[2], 6)] for p in poses],
        )
        events: list[dict[str, Any]] = [event]
        for i in (0, 1):
            self._reset_strategy(i, round_index, events)
        for i in (0, 1):
            pose = poses[i]
            self._metrics[i]["prev_pos"] = (pose[0], pose[1])
        return events

    def _reset_strategy(self, dog: int, round_index: int,
                        events: list[dict[str, Any]]) -> None:
        """回合开始时重置策略；异常隔离（只记事件/日志，不中断比赛）。"""
        agent = self.config.agents[dog]
        opponent = self.config.agents[1 - dog]
        ctx = MatchContext(
            self_id=dog,
            arena=self.config.arena,
            robot=agent.robot,
            seed=self._rng.strategy_seed(dog, round_index),
            round_index=int(round_index),
            control_hz=float(self.config.control_hz),
            opponent_name=opponent.display_name or opponent.strategy.display_name
            or opponent.strategy.id,
        )
        try:
            self._strategies[dog].reset(ctx)
        except Exception as exc:
            logger.warning("策略 reset() 异常 dog=%d strategy=%s: %s",
                           dog, agent.strategy.id, exc)
            events.append(make_event(
                self._t, "strategy_error", (dog,),
                f"{'A' if dog == 0 else 'B'} 策略 reset() 异常：{type(exc).__name__}: {exc}",
                dog=dog, phase="reset",
            ))

    def _step_inter_round(self) -> Snapshot:
        """回合间隔推进（仿真时间流逝，不计入回合时间）。"""
        self._inter_round_t += self._dt
        self._t += self._dt
        if self._inter_round_t + 1e-9 < self._rules.inter_round_seconds:
            return self.snapshot()
        if not self._pending_round:  # 理论上不会发生
            self._finish_match(self._finish_reason or "rounds_complete", self._step_events)
            return self.snapshot()
        self._pending_round = False
        events = self._begin_round(self._round_index + 1)
        self._status = "running"
        self._step_events = events
        self._record_frame(self._t, events)
        self._frame_accum = 0.0
        return self.snapshot()

    def _apply_round_end(self, decision: rules_lib.RoundDecision,
                         events: list[dict[str, Any]]) -> None:
        """记录回合结果、累加比分，并决定"继续下一回合 or 结束比赛"。"""
        result = RoundResult(
            index=int(self._round_index),
            outcome=str(decision.outcome),
            winner=decision.winner,
            points=(float(decision.points[0]), float(decision.points[1])),
            duration=float(self._round_t),
            reason=str(decision.reason),
        )
        self._rounds.append(result)
        self._scores[0] += float(decision.points[0])
        self._scores[1] += float(decision.points[1])
        events.append(make_event(
            self._t, "round_end", (0, 1),
            f"第 {self._round_index + 1} 回合结束：{rules_lib.outcome_text(result.outcome)}",
            round_index=int(self._round_index),
            outcome=result.outcome,
            winner=result.winner,
            points=list(result.points),
            scores=list(self._scores),
            duration=round(result.duration, 6),
        ))
        self._status = "round_end"
        if self._force_finish or not self._needs_more_rounds():
            self._finish_match(self._finish_reason or "rounds_complete", events)
        else:
            self._pending_round = True
            self._inter_round_t = 0.0

    def _needs_more_rounds(self) -> bool:
        """还需要继续比赛吗（含突然死亡加赛）。"""
        played = len(self._rounds)
        if played < int(self._rules.rounds):
            return True
        if not self._rules.sudden_death:
            return False
        if self._scores[0] != self._scores[1]:
            return False
        if self._extra_rounds >= _MAX_SUDDEN_DEATH_ROUNDS:
            return False
        # 时间预算：加赛必须能在整场上限内完成
        limit = min(float(self._rules.max_match_seconds),
                    float(self.config.max_sim_seconds))
        if self._t + float(self._rules.round_seconds) > limit:
            return False
        self._extra_rounds += 1
        return True

    def _safety_limit_reason(self) -> str | None:
        """整场硬性时间上限检查（返回中文原因，未触发返回 None）。"""
        if self._t >= float(self.config.max_sim_seconds) - 1e-9:
            return f"达到引擎安全上限 max_sim_seconds={self.config.max_sim_seconds:g}s"
        if self._t >= float(self._rules.max_match_seconds) - 1e-9:
            return f"达到整场上限 max_match_seconds={self._rules.max_match_seconds:g}s"
        return None

    def _finish_match(self, finish_reason: str, events: list[dict[str, Any]] | None) -> None:
        """计算 MatchResult 并置为 match_end（可重复调用，幂等）。"""
        if self._result is not None:
            return
        score = (float(self._scores[0]), float(self._scores[1]))
        winner = 0 if score[0] > score[1] else (1 if score[1] > score[0] else None)
        self._finish_reason = finish_reason
        self._result = MatchResult(
            config=self.config,
            rounds=tuple(self._rounds),
            score=score,
            winner=winner,
            stats=self._build_stats(finish_reason),
            replay_id=None,
            elapsed_sim_s=float(self._t),
            schema_version=SCHEMA_MATCH,
        )
        self._status = "match_end"
        if events is not None:
            events.append(make_event(
                self._t, "match_end", (0, 1),
                f"比赛结束：{'A 胜' if winner == 0 else ('B 胜' if winner == 1 else '平局')} "
                f"{score[0]:g}:{score[1]:g}",
                winner=winner,
                score=list(score),
                finish_reason=finish_reason,
                rounds=[r.to_dict() for r in self._rounds],
            ))

    # ------------------------------------------------------------------
    # 策略调用
    # ------------------------------------------------------------------
    def _poll_strategies(self) -> None:
        """控制周期：构造 Observation 并调用两只狗的策略（异常隔离）。"""
        round_time_left = max(0.0, float(self._rules.round_seconds) - self._round_t)
        obs0, obs1 = self._perception.observations(
            t=self._t,
            round_index=int(self._round_index),
            round_time_left=round_time_left,
            scores=(float(self._scores[0]), float(self._scores[1])),
        )
        observations = (obs0, obs1)
        commands: list[Action] = []
        for dog in (0, 1):
            agent = self.config.agents[dog]
            if self._forced_fail[dog]:
                commands.append(Action())
                continue
            try:
                raw = self._strategies[dog].act(observations[dog])
            except Exception as exc:
                self._note_strategy_error(dog, exc, phase="act")
                commands.append(Action())
                continue
            action = self._sanitize_action(raw)
            if action is None:
                logger.warning("策略返回非法 Action dog=%d strategy=%s: %r",
                               dog, agent.strategy.id, raw)
                self._error_counts[dog] += 1
                self._step_events.append(make_event(
                    self._t, "strategy_error", (dog,),
                    f"{'A' if dog == 0 else 'B'} 策略返回非法动作（按全零处理）",
                    dog=dog, phase="invalid_action",
                ))
                self._maybe_force_mobility_failure(dog)
                commands.append(Action())
                continue
            self._error_counts[dog] = 0
            commands.append(action)
            # 指令抖动指标（每控制周期更新）
            m = self._metrics[dog]
            last = m["last_cmd"]
            if last is not None:
                delta = math.sqrt((action.vx - last[0]) ** 2
                                  + (action.vy - last[1]) ** 2
                                  + (action.wz - last[2]) ** 2)
                m["cmd_delta_sum"] += delta
                m["cmd_count"] += 1
            m["last_cmd"] = (action.vx, action.vy, action.wz)
        self._cmds = (commands[0], commands[1])

    def _sanitize_action(self, raw: Any) -> Action | None:
        """校验策略返回值：Action/dict → Action；NaN/inf/非法类型 → None。"""
        if isinstance(raw, Action):
            action = raw
        elif isinstance(raw, dict):
            try:
                action = Action.from_dict(raw)
            except (TypeError, ValueError):
                return None
        else:
            return None
        values = (float(action.vx), float(action.vy), float(action.wz))
        if not all(math.isfinite(v) for v in values):
            return None
        return Action(
            vx=clamp(values[0], -_ACTION_ENVELOPE, _ACTION_ENVELOPE),
            vy=clamp(values[1], -_ACTION_ENVELOPE, _ACTION_ENVELOPE),
            wz=clamp(values[2], -_ACTION_ENVELOPE, _ACTION_ENVELOPE),
        )

    def _note_strategy_error(self, dog: int, exc: Exception, phase: str) -> None:
        """记录一次策略异常；连续 >5 次时判定该狗移动失效。"""
        self._error_counts[dog] += 1
        who = "A" if dog == 0 else "B"
        logger.warning("策略异常 dog=%d strategy=%s phase=%s（连续 %d 次）: %s: %s",
                       dog, self.config.agents[dog].strategy.id, phase,
                       self._error_counts[dog], type(exc).__name__, exc)
        self._step_events.append(make_event(
            self._t, "strategy_error", (dog,),
            f"{who} 策略异常：{type(exc).__name__}: {exc}",
            dog=dog, phase=phase, count=self._error_counts[dog],
        ))
        self._maybe_force_mobility_failure(dog)

    def _maybe_force_mobility_failure(self, dog: int) -> None:
        """连续异常超过阈值 → 该狗按移动失效判负（DESIGN §11.5.1）。"""
        if self._forced_fail[dog]:
            return
        if self._error_counts[dog] <= _MAX_CONSECUTIVE_ERRORS:
            return
        self._forced_fail[dog] = True
        who = "A" if dog == 0 else "B"
        logger.warning("策略连续异常 >%d 次，判定 %s 移动失效",
                       _MAX_CONSECUTIVE_ERRORS, who)
        self._step_events.append(make_event(
            self._t, "mobility_failure", (dog,),
            f"{who} 策略连续异常 >{_MAX_CONSECUTIVE_ERRORS} 次，判定移动失效",
            dog=dog, source="strategy_error",
        ))

    # ------------------------------------------------------------------
    # 状态/指标
    # ------------------------------------------------------------------
    def _effective_dogs(self) -> tuple[DogState, DogState]:
        """真实状态 + 引擎覆盖（策略异常导致的移动失效、本步接触标记）。"""
        raw = tuple(self._backend.dogs)
        contact_dogs: set[int] = set()
        for pair in self._backend.contact_pairs():
            for d in pair:
                contact_dogs.add(int(d))
        out: list[DogState] = []
        for i in range(2):
            state = raw[i]
            out.append(DogState(
                id=i,
                pos=(float(state.pos[0]), float(state.pos[1])),
                heading=float(state.heading),
                vel_body=(float(state.vel_body[0]), float(state.vel_body[1])),
                yaw_rate=float(state.yaw_rate),
                mobility_ok=bool(state.mobility_ok) and not self._forced_fail[i],
                contact=i in contact_dogs,
                joint_pos=state.joint_pos,
                base_z=state.base_z,
                base_quat=state.base_quat,
            ))
        return (out[0], out[1])

    def _update_metrics(self, dogs: tuple[DogState, DogState],
                        contacts: tuple[tuple[int, int], ...],
                        clearances: tuple[float, float]) -> None:
        """每个物理步更新行为指标（真实状态；§7）。"""
        dt = self._dt
        for i in (0, 1):
            m = self._metrics[i]
            state = dogs[i]
            px, py = float(state.pos[0]), float(state.pos[1])
            prev = m["prev_pos"]
            m["distance"] += math.hypot(px - prev[0], py - prev[1])
            m["prev_pos"] = (px, py)
            speed = math.hypot(float(state.vel_body[0]), float(state.vel_body[1]))
            m["speed_sum"] += speed * dt
            if speed > m["max_speed"]:
                m["max_speed"] = speed
            if speed >= MOVING_SPEED_MPS:
                m["moving_time"] += dt
            clearance = float(clearances[i])
            if clearance < m["min_clearance"]:
                m["min_clearance"] = clearance
            if clearance < DANGER_CLEARANCE_M:
                m["danger_time"] += dt
                if not m["in_danger"]:
                    m["danger_entries"] += 1
                    m["in_danger"] = True
            else:
                m["in_danger"] = False
            # 卡住检测：速度几乎为 0 但仍有控制指令
            cmd = self._cmds[i]
            cmd_norm = abs(cmd.vx) + abs(cmd.vy) + 0.3 * abs(cmd.wz)
            if speed < MOVING_SPEED_MPS and cmd_norm > 0.05:
                m["idle_time"] += dt
            # 偏航反转
            yaw = float(state.yaw_rate)
            sign = 1 if yaw > 0.1 else (-1 if yaw < -0.1 else 0)
            if sign != 0:
                if m["yaw_sign"] != 0 and sign != m["yaw_sign"]:
                    m["yaw_reversals"] += 1
                m["yaw_sign"] = sign
        # ---- 两狗接近指标 ----
        contact = capsule_capsule_contact(
            dogs[0].pos, dogs[0].heading, self._robots[0].capsule_half_length,
            self._robots[0].capsule_radius,
            dogs[1].pos, dogs[1].heading, self._robots[1].capsule_half_length,
            self._robots[1].capsule_radius,
        )
        gap = contact.gap
        if gap < self._pair["closest"]:
            self._pair["closest"] = gap
        if 0.0 < gap < 0.25:
            if not self._pair["in_near"]:
                self._pair["near_miss"] += 1
                self._pair["in_near"] = True
        else:
            self._pair["in_near"] = False
        if contacts:
            self._pair["contact_steps"] += len(contacts)
            for i in (0, 1):
                self._metrics[i]["contact_steps"] += 1

    def _build_stats(self, finish_reason: str) -> dict[str, Any]:
        """构造 ``MatchResult.stats``（§7 指标，可 JSON 序列化）。"""
        active = max(float(self._active_time), 1e-9)
        rounds_won = [0, 0]
        for r in self._rounds:
            if r.winner in (0, 1):
                rounds_won[r.winner] += 1
        dog_stats: list[dict[str, Any]] = []
        for i in (0, 1):
            m = self._metrics[i]
            agent = self.config.agents[i]
            min_clear = m["min_clearance"]
            dog_stats.append({
                "id": i,
                "display_name": agent.display_name or agent.strategy.id,
                "strategy_id": agent.strategy.id,
                "strategy_params": dict(agent.strategy.params),
                "robot_id": agent.robot.id,
                "sensor_id": agent.sensor.id,
                "distance_traveled_m": round(m["distance"], 4),
                "avg_speed_mps": round(m["speed_sum"] / active, 4),
                "max_speed_mps": round(m["max_speed"], 4),
                "time_moving_ratio": round(m["moving_time"] / active, 4),
                "min_boundary_clearance_m": (round(min_clear, 4)
                                             if math.isfinite(min_clear) else None),
                "time_in_danger_s": round(m["danger_time"], 4),
                "danger_entries": int(m["danger_entries"]),
                "idle_time_s": round(m["idle_time"], 4),
                "yaw_reversals_per_s": round(m["yaw_reversals"] / active, 4),
                "cmd_smoothness": round(m["cmd_delta_sum"] / max(m["cmd_count"], 1), 4),
                "near_miss_count": int(self._pair["near_miss"]),
                "contact_steps": int(m["contact_steps"]),
                "rounds_won": int(rounds_won[i]),
            })
        outcome_counts = Counter(r.outcome for r in self._rounds)
        closest = self._pair["closest"]
        return {
            "finish_reason": finish_reason,
            "backend": str(self.config.backend),
            "seed": int(self.config.seed),
            "arena": {
                "id": self.config.arena.id,
                "name": self.config.arena.name,
                "area_m2": round(self.config.arena.area, 4),
            },
            "rules": self.config.rules.to_dict(),
            "dogs": dog_stats,
            "scores": [float(self._scores[0]), float(self._scores[1])],
            "winner": (0 if self._scores[0] > self._scores[1]
                       else (1 if self._scores[1] > self._scores[0] else None)),
            "rounds": [r.to_dict() for r in self._rounds],
            "round_count": len(self._rounds),
            "outcome_counts": dict(sorted(outcome_counts.items())),
            "rounds_won": rounds_won,
            "closest_approach_m": round(closest, 4) if math.isfinite(closest) else None,
            "near_miss_count": int(self._pair["near_miss"]),
            "contact_steps": int(self._pair["contact_steps"]),
            "collision_count": int(outcome_counts.get("collision", 0)),
            "active_sim_s": round(active, 4),
            "elapsed_sim_s": round(float(self._t), 4),
            "sudden_death_rounds": int(self._extra_rounds),
        }

    # ------------------------------------------------------------------
    # 帧 / 快照 / 回放
    # ------------------------------------------------------------------
    def _record_frame(self, t: float, events: list[dict[str, Any]]) -> FrameRecord:
        """按 viz 帧格式录制一帧（关键事件时强制补录）。"""
        effective = self._effective_dogs()
        dog_items: list[dict[str, Any]] = []
        for state in effective:
            item: dict[str, Any] = {
                "p": [float(state.pos[0]), float(state.pos[1])],
                "h": float(state.heading),
                "v": [float(state.vel_body[0]), float(state.vel_body[1])],
                "w": float(state.yaw_rate),
                "alive": bool(state.mobility_ok),
            }
            if state.joint_pos is not None:
                item["joint"] = [float(v) for v in state.joint_pos]
            if state.base_z is not None:
                item["base"] = {"z": float(state.base_z)}
                if state.base_quat is not None:
                    item["base"]["q"] = [float(v) for v in state.base_quat]
            dog_items.append(item)
        frame = FrameRecord(
            t=float(t),
            dogs=tuple(dog_items),
            believed=self._perception.believed(),
            events=tuple(events),
            round_index=int(self._round_index),
        )
        self._frames.append(frame)
        self._last_frame = frame
        return frame

    def _round_time_left(self) -> float:
        if self._status in ("ready", "running"):
            return max(0.0, float(self._rules.round_seconds) - self._round_t)
        return 0.0

    def snapshot(self) -> Snapshot:
        """获取当前快照（不推进仿真）。"""
        return Snapshot(
            t=float(self._t),
            status=self._status,  # type: ignore[arg-type]
            round_index=int(self._round_index),
            round_time_left=self._round_time_left(),
            scores=(float(self._scores[0]), float(self._scores[1])),
            dogs=self._effective_dogs(),
            believed=self._perception.believed(),
            events=tuple(self._step_events),
            result=self._result,
            frame=self._last_frame,
        )

    def build_replay(self) -> Replay:
        """构造回放对象（必须在比赛结束后调用）。"""
        result = self._result
        if result is None:
            raise RuntimeError("比赛尚未结束，无法构建回放（请先 run() 或 step() 到 match_end）")
        return Replay(
            schema_version=SCHEMA_REPLAY,
            config=self.config,
            result=result.to_dict(),
            frames=tuple(self._frames),
            fps=float(self.config.viz_hz),
            created_at="",
            replay_id="",
        )


# ===========================================================================
# 工厂与配置加载
# ===========================================================================


def make_engine(config: MatchConfig) -> MatchEngine:
    """工厂：按 ``config.backend`` 选择物理后端创建引擎（DESIGN §11.5.1）。"""
    return MatchEngine(config)


# ---------------------------------------------------------------------------
# 配置解析
# ---------------------------------------------------------------------------


def _parse_scalar(text: str) -> Any:
    """把 CLI/配置文件里的字符串参数转成 bool/int/float/str。"""
    value = text.strip()
    low = value.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null", ""):
        return None
    try:
        if value.lstrip("+-").isdigit():
            return int(value)
    except ValueError:  # pragma: no cover
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _parse_strategy(value: Any) -> StrategySpec:
    """解析策略规格：``"id"`` / ``"id:k=v,k=v"`` / ``{"id","params"}`` / StrategySpec。"""
    if isinstance(value, StrategySpec):
        return value
    if isinstance(value, str):
        sid, _, rest = value.partition(":")
        params: dict[str, Any] = {}
        for chunk in rest.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            key, _, raw = chunk.partition("=")
            key = key.strip()
            if not key:
                raise ValueError(f"策略参数语法错误（应为 k=v）: {chunk!r}")
            params[key] = _parse_scalar(raw)
        return StrategySpec(id=sid.strip(), params=params)
    if isinstance(value, dict):
        sid = value.get("id") or value.get("strategy_id")
        if not sid:
            raise ValueError(f"策略配置缺少 id: {value!r}")
        params = value.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"策略参数必须是 dict: {params!r}")
        return StrategySpec(id=str(sid), params=dict(params),
                            display_name=str(value.get("display_name", "")))
    raise TypeError(f"无法解析策略配置: {value!r}")


def _parse_agent(value: Any) -> AgentConfig:
    """解析单只狗的配置。"""
    if isinstance(value, AgentConfig):
        return value
    if isinstance(value, str):  # 只给策略 id
        value = {"strategy": value}
    if not isinstance(value, dict):
        raise TypeError(f"无法解析 agent 配置: {value!r}")
    strategy = _parse_strategy(value.get("strategy", value.get("strategy_id", "")))
    robot = profiles.get_robot(value.get("robot", profiles.DEFAULT_ROBOT))
    sensor = profiles.get_sensor(value.get("sensor", profiles.DEFAULT_SENSOR))
    display_name = str(value.get("display_name", "") or "")
    if not display_name:
        display_name = strategy.display_name or strategy.id
    return AgentConfig(strategy=strategy, robot=robot, sensor=sensor,
                       display_name=display_name)


def _parse_arena(value: Any) -> ArenaSpec:
    """解析场地：预设名 / ``{"arena_id"}`` / ``{"polygon"}`` / ArenaSpec。"""
    if isinstance(value, ArenaSpec):
        return value
    if isinstance(value, str):
        return arenas_lib.get_arena(value)
    if isinstance(value, dict):
        if "arena_id" in value:
            return arenas_lib.get_arena(str(value["arena_id"]))
        if "polygon" in value:
            return arenas_lib.arena_from_dict(value)
        if "id" in value:
            try:
                return arenas_lib.get_arena(str(value["id"]))
            except KeyError:
                return arenas_lib.arena_from_dict(value)
    raise TypeError(f"无法解析场地配置: {value!r}")


def match_config_from_dict(data: dict[str, Any]) -> MatchConfig:
    """从字典构造 :class:`MatchConfig`（支持预设名/id/dict 混用；供 CLI/场景文件）。

    兼容格式示例::

        arena: square_4m
        agents:
          - {strategy: hold_center, robot: lite3_pro, sensor: realistic}
          - {strategy: "keep_distance:distance=1.2", sensor: harsh}
        rules: official_corrected
        spawn: symmetric
        seed: 42
    """
    if not isinstance(data, dict):
        raise TypeError("match 配置必须是 dict")
    # 支持 {"match": {...}} 外层包装（场景文件常用）
    if isinstance(data.get("match"), dict):
        data = data["match"]

    arena_raw = data.get("arena", data.get("arena_id"))
    if arena_raw is None:
        raise ValueError("缺少 arena（预设 id 或场地 dict）")
    arena = _parse_arena(arena_raw)

    agents_raw = data.get("agents")
    if agents_raw is None:
        a_raw = data.get("agent_a", data.get("a"))
        b_raw = data.get("agent_b", data.get("b"))
        if a_raw is None or b_raw is None:
            raise ValueError("缺少 agents（或 agent_a/agent_b）")
        agents_raw = [a_raw, b_raw]
    if isinstance(agents_raw, dict):
        agents_raw = [agents_raw.get("a"), agents_raw.get("b")]
    agents_list = list(agents_raw)
    if len(agents_list) != 2:
        raise ValueError(f"agents 必须正好 2 个（v1 只支持 1v1），收到 {len(agents_list)} 个")
    agents = tuple(_parse_agent(a) for a in agents_list)

    rules = profiles.get_rules(data.get("rules", profiles.DEFAULT_RULES))
    spawn = profiles.get_spawn(data.get("spawn", profiles.DEFAULT_SPAWN))

    backend_options = data.get("backend_options") or {}
    if not isinstance(backend_options, dict):
        raise ValueError("backend_options 必须是 dict")

    return MatchConfig(
        arena=arena,
        agents=agents,  # type: ignore[arg-type]
        rules=rules,
        spawn=spawn,
        seed=int(data.get("seed", 0)),
        dt=float(data.get("dt", 0.01)),
        control_hz=float(data.get("control_hz", 50.0)),
        viz_hz=float(data.get("viz_hz", 30.0)),
        backend=str(data.get("backend", "planar")),  # type: ignore[arg-type]
        backend_options=dict(backend_options),
        record=bool(data.get("record", True)),
        max_sim_seconds=float(data.get("max_sim_seconds", 300.0)),
        label=str(data.get("label", "")),
    )


def load_match_config(path: str | Path | dict[str, Any]) -> MatchConfig:
    """加载比赛配置：``.json`` / ``.yaml`` / ``.yml``（也接受已解析 dict）。

    配置允许省略字段（使用默认值），详见 :func:`match_config_from_dict`。
    """
    if isinstance(path, dict):
        return match_config_from_dict(path)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"比赛配置文件不存在: {p}")
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    data: Any
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - requirements 已包含
            raise RuntimeError("读取 YAML 需要 PyYAML，请先安装") from exc
        data = yaml.safe_load(text)
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            try:
                import yaml  # type: ignore
            except ImportError as exc:  # pragma: no cover
                raise ValueError(f"无法解析配置文件 {p}（既不是 JSON 也不是 YAML）") from exc
            data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"比赛配置根节点必须是映射: {p}")
    return match_config_from_dict(data)

"""内置策略共享工具箱（STRAT 私有模块，不属于冻结契约）。

这里只放**纯函数与只读工具**：几何/边界、感知目标筛选、机体速度换算、
通用驱动与安全兜底。所有信息都来自 ``Observation``（策略的唯一输入），
不读取引擎真实状态；只依赖 ``math`` / ``lite3_arena.core.types`` /
``lite3_arena.strategies.base``。

内置策略的约定用法::

    @register_strategy
    class Foo(BuiltinStrategy):
        id = "foo"
        ...
        def act(self, obs):
            self._begin(obs)                 # 同步 t/dt/arena（未 reset 也安全）
            guard = boundary_guard(obs, self.limits, self.params["safe_margin"])
            if guard is not None:
                return guard                 # 边界危险优先自保
            ...

几个容易踩错的约定（详见 docs/策略开发指南.md）：

- ``Action`` 是**机体坐标系**速度指令（vx 前、vy 左、wz 逆时针），
  世界系向量要用 :func:`action_from_world` 转换，不要直接塞进 Action。
- 边界判负用"认知位置"（``obs.pos``），不完美感知下会漂移；
  内置策略统一用 :func:`boundary_guard` 做兜底。
- ``obs.opponent is None`` 表示超过 ``lost_after_s`` 没有新测量，
  此时应进入搜索/巡视，而不是继续朝旧位置盲冲。
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, NamedTuple

from lite3_arena.core.types import (
    Action,
    ArenaSpec,
    MatchContext,
    Observation,
    OpponentObservation,
    RobotProfile,
    wrap_angle,
)
from lite3_arena.strategies.base import Strategy, clamp, make_rng

__all__ = [
    "DEFAULT_LIMITS",
    "DEFAULT_VX_MAX",
    "DEFAULT_VX_MIN",
    "DEFAULT_VY_MAX",
    "DEFAULT_WZ_MAX",
    "DANGER_CLEARANCE",
    "Limits",
    "BoundaryInfo",
    "BuiltinStrategy",
    "limits_from_robot",
    "boundary_info",
    "arena_center",
    "arena_inradius",
    "unit",
    "world_velocity",
    "bearing_of",
    "fresh_opponent",
    "opponent_distance",
    "opponent_clearance",
    "opponent_heading_est",
    "opponent_predict",
    "closing_speed",
    "predicted_min_distance",
    "boundary_pull",
    "action_from_world",
    "drive_to_point",
    "boundary_guard",
    "contact_guard",
    "search_action",
    "hold_action",
    "time_pressure",
    "endgame_intent",
    "pulse_active",
]

# ---------------------------------------------------------------------------
# 常量与机器人限幅
# ---------------------------------------------------------------------------

#: 与 ``RobotProfile`` 默认值一致的兜底限幅。``reset(ctx)`` 之前调用 ``act``
#: （例如单元测试直接构造假观测）也不会输出超限指令。
DEFAULT_VX_MAX = 1.20
DEFAULT_VX_MIN = -0.60
DEFAULT_VY_MAX = 0.50
DEFAULT_WZ_MAX = 2.60

#: DESIGN §7 定义的"边界危险区"：净空 < 0.30 m 记为 time_in_danger。
DANGER_CLEARANCE = 0.30


class Limits(NamedTuple):
    """一只狗的可用速度/角速度范围（来自 RobotProfile）。"""

    vx_max: float = DEFAULT_VX_MAX
    vx_min: float = DEFAULT_VX_MIN
    vy_max: float = DEFAULT_VY_MAX
    wz_max: float = DEFAULT_WZ_MAX


DEFAULT_LIMITS = Limits()


def limits_from_robot(robot: RobotProfile | None) -> Limits:
    """从 ``MatchContext.robot`` 读取限幅；``None`` 时用标定默认值。"""
    if robot is None:
        return DEFAULT_LIMITS
    return Limits(
        vx_max=float(robot.vx_max),
        vx_min=float(robot.vx_min),
        vy_max=float(robot.vy_max),
        wz_max=float(robot.wz_max),
    )


# ---------------------------------------------------------------------------
# 基础数学
# ---------------------------------------------------------------------------


def unit(dx: float, dy: float) -> tuple[float, float]:
    """单位向量；零向量退化为 (1, 0)，保证输出永远有限。"""
    length = math.hypot(dx, dy)
    if length < 1e-9:
        return (1.0, 0.0)
    return (float(dx) / length, float(dy) / length)


def bearing_of(obs: Observation, point: tuple[float, float]) -> float:
    """世界系目标相对机头的方位角（0=正前，正=偏左）。"""
    return wrap_angle(math.atan2(point[1] - obs.pos[1], point[0] - obs.pos[0]) - obs.heading)


def world_velocity(obs: Observation) -> tuple[float, float]:
    """机体速度（认知）→ 世界速度。"""
    c, s = math.cos(obs.heading), math.sin(obs.heading)
    vx, vy = float(obs.vel_body[0]), float(obs.vel_body[1])
    return (vx * c - vy * s, vx * s + vy * c)


# ---------------------------------------------------------------------------
# 场地几何：中心、内切圆、最近边界
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _arena_center_cached(arena: ArenaSpec) -> tuple[float, float]:
    poly = arena.polygon
    n = len(poly)
    vx = sum(p[0] for p in poly) / n
    vy = sum(p[1] for p in poly) / n
    minx, miny, maxx, maxy = arena.bounds
    candidates = (
        arena.centroid,
        (vx, vy),
        (0.5 * (minx + maxx), 0.5 * (miny + maxy)),
    )
    # 质心对凹多边形可能在外部；取"净空最大"的候选点作为安全中心。
    return max(candidates, key=lambda p: arena.signed_clearance(p))


def arena_center(arena: ArenaSpec) -> tuple[float, float]:
    """场地"安全中心"（凹多边形也保证在内部，且尽量远离边界）。"""
    return _arena_center_cached(arena)


@lru_cache(maxsize=64)
def _arena_inradius_cached(arena: ArenaSpec) -> float:
    return max(0.0, arena.signed_clearance(arena_center(arena)))


def arena_inradius(arena: ArenaSpec) -> float:
    """以安全中心为圆心的内切圆半径估计（策略按场地尺度缩放参数用）。"""
    return _arena_inradius_cached(arena)


class BoundaryInfo(NamedTuple):
    """最近边界的信息（用于边界安全与贴边切向移动）。"""

    signed: float                  # 到边界带符号距离，内部为正
    inward: tuple[float, float]    # 指向场地内部的单位法向
    tangent: tuple[float, float]   # 沿边界逆时针方向的单位切向
    closest: tuple[float, float]   # 边界上的最近点


def boundary_info(pos: tuple[float, float], arena: ArenaSpec) -> BoundaryInfo:
    """求点到最近多边形边的距离/内法向。O(顶点数)，9~20 顶点完全够用。"""
    poly = arena.polygon
    n = len(poly)
    px, py = float(pos[0]), float(pos[1])
    best_d2 = math.inf
    nx = ny = 1.0
    qx = qy = 0.0
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        ex, ey = bx - ax, by - ay
        length2 = ex * ex + ey * ey
        if length2 <= 1e-18:
            continue
        t = ((px - ax) * ex + (py - ay) * ey) / length2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        cx, cy = ax + t * ex, ay + t * ey
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            qx, qy = cx, cy
            length = math.sqrt(length2)
            # 场地按 CCW 存储、内部在边左侧 → 左法向 (-ey, ex) 指向内部。
            nx, ny = -ey / length, ex / length
    if best_d2 is math.inf:  # pragma: no cover - ArenaSpec 至少 3 个顶点
        return BoundaryInfo(0.0, (1.0, 0.0), (0.0, 1.0), (px, py))
    dist = math.sqrt(best_d2)
    signed = dist if arena.contains((px, py)) else -dist
    return BoundaryInfo(signed, (nx, ny), (ny, -nx), (qx, qy))


# ---------------------------------------------------------------------------
# 对手感知：新鲜度、预测、接近速度
# ---------------------------------------------------------------------------


def fresh_opponent(obs: Observation, max_age: float = 0.65) -> OpponentObservation | None:
    """返回"足够新鲜"的对手观测；过期或丢失返回 None。

    ``visible=False`` 只表示这一帧没有更新，测量仍可能可用（感知延迟
    80 ms + 20 Hz 更新），所以判断依据是 ``age`` 而不是 ``visible``。
    """
    opp = obs.opponent
    if opp is None:
        return None
    if not math.isfinite(opp.age) or opp.age > max_age:
        return None
    return opp


def opponent_distance(obs: Observation, opp: OpponentObservation | None = None) -> float | None:
    opp = obs.opponent if opp is None else opp
    if opp is None:
        return None
    return math.hypot(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])


def opponent_clearance(obs: Observation, opp: OpponentObservation | None = None) -> float | None:
    """对手（认知位置）的边界净空；用于"是否已把对手逼到边上"的判断。"""
    opp = obs.opponent if opp is None else opp
    if opp is None:
        return None
    return obs.arena.signed_clearance(opp.pos)


def opponent_heading_est(
    obs: Observation, *, fallback_facing_self: bool = True
) -> float | None:
    """估计对手朝向：有测量用测量，否则用速度方向，最后可假定其面向我。"""
    opp = obs.opponent
    if opp is None:
        return None
    if opp.heading is not None and math.isfinite(float(opp.heading)):
        return float(opp.heading)
    vx, vy = float(opp.vel[0]), float(opp.vel[1])
    if math.hypot(vx, vy) > 0.30:
        return math.atan2(vy, vx)
    if fallback_facing_self:
        return math.atan2(obs.pos[1] - opp.pos[1], obs.pos[0] - opp.pos[0])
    return None


def opponent_predict(obs: Observation, lead_s: float = 0.25) -> tuple[float, float] | None:
    """按对手速度做一步线性预测（补偿感知延迟），用于追踪类策略。"""
    opp = obs.opponent
    if opp is None:
        return None
    return (opp.pos[0] + opp.vel[0] * lead_s, opp.pos[1] + opp.vel[1] * lead_s)


def closing_speed(obs: Observation) -> float:
    """接近速度 m/s：>0 表示两狗距离在缩小（双方认知速度计算）。"""
    opp = obs.opponent
    if opp is None:
        return 0.0
    ux, uy = unit(opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1])
    own = world_velocity(obs)
    return ux * (own[0] - opp.vel[0]) + uy * (own[1] - opp.vel[1])


def predicted_min_distance(
    obs: Observation, horizon: float = 0.30
) -> tuple[float, float] | None:
    """按双方当前速度线性外推：未来 ``horizon`` 秒内的最小中心距与到达时刻。

    这是"提前刹车"的关键：只看当前距离会等到贴脸才反应，
    而 1 m/s 对冲时 0.1 s 就是 0.2 m。返回 ``(min_distance, time)``。
    """
    opp = obs.opponent
    if opp is None:
        return None
    rx = opp.pos[0] - obs.pos[0]
    ry = opp.pos[1] - obs.pos[1]
    own = world_velocity(obs)
    rvx = opp.vel[0] - own[0]
    rvy = opp.vel[1] - own[1]
    vv = rvx * rvx + rvy * rvy
    if vv < 1e-8:
        return (math.hypot(rx, ry), 0.0)
    t = -(rx * rvx + ry * rvy) / vv
    t = 0.0 if t < 0.0 else (horizon if t > horizon else t)
    return (math.hypot(rx + rvx * t, ry + rvy * t), t)


def boundary_pull(
    obs: Observation, *, comfortable: float = 1.00, gain: float = 0.90
) -> tuple[float, float]:
    """离边界太近时的"回中"世界速度分量（0 向量表示不需要修正）。"""
    info = boundary_info(obs.pos, obs.arena)
    if info.signed >= comfortable:
        return (0.0, 0.0)
    strength = clamp((comfortable - info.signed) / max(comfortable, 1e-6), 0.0, 1.0)
    cx, cy = arena_center(obs.arena)
    ux, uy = unit(cx - obs.pos[0], cy - obs.pos[1])
    return (ux * strength * gain, uy * strength * gain)


# ---------------------------------------------------------------------------
# 动作生成：世界系速度 → 机体指令
# ---------------------------------------------------------------------------


def action_from_world(
    obs: Observation,
    velocity_world: tuple[float, float],
    limits: Limits = DEFAULT_LIMITS,
    *,
    face_dir: tuple[float, float] | None = None,
    face_point: tuple[float, float] | None = None,
    advance_face: bool = False,
    kp_yaw: float = 2.2,
    debug: dict[str, float] | None = None,
) -> Action:
    """世界系期望速度 → 机体速度指令（含朝向控制与限幅）。

    - ``face_dir`` / ``face_point``：期望机头朝向（点到即算方向），优先于运动方向；
    - ``advance_face``：没有给朝向目标时，机头转向运动方向（前进效率最高）；
    - 限幅保证 ``vx∈[vx_min, vx_max]``、``|vy|≤vy_max``、``|wz|≤wz_max``；
      引擎仍会按 RobotProfile 再裁剪一次（双重保险）。
    """
    heading = float(obs.heading)
    c, s = math.cos(heading), math.sin(heading)
    wx, wy = float(velocity_world[0]), float(velocity_world[1])
    vx = wx * c + wy * s
    vy = -wx * s + wy * c
    vx = clamp(vx, limits.vx_min, limits.vx_max)
    vy = clamp(vy, -limits.vy_max, limits.vy_max)

    if face_dir is None and face_point is not None:
        face_dir = unit(face_point[0] - obs.pos[0], face_point[1] - obs.pos[1])

    desired_heading: float | None = None
    if face_dir is not None:
        fx, fy = float(face_dir[0]), float(face_dir[1])
        if math.hypot(fx, fy) > 1e-6:
            desired_heading = math.atan2(fy, fx)
    elif advance_face and math.hypot(wx, wy) > 0.05:
        desired_heading = math.atan2(wy, wx)

    wz = 0.0
    if desired_heading is not None:
        wz = clamp(kp_yaw * wrap_angle(desired_heading - heading), -limits.wz_max, limits.wz_max)
    return Action(vx=vx, vy=vy, wz=wz, debug=dict(debug or {}))


def drive_to_point(
    obs: Observation,
    target: tuple[float, float],
    limits: Limits = DEFAULT_LIMITS,
    speed: float = 0.6,
    *,
    arrive_radius: float = 0.20,
    face_dir: tuple[float, float] | None = None,
    face_point: tuple[float, float] | None = None,
    kp_yaw: float = 2.2,
) -> Action:
    """朝世界系目标点开（末段减速），默认机头指向目标点。"""
    dx = float(target[0]) - obs.pos[0]
    dy = float(target[1]) - obs.pos[1]
    dist = math.hypot(dx, dy)
    if face_dir is None and face_point is None:
        face_point = target
    if dist < 1e-6:
        return action_from_world(obs, (0.0, 0.0), limits,
                                 face_dir=face_dir, face_point=face_point, kp_yaw=kp_yaw)
    ux, uy = unit(dx, dy)
    scale = 1.0 if dist >= arrive_radius else max(0.15, dist / max(arrive_radius, 1e-6))
    spd = float(speed) * scale
    return action_from_world(obs, (ux * spd, uy * spd), limits,
                             face_dir=face_dir, face_point=face_point, kp_yaw=kp_yaw)


# ---------------------------------------------------------------------------
# 安全兜底：边界 / 接触 / 搜索
# ---------------------------------------------------------------------------


def boundary_guard(
    obs: Observation,
    limits: Limits = DEFAULT_LIMITS,
    margin: float = 0.5,
    *,
    face_point: tuple[float, float] | None = None,
    tangent_bias: float = 0.0,
    max_speed: float = 1.10,
    horizon: float = 0.30,
) -> Action | None:
    """边界危险兜底：净空 < margin 时返回"回内圈"动作，否则返回 None。

    同时检查"按当前速度再走 ``horizon`` 秒后的预测净空"——高速冲向边界时
    提前刹车，避免惯性/执行延迟导致的自己出界。
    ``tangent_bias`` 不为 0 时在径向回中里叠加切向分量，沿边滑出而不是
    正面顶墙；``face_point`` 让狗在撤退时保持面向对手。
    """
    info = boundary_info(obs.pos, obs.arena)
    own = world_velocity(obs)
    predicted = (obs.pos[0] + own[0] * horizon, obs.pos[1] + own[1] * horizon)
    predicted_signed = obs.arena.signed_clearance(predicted)
    effective = min(info.signed, predicted_signed)
    if effective >= margin:
        return None
    urgency = clamp((margin - effective) / max(margin, 1e-6), 0.0, 1.0)
    nx, ny = info.inward
    if info.signed < 0.0:  # 已经在场外：直接朝安全中心修正
        cx, cy = arena_center(obs.arena)
        tx, ty = unit(cx - obs.pos[0], cy - obs.pos[1])
        nx, ny = unit(0.35 * nx + 0.65 * tx, 0.35 * ny + 0.65 * ty)
    if abs(tangent_bias) > 1e-6:
        tx, ty = info.tangent
        nx, ny = unit(nx + tangent_bias * tx, ny + tangent_bias * ty)
    speed = min(max_speed, 0.45 + 0.75 * urgency)
    return action_from_world(obs, (nx * speed, ny * speed), limits, face_point=face_point)


def contact_guard(
    obs: Observation,
    limits: Limits = DEFAULT_LIMITS,
    *,
    gap: float = 0.74,
    horizon: float = 0.30,
    face_point: tuple[float, float] | None = None,
    retreat: float = 0.30,
    strafe: float = 0.48,
    max_speed: float = 0.95,
) -> Action | None:
    """防碰撞兜底（fault 模式接触即双方 0 分，必须提前躲）。

    判定用"当前距离"与"按相对速度外推的未来最近距离"两者取小：
    高速对冲时即使现在还有 1 m，也会提前侧闪/后撤。
    侧闪方向垂直于相对速度，并选让未来边界净空更大的一侧。
    只使用认知数据，不读真实状态。
    """
    opp = obs.opponent
    if opp is None:
        return None
    rx = obs.pos[0] - opp.pos[0]
    ry = obs.pos[1] - opp.pos[1]
    dist = math.hypot(rx, ry)
    # 接近越快，越早触发：对冲时额外预留反应/刹车距离；慢速接近不额外触发，
    # 否则会把"正常贴近"误判成危险（感知本身有 0.05~0.3 m 误差，靠间距而非抖动兜底）。
    closing = max(0.0, closing_speed(obs))
    effective_gap = gap + 0.12 * max(0.0, closing - 0.60)
    predicted = predicted_min_distance(obs, horizon)
    predicted_min = predicted[0] if predicted is not None else dist
    danger = min(dist, predicted_min)
    if danger >= effective_gap or dist < 1e-6:
        return None
    away = unit(rx, ry)
    own = world_velocity(obs)
    rvx = opp.vel[0] - own[0]
    rvy = opp.vel[1] - own[1]
    if math.hypot(rvx, rvy) > 0.25:
        px, py = unit(-rvy, rvx)      # 垂直于相对运动方向
    else:
        px, py = unit(-away[1], away[0])
    # 选让 0.5 s 后边界净空更大的一侧；两侧接近时用方位角做稳定选择。
    cand_a = (obs.pos[0] + px * 0.50, obs.pos[1] + py * 0.50)
    cand_b = (obs.pos[0] - px * 0.50, obs.pos[1] - py * 0.50)
    clear_a = obs.arena.signed_clearance(cand_a)
    clear_b = obs.arena.signed_clearance(cand_b)
    if clear_b > clear_a + 0.05:
        px, py = -px, -py
    elif abs(clear_a - clear_b) <= 0.05:
        bearing = obs.bearing_to_opponent() or 0.0
        side = 1.0 if bearing >= 0.0 else -1.0
        px, py = unit(-away[1] * side, away[0] * side)
    urgency = clamp((effective_gap - danger) / max(effective_gap, 1e-6), 0.0, 1.0)
    scale = 0.55 + 1.05 * urgency
    vx = (px * strafe + away[0] * retreat) * scale
    vy = (py * strafe + away[1] * retreat) * scale
    speed_norm = math.hypot(vx, vy)
    if speed_norm > max_speed:  # 稳住，别为了躲闪把自己甩出界
        vx *= max_speed / speed_norm
        vy *= max_speed / speed_norm
    return action_from_world(obs, (vx, vy), limits,
                             face_point=opp.pos if face_point is None else face_point)


def hold_action(
    obs: Observation,
    limits: Limits = DEFAULT_LIMITS,
    *,
    face_point: tuple[float, float] | None = None,
) -> Action:
    """原地保持（零线速度，可保留朝向控制）——引擎会把零指令当刹车。"""
    return action_from_world(obs, (0.0, 0.0), limits, face_point=face_point)


def search_action(
    obs: Observation,
    limits: Limits = DEFAULT_LIMITS,
    *,
    speed: float = 0.55,
    spin: float = 1.45,
    max_search_radius: float = 0.8,
) -> Action:
    """对手丢失时的统一搜索动作：先回安全中心，再原地旋转扫描 FOV。

    纯粹基于 ``obs.t`` 的确定性扫描，不依赖策略内部计时器。
    """
    center = arena_center(obs.arena)
    dist = math.hypot(center[0] - obs.pos[0], center[1] - obs.pos[1])
    if dist > max_search_radius:
        act = drive_to_point(obs, center, limits, speed, arrive_radius=0.5)
        # 边跑边扫视，扩大前向 FOV 的覆盖范围。
        scan = math.sin(obs.t * 1.7)
        act.wz = clamp(act.wz + 0.9 * scan, -limits.wz_max, limits.wz_max)
        return act
    direction = 1.0 if int(obs.t * 0.5) % 2 == 0 else -1.0
    return Action(vx=0.0, vy=0.0, wz=clamp(spin * direction, -limits.wz_max, limits.wz_max))


# ---------------------------------------------------------------------------
# 时间/节奏
# ---------------------------------------------------------------------------


def time_pressure(obs: Observation, endgame_s: float = 10.0) -> float:
    """回合末段时间压力：0（早期）→ 1（剩余 <=0）。"""
    if endgame_s <= 1e-6:
        return 0.0
    return clamp(1.0 - float(obs.round_time_left) / float(endgame_s), 0.0, 1.0)


def endgame_intent(obs: Observation, endgame_s: float = 10.0) -> float:
    """末段意图：落后 → 正（更激进），领先 → 负（更保守），平分/早期 → 0。"""
    pressure = time_pressure(obs, endgame_s)
    if pressure <= 0.0:
        return 0.0
    lead = float(obs.own_score) - float(obs.opp_score)
    if lead > 0.0:
        return -pressure
    if lead < 0.0:
        return pressure
    return 0.0


def pulse_active(t: float, burst_s: float, rest_s: float, offset: float = 0.0) -> bool:
    """周期脉冲：前 ``burst_s`` 秒为 True（冲锋），随后 ``rest_s`` 秒 False。"""
    period = float(burst_s) + float(rest_s)
    if period <= 1e-6:
        return True
    return ((float(t) + float(offset)) % period) < float(burst_s)


# ---------------------------------------------------------------------------
# 内置策略公共基类
# ---------------------------------------------------------------------------


class BuiltinStrategy(Strategy):
    """内置策略公共基类：机器人限幅、确定性随机流、时间缓存。

    子类只需要实现 ``act``，并可选择实现 ``_reset_state(ctx)`` 清理内部状态。
    ``_SALT`` 用于给每个策略派生独立的随机流（同 seed 下不同策略互不干扰）。
    """

    #: 本策略的随机流盐值（子类可覆盖，保证各策略随机序列不同）
    _SALT: int = 0x5EED

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.limits: Limits = DEFAULT_LIMITS
        self._rng = make_rng(0, type(self)._SALT)
        self._arena: ArenaSpec | None = None
        self._t: float = 0.0
        self._dt: float = 0.02
        # 契约要求 act() 在 reset() 之前调用也必须安全：先用默认上下文初始化一次
        # 内部状态。子类的 _reset_state 通常只清空计数器；若它依赖 ctx，则留给
        # reset(ctx) 时再初始化。
        try:
            self._reset_state(None)  # type: ignore[arg-type]
        except (AttributeError, TypeError):
            pass

    # ---- 生命周期 ----
    def reset(self, ctx: MatchContext) -> None:
        """每个回合开始：同步机器人限幅、场地与确定性随机流。"""
        self.limits = limits_from_robot(getattr(ctx, "robot", None))
        self._arena = getattr(ctx, "arena", None)
        self._t = 0.0
        try:
            control_hz = float(getattr(ctx, "control_hz", 50.0))
        except (TypeError, ValueError):
            control_hz = 50.0
        self._dt = 1.0 / max(control_hz, 1e-3)
        # 两只狗、每个回合都用不同的随机流：同 seed 可复现且对象间不共享。
        seed = int(getattr(ctx, "seed", 0)) & 0x7FFFFFFF
        salt = (
            (type(self)._SALT & 0x7FFFFFFF)
            ^ (((int(getattr(ctx, "self_id", 0)) + 1) * 1000003) & 0x7FFFFFFF)
            ^ (((int(getattr(ctx, "round_index", 0)) + 1) * 7919) & 0x7FFFFFFF)
        )
        self._rng = make_rng(seed, salt)
        self._reset_state(ctx)

    def _reset_state(self, ctx: MatchContext) -> None:
        """子类在此清空内部状态（基类无状态）。"""

    # ---- act 辅助 ----
    def _begin(self, obs: Observation) -> None:
        """每次 act 开头同步时间/场地；未调用 reset 时也能安全工作。"""
        self._arena = obs.arena
        self._t = float(obs.t)
        dt = float(obs.dt)
        if math.isfinite(dt) and dt > 0.0:
            self._dt = dt

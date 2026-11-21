"""核心数据契约（冻结）。

本模块只放"纯数据 + 纯函数"，不依赖 numpy / mujoco / 任何引擎实现，
保证策略作者与 Web 层可以安全导入。

单位约定
--------
- 长度 m，角度 rad（逆时针为正），时间 s；世界系 +x 右、+y 上（俯视图）。
- 狗体为胶囊体：中心 ``pos``，朝向 ``heading``，半长 ``capsule_half_length``，半径 ``capsule_radius``。
- 机体速度：``vx`` 沿机头方向（正=前进），``vy`` 沿机体左侧（正=左移），``wz`` 逆时针（正=左转）。

序列化
------
所有配置/结果 dataclass 提供通用的 :func:`to_dict` / :func:`from_dict`：

    d = to_dict(config)          # 可 json.dumps
    c = from_dict(MatchConfig, d)  # 严格类型还原，含嵌套 dataclass / tuple

配置字典允许省略字段（使用默认值），也允许使用 JSON 的 list 代替 tuple。
"""
from __future__ import annotations

import math
import types as _pytypes
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

__all__ = [
    # 常量
    "SCHEMA_MATCH",
    "SCHEMA_REPLAY",
    "SCHEMA_TOURNAMENT",
    "BACKENDS",
    "CONTACT_MODES",
    "BOUNDARY_MODES",
    "TIMEOUT_OUTCOMES",
    "SPAWN_MODES",
    # 通用序列化
    "to_dict",
    "from_dict",
    # 数据
    "ParamSpec",
    "ArenaSpec",
    "RobotProfile",
    "SensorProfile",
    "SpawnConfig",
    "RulesConfig",
    "StrategySpec",
    "AgentConfig",
    "MatchConfig",
    "MatchContext",
    "Action",
    "OpponentObservation",
    "Observation",
    "DogState",
    "RoundResult",
    "MatchResult",
    "FrameRecord",
    "Replay",
    "Snapshot",
    # 工具
    "wrap_angle",
    "make_event",
]

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------
SCHEMA_MATCH = "lite3arena.match.v1"
SCHEMA_REPLAY = "lite3arena.replay.v1"
SCHEMA_TOURNAMENT = "lite3arena.tournament.v1"

BACKENDS = ("planar", "mujoco")
CONTACT_MODES = ("fault", "push")
BOUNDARY_MODES = ("center", "body", "margin")
TIMEOUT_OUTCOMES = ("draw", "judge_center")
SPAWN_MODES = ("symmetric", "random", "fixed", "near_edge")

#: 动作限幅由引擎按 RobotProfile 裁剪，策略可以给超限值。
MAX_ACTION_NORM = 10.0

# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def wrap_angle(a: float) -> float:
    """把角度归一化到 (-pi, pi]。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _vec2(value: Any) -> tuple[float, float]:
    x, y = value
    return (float(x), float(y))


def _signed_polygon_area(poly: tuple[tuple[float, float], ...]) -> float:
    s = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def _point_in_polygon(p: tuple[float, float], poly: tuple[tuple[float, float], ...]) -> bool:
    """射线法；poly 为简单多边形，首尾不重复。"""
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xin = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xin > x:
                inside = not inside
    return inside


def _distance_point_segment(px: float, py: float, ax: float, ay: float,
                            bx: float, by: float) -> float:
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return math.hypot(px - (ax + t * abx), py - (ay + t * aby))


def _signed_distance_point_polygon(
    p: tuple[float, float], poly: tuple[tuple[float, float], ...]
) -> float:
    """点到简单多边形边界的带符号距离：内部为正。"""
    d = min(
        _distance_point_segment(p[0], p[1], poly[i][0], poly[i][1],
                                poly[(i + 1) % len(poly)][0], poly[(i + 1) % len(poly)][1])
        for i in range(len(poly))
    )
    return d if _point_in_polygon(p, poly) else -d


# ---------------------------------------------------------------------------
# 事件字典约定
# ---------------------------------------------------------------------------
#: 事件 dict 约定：{"t": float, "type": str, "dogs": list[int], "text": str, "data": dict}
EVENT_TYPES = (
    "round_start", "round_end", "match_start", "match_end",
    "contact", "out", "both_out", "mobility_failure", "near_edge", "timeout",
)


def make_event(t: float, type_: str, dogs: tuple[int, ...] | list[int], text: str,
               **data: Any) -> dict[str, Any]:
    """构造一个前端/回放通用的事件字典。"""
    return {"t": float(t), "type": str(type_), "dogs": [int(d) for d in dogs],
            "text": str(text), "data": dict(data)}


# ---------------------------------------------------------------------------
# 通用序列化：dataclass <-> 纯 JSON 结构
# ---------------------------------------------------------------------------


def to_dict(obj: Any) -> Any:
    """递归转成 JSON 可序列化结构（tuple→list，ndarray→list）。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return list(obj)
    # numpy / 其它有 tolist 的对象
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:  # pragma: no cover - 防御
            pass
    return obj


def _unwrap_optional(tp: Any) -> Any:
    origin = get_origin(tp)
    if origin in (Union, _pytypes.UnionType):
        args = [a for a in get_args(tp) if a is not type(None)]  # noqa: E721
        if len(args) == 1:
            return args[0]
        # 多分支 Union：返回第一个非 None 类型（本工程未使用多分支）
        return args[0] if args else Any
    return tp


def _coerce(value: Any, tp: Any) -> Any:
    if value is None:
        return None
    tp = _unwrap_optional(tp)
    origin = get_origin(tp)
    args = get_args(tp)

    if origin is Literal:
        if value not in args:
            raise ValueError(f"取值 {value!r} 不在允许集合 {args!r} 内")
        return value

    if origin in (tuple,):
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"期望 tuple/list，得到 {type(value).__name__}")
        if not args:
            return tuple(value)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0]) for v in value)
        if len(args) == len(value):
            return tuple(_coerce(v, a) for v, a in zip(value, args))
        # 长度不一致时按第一个类型尽力转换（容错）
        return tuple(_coerce(v, args[0]) for v in value)

    if origin in (list, set):
        return [_coerce(v, args[0]) for v in value] if args else list(value)

    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"期望 dict，得到 {type(value).__name__}")
        val_tp = args[1] if len(args) >= 2 else Any
        return {k: _coerce(v, val_tp) for k, v in value.items()}

    if is_dataclass(tp):
        return from_dict(tp, value)

    if tp is bool:
        return bool(value)
    if tp is int:
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return str(value)
    return value


def from_dict(cls: Any, data: Any) -> Any:
    """把 JSON 结构还原成 ``cls`` dataclass 实例（缺失字段用默认值）。"""
    if data is None:
        return None
    if is_dataclass(data) and isinstance(data, cls):
        return data
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} 需要 dict，得到 {type(data).__name__}")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce(data[f.name], hints.get(f.name, Any))
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# 策略参数 schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParamSpec:
    """策略参数描述，Web UI 据此自动生成控件。"""

    key: str
    label: str
    type: Literal["float", "int", "bool", "choice"] = "float"
    default: Any = 0.0
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("ParamSpec.key 不能为空")
        if self.type not in ("float", "int", "bool", "choice"):
            raise ValueError(f"ParamSpec.type 非法: {self.type!r}")
        if self.type == "choice" and not self.choices:
            raise ValueError(f"choice 参数 {self.key} 必须给出 choices")


# ---------------------------------------------------------------------------
# 场地与机器人档案
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArenaSpec:
    """不规则比赛场地（简单多边形，CCW，内部在左）。"""

    id: str
    name: str
    polygon: tuple[tuple[float, float], ...]
    description: str = ""
    tags: tuple[str, ...] = ()
    spawns: tuple[tuple[float, float], ...] | None = None  # 可选固定出生点（2 个）

    def __post_init__(self) -> None:
        poly = tuple(_vec2(p) for p in self.polygon)
        # 去掉首尾重复 + 相邻重复点
        cleaned: list[tuple[float, float]] = []
        for p in poly:
            if not cleaned or (abs(p[0] - cleaned[-1][0]) > 1e-9 or abs(p[1] - cleaned[-1][1]) > 1e-9):
                cleaned.append(p)
        if len(cleaned) > 1 and (abs(cleaned[0][0] - cleaned[-1][0]) <= 1e-9
                                 and abs(cleaned[0][1] - cleaned[-1][1]) <= 1e-9):
            cleaned.pop()
        if len(cleaned) < 3:
            raise ValueError(f"场地 {self.id!r} 至少需要 3 个顶点")
        area = _signed_polygon_area(tuple(cleaned))
        if abs(area) < 1e-9:
            raise ValueError(f"场地 {self.id!r} 面积为 0")
        if area < 0:  # 统一为 CCW
            cleaned.reverse()
        object.__setattr__(self, "polygon", tuple(cleaned))
        if self.spawns is not None:
            sp = tuple(_vec2(p) for p in self.spawns)
            if len(sp) != 2:
                raise ValueError("spawns 必须是 2 个点")
            object.__setattr__(self, "spawns", sp)
        object.__setattr__(self, "tags", tuple(self.tags))

    # ---- 便捷查询 ----
    @property
    def area(self) -> float:
        return abs(_signed_polygon_area(self.polygon))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.polygon]
        ys = [p[1] for p in self.polygon]
        return (min(xs), min(ys), max(xs), max(ys))

    @property
    def centroid(self) -> tuple[float, float]:
        # 多边形质心（面积加权）
        poly = self.polygon
        a = 0.0
        cx = cy = 0.0
        n = len(poly)
        for i in range(n):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % n]
            cross = x0 * y1 - x1 * y0
            a += cross
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        if abs(a) < 1e-12:  # pragma: no cover - 已校验面积
            n = len(poly)
            return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
        a *= 0.5
        return (cx / (6.0 * a), cy / (6.0 * a))

    def contains(self, p: tuple[float, float]) -> bool:
        return _point_in_polygon((float(p[0]), float(p[1])), self.polygon)

    def signed_clearance(self, p: tuple[float, float]) -> float:
        """点到边界的带符号距离（内部为正）。"""
        return _signed_distance_point_polygon((float(p[0]), float(p[1])), self.polygon)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ArenaSpec":
        return from_dict(cls, d)


@dataclass
class RobotProfile:
    """Lite3 级四足机器人的运动学/执行能力档案（平面模型使用）。"""

    id: str = "lite3_pro"
    name: str = "Lite3 Pro"
    mass_kg: float = 12.9
    body_length_m: float = 0.61
    body_width_m: float = 0.37
    # 速度指令上限（真机可执行范围）
    vx_max: float = 1.20
    vx_min: float = -0.60
    vy_max: float = 0.50
    wz_max: float = 2.60
    # 动力学
    a_forward_max: float = 5.0
    a_backward_max: float = 4.0
    a_lateral_max: float = 3.5
    alpha_max: float = 10.0
    vel_tau: float = 0.12
    yaw_tau: float = 0.08
    brake_decel: float = 6.0
    actuation_latency_s: float = 0.03
    command_deadband: float = 0.015
    velocity_noise: float = 0.0  # 机体速度过程噪声 std（m/s）
    description: str = ""

    def __post_init__(self) -> None:
        if self.body_length_m <= 0 or self.body_width_m <= 0:
            raise ValueError("body_length_m / body_width_m 必须为正")
        if self.body_length_m < self.body_width_m:
            raise ValueError("body_length_m 不应小于 body_width_m")
        if self.vx_max <= 0 or self.vy_max <= 0 or self.wz_max <= 0:
            raise ValueError("vx_max / vy_max / wz_max 必须为正")
        if self.vx_min > 0:
            raise ValueError("vx_min 应为负值（后退上限）")
        if self.vel_tau <= 0 or self.yaw_tau <= 0:
            raise ValueError("vel_tau / yaw_tau 必须为正")
        if not (0.0 <= self.actuation_latency_s < 2.0):
            raise ValueError("actuation_latency_s 需在 [0,2) 秒")

    @property
    def capsule_radius(self) -> float:
        return 0.5 * self.body_width_m

    @property
    def capsule_half_length(self) -> float:
        return max(0.0, 0.5 * (self.body_length_m - self.body_width_m))

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RobotProfile":
        return from_dict(cls, d)


@dataclass
class SensorProfile:
    """感知与状态估计的不完美模型（详见 docs/DESIGN.md §5）。"""

    id: str = "realistic"
    name: str = "真实感知"
    # 对方感知（前向相机）
    fov_deg: float = 150.0
    range_m: float = 6.0
    detect_hz: float = 20.0
    detect_latency_s: float = 0.08
    pos_noise_std: float = 0.05
    vel_noise_std: float = 0.10
    heading_noise_std_deg: float = 6.0
    lost_after_s: float = 2.0  # 超过该时长无更新则 opponent=None
    # 自身状态估计
    odom_drift_mps: float = 0.03
    gyro_bias_dps: float = 0.5
    self_pos_noise_std: float = 0.01
    self_vel_noise_std: float = 0.02
    self_heading_noise_std_deg: float = 0.3
    # 场地知识
    exact_arena: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if not (0.0 < self.fov_deg <= 360.0):
            raise ValueError("fov_deg 需在 (0,360]")
        if self.range_m <= 0 or self.detect_hz <= 0:
            raise ValueError("range_m / detect_hz 必须为正")
        for name in ("pos_noise_std", "vel_noise_std", "odom_drift_mps",
                     "self_pos_noise_std", "self_vel_noise_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不能为负")

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SensorProfile":
        return from_dict(cls, d)


@dataclass
class SpawnConfig:
    """初始位置采样配置。"""

    mode: Literal["symmetric", "random", "fixed", "near_edge"] = "symmetric"
    separation_m: float = 1.6
    jitter_pos_m: float = 0.15
    jitter_heading_deg: float = 8.0
    min_boundary_clearance_m: float = 0.45
    fixed: tuple[tuple[float, float, float], ...] | None = None  # (x, y, heading)

    def __post_init__(self) -> None:
        if self.mode not in SPAWN_MODES:
            raise ValueError(f"spawn.mode 非法: {self.mode!r}")
        if self.separation_m <= 0:
            raise ValueError("separation_m 必须为正")
        if self.fixed is not None and len(self.fixed) != 2:
            raise ValueError("spawn.fixed 必须是 2 个 (x,y,heading)")

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SpawnConfig":
        return from_dict(cls, d)


@dataclass
class RulesConfig:
    """规则参数（工程化定义见 docs/DESIGN.md §1）。"""

    contact_mode: Literal["fault", "push"] = "fault"
    boundary_mode: Literal["center", "body", "margin"] = "body"
    boundary_margin_m: float = 0.0
    round_seconds: float = 45.0
    rounds: int = 3
    inter_round_seconds: float = 1.0
    timeout_outcome: Literal["draw", "judge_center"] = "draw"
    sudden_death: bool = False
    max_match_seconds: float = 240.0
    push_collision_speed_mps: float = 0.8   # push 模式下"高速对撞"判罚阈值
    description: str = ""

    def __post_init__(self) -> None:
        if self.contact_mode not in CONTACT_MODES:
            raise ValueError(f"contact_mode 非法: {self.contact_mode!r}")
        if self.boundary_mode not in BOUNDARY_MODES:
            raise ValueError(f"boundary_mode 非法: {self.boundary_mode!r}")
        if self.timeout_outcome not in TIMEOUT_OUTCOMES:
            raise ValueError(f"timeout_outcome 非法: {self.timeout_outcome!r}")
        if self.rounds < 1:
            raise ValueError("rounds 必须 >= 1")
        if self.round_seconds <= 0:
            raise ValueError("round_seconds 必须为正")
        if self.boundary_margin_m < 0:
            raise ValueError("boundary_margin_m 不能为负")

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RulesConfig":
        return from_dict(cls, d)


# ---------------------------------------------------------------------------
# 策略规格 / 对局配置
# ---------------------------------------------------------------------------


@dataclass
class StrategySpec:
    """策略引用：id + 参数字典 + 显示名。"""

    id: str
    params: dict[str, Any] = field(default_factory=dict)
    display_name: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("StrategySpec.id 不能为空")
        if self.display_name:
            return
        # 默认显示名由 loader 在运行期补全；此处给出可读回退
        object.__setattr__(self, "display_name", self.id)

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategySpec":
        return from_dict(cls, d)


@dataclass
class AgentConfig:
    """一只狗的完整配置。"""

    strategy: StrategySpec
    robot: RobotProfile = field(default_factory=RobotProfile)
    sensor: SensorProfile = field(default_factory=SensorProfile)
    display_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgentConfig":
        return from_dict(cls, d)


@dataclass
class MatchConfig:
    """一场 1v1 对局的完整配置（可 JSON 存储）。"""

    arena: ArenaSpec
    agents: tuple[AgentConfig, AgentConfig]
    rules: RulesConfig = field(default_factory=RulesConfig)
    spawn: SpawnConfig = field(default_factory=SpawnConfig)
    seed: int = 0
    dt: float = 0.01
    control_hz: float = 50.0
    viz_hz: float = 30.0
    backend: Literal["planar", "mujoco"] = "planar"
    backend_options: dict[str, Any] = field(default_factory=dict)
    record: bool = True
    max_sim_seconds: float = 300.0
    label: str = ""

    def __post_init__(self) -> None:
        if len(self.agents) != 2:
            raise ValueError("v1 只支持 2 只狗（agents 长度必须为 2）")
        if self.dt <= 0 or self.control_hz <= 0 or self.viz_hz <= 0:
            raise ValueError("dt / control_hz / viz_hz 必须为正")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend 非法: {self.backend!r}")
        if self.max_sim_seconds <= 0:
            raise ValueError("max_sim_seconds 必须为正")
        period = 1.0 / self.control_hz
        if period + 1e-9 < self.dt:
            raise ValueError("control_hz 不能高于物理步频 1/dt")

    @property
    def agents_tuple(self) -> tuple[AgentConfig, AgentConfig]:
        return self.agents

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MatchConfig":
        return from_dict(cls, d)


@dataclass
class MatchContext:
    """回合开始时传给策略的上下文（不含对手内部信息）。"""

    self_id: int
    arena: ArenaSpec
    robot: RobotProfile
    seed: int
    round_index: int
    control_hz: float
    opponent_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MatchContext":
        return from_dict(cls, d)


# ---------------------------------------------------------------------------
# 动作与观测
# ---------------------------------------------------------------------------


@dataclass
class Action:
    """策略输出的机体速度指令（engine 会按机器人档案裁剪/限幅）。"""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    debug: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vx = float(self.vx)
        self.vy = float(self.vy)
        self.wz = float(self.wz)

    def to_dict(self) -> dict[str, Any]:
        return {"vx": self.vx, "vy": self.vy, "wz": self.wz}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Action":
        return cls(vx=float(d.get("vx", 0.0)), vy=float(d.get("vy", 0.0)),
                   wz=float(d.get("wz", 0.0)))


@dataclass
class OpponentObservation:
    """对方的一次估计（可能来自旧测量，用 age 表示新鲜度）。"""

    pos: tuple[float, float]
    vel: tuple[float, float]
    heading: float | None = None
    age: float = 0.0
    visible: bool = True
    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class Observation:
    """策略每 1/control_hz 秒收到一次的观测。"""

    t: float
    round_index: int
    round_time_left: float
    self_id: int
    pos: tuple[float, float]
    heading: float
    vel_body: tuple[float, float]
    yaw_rate: float
    opponent: OpponentObservation | None
    arena: ArenaSpec
    own_score: float
    opp_score: float
    dt: float

    # ---- 便捷计算（基于"认知"数据，不泄漏真实状态）----
    def dist_to_opponent(self) -> float | None:
        if self.opponent is None:
            return None
        dx = self.opponent.pos[0] - self.pos[0]
        dy = self.opponent.pos[1] - self.pos[1]
        return math.hypot(dx, dy)

    def bearing_to_opponent(self) -> float | None:
        """对方相对机头的方位角（0=正前，正=偏左，范围 (-pi,pi]）。"""
        if self.opponent is None:
            return None
        dx = self.opponent.pos[0] - self.pos[0]
        dy = self.opponent.pos[1] - self.pos[1]
        return wrap_angle(math.atan2(dy, dx) - self.heading)

    def opponent_rel_body(self) -> tuple[float, float] | None:
        """对方相对位置在机体坐标系的表示（前向, 左向）。"""
        if self.opponent is None:
            return None
        dx = self.opponent.pos[0] - self.pos[0]
        dy = self.opponent.pos[1] - self.pos[1]
        c, s = math.cos(self.heading), math.sin(self.heading)
        return (dx * c + dy * s, -dx * s + dy * c)

    def boundary_clearance(self) -> float:
        """用"认为的"自身位置到场地边界的带符号距离（内部为正）。"""
        return self.arena.signed_clearance(self.pos)

    def dist_to_center(self) -> float:
        cx, cy = self.arena.centroid
        return math.hypot(self.pos[0] - cx, self.pos[1] - cy)

    def opponent_visible(self) -> bool:
        return self.opponent is not None and self.opponent.visible

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


# ---------------------------------------------------------------------------
# 对局结果与回放
# ---------------------------------------------------------------------------


@dataclass
class DogState:
    """一只狗的真实状态（引擎/渲染专用，不提供给策略）。"""

    id: int
    pos: tuple[float, float]
    heading: float
    vel_body: tuple[float, float]
    yaw_rate: float
    mobility_ok: bool = True
    contact: bool = False
    # MuJoCo 后端可选：12 关节角（可视化/回放用）
    joint_pos: tuple[float, ...] | None = None
    # MuJoCo 后端可选：真实基座高度/姿态（Web 3D 显示真实物理姿态；平面后端为 None）
    base_z: float | None = None
    base_quat: tuple[float, float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DogState":
        return from_dict(cls, d)


@dataclass
class RoundResult:
    index: int
    outcome: str
    winner: int | None
    points: tuple[float, float]
    duration: float
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RoundResult":
        return from_dict(cls, d)


@dataclass
class MatchResult:
    """一场比赛的完整结果。``stats`` 结构见 docs/DESIGN.md §7。"""

    config: MatchConfig
    rounds: tuple[RoundResult, ...]
    score: tuple[float, float]
    winner: int | None
    stats: dict[str, Any] = field(default_factory=dict)
    replay_id: str | None = None
    elapsed_sim_s: float = 0.0
    schema_version: str = SCHEMA_MATCH

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MatchResult":
        return from_dict(cls, d)


@dataclass
class FrameRecord:
    """一帧可视化数据（viz_hz）。dogs 元素字段见 DESIGN §8。"""

    t: float
    dogs: tuple[dict[str, Any], ...]
    believed: tuple[tuple[float, float, float], ...] | None = None
    events: tuple[dict[str, Any], ...] = ()
    round_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FrameRecord":
        return from_dict(cls, d)


@dataclass
class Replay:
    schema_version: str
    config: MatchConfig
    result: dict[str, Any]
    frames: tuple[FrameRecord, ...]
    fps: float
    created_at: str = ""
    replay_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Replay":
        return from_dict(cls, d)


@dataclass
class Snapshot:
    """实时对局快照（Web SSE / CLI --view 使用）。"""

    t: float
    status: Literal["ready", "running", "paused", "round_end", "match_end"]
    round_index: int
    round_time_left: float
    scores: tuple[float, float]
    dogs: tuple[DogState, ...]
    believed: tuple[tuple[float, float, float], ...]
    events: tuple[dict[str, Any], ...] = ()
    result: MatchResult | None = None
    frame: FrameRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

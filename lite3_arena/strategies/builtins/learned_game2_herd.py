"""学习到的「卡位驱赶」策略（12 参数几何控制器，ES 调参）。

自动生成，不要手改；重新训练后由 ``training/export_ctl.py`` 覆盖。

策略思路：站到「场心→对手」连线的内侧一段距离处（站位环），把对手夹在我和
边界之间；对手贴边时缓压、并沿切线封住它沿边逃跑的方向；预测会撞上时侧闪后撤。
规则是「接触即 0 分」，所以有一层软缓冲：越接近对手，允许的前压速度越小。

可调参数（面板里也能改）：
* ``standoff`` 站位距离（默认即训练值）
* ``push_speed`` 压迫速度
* ``gap`` 防碰撞中心距
* ``attack`` 总开关（关掉就只走位不压迫）
"""

from __future__ import annotations

import math

from lite3_arena.core.types import Action
from lite3_arena.strategies.base import ParamSpec, Strategy, register_strategy

"""参数化“卡位驱赶”控制器（12 个参数，用 ES/CMA-ES 调参而不是写死）。

为什么单独做这一条线
--------------------
对这个游戏（把对手逼出界、自己不出界、不接触）来说，最强的平台内置策略
（``herd_edge`` 16.4%、``qoder_patient`` 13.9%）都不是黑盒神经网络，而是
**几何控制器**：站到"场心→对手"连线的内侧，保持一段站位距离，然后往前压。
我们的 29/49 维 MLP 在 10.8%~14.2% 之间卡了三轮，说明瓶颈不在函数逼近能力，
而在"这种几何关系单帧看不出来、ES 又很难在 1275 维里学到"。

所以这条线：把"卡位驱赶"写成 12 个参数的可解释控制器，让 ES 只调这 12 个
参数（低维、每一维都有物理含义、样本效率高一个数量级），再与 MLP 策略对比。

控制器逻辑（优先级从上到下）
--------------------------
1. **边界自保**：自己的（认知）净空 < ``edge_margin`` → 回场心，不做别的；
2. **丢失目标**：对手过期 → 原地旋转扫 FOV（``scan_wz``）；
3. **卡位**：目标点 ``T = opp_pos − unit(opp−center)·standoff``（内侧站位点），
   再按对手速度做前瞻 ``+ opp_vel·lead_time``，贴近边界时沿切线偏一点
   （``tangential_bias``）堵它沿边逃跑；
4. **压迫**：离 T 足够近且对手在边界附近 → 沿 ``unit(opp−center)`` 前压
   （``push_speed × near_edge_press``），但预测最近距离 < ``gap`` 时立刻
   停前压 + 侧闪 + 后撤（禁碰规则：贴着等于 0 分）。

所有量都只从 ``Observation`` 算，不读引擎真实状态；纯 math，无 numpy 依赖，
可整体内联进插件。
"""


import math

# --------------------------------------------------------------------- 参数
PARAM_NAMES = (
    "standoff",       # 站位距离：站在对手内侧多远
    "push_speed",     # 压迫前进速度 m/s
    "travel_speed",   # 走位速度 m/s
    "gap",            # 防碰撞预留中心距（两机胶囊正面接触约 0.61 m）
    "lead_time",      # 按对手速度前瞻 s（堵逃跑路线）
    "cut_gain",       # 切内圈增益（超过站位点多少）
    "edge_margin",    # 自保净空阈值 m
    "scan_wz",        # 丢失目标时的扫描角速度
    "near_edge_press",  # 对手贴边时的加压倍数
    "tangential_bias",  # 沿边切向偏移（堵侧向逃跑）
    "yaw_gain",       # 朝向对手的角速度增益
    "retreat",        # 危险时后撤速度
    "press_gap",      # 前压允许贴到的中心距（比 gap 更近：真的能把对手顶出去）
)

N_CTL = len(PARAM_NAMES)

# 默认值（人工先验：模仿 herd_edge 的站位压迫，但不是它的代码）
DEFAULT = {
    "standoff": 0.95,
    "push_speed": 0.70,
    "travel_speed": 0.85,
    "gap": 0.95,
    "lead_time": 0.30,
    "cut_gain": 0.45,
    "edge_margin": 0.70,
    "scan_wz": 1.20,
    "near_edge_press": 1.35,
    "tangential_bias": 0.30,
    "yaw_gain": 2.20,
    "retreat": 0.25,
    "press_gap": 0.78,
}

BOUNDS = {
    "standoff": (0.60, 1.60),
    "push_speed": (0.25, 1.00),
    "travel_speed": (0.35, 1.00),
    "gap": (0.58, 1.00),
    "lead_time": (0.00, 0.70),
    "cut_gain": (0.00, 1.00),
    "edge_margin": (0.35, 1.30),
    "scan_wz": (0.50, 1.60),
    "near_edge_press": (1.00, 2.20),
    "tangential_bias": (0.00, 0.70),
    "yaw_gain": (1.00, 3.20),
    "retreat": (0.00, 0.50),
    "press_gap": (0.66, 0.98),
}

VX_MAX, VX_MIN = 1.0, -0.6
VY_MAX = 0.5
WZ_MAX = 1.5


def params_from_vector(vec) -> dict:
    """把 N_CTL 维向量映射成参数字典（先裁剪到边界，保证任何候选都合法）。"""
    out = {}
    for i, name in enumerate(PARAM_NAMES):
        lo, hi = BOUNDS[name]
        v = float(vec[i]) if i < len(vec) else DEFAULT[name]
        out[name] = lo if v < lo else (hi if v > hi else v)
    return out


def vector_from_params(p: dict) -> list:
    return [float(p.get(n, DEFAULT[n])) for n in PARAM_NAMES]


# --------------------------------------------------------------------- 工具
def _unit(dx: float, dy: float) -> tuple[float, float]:
    n = math.hypot(dx, dy)
    return (1.0, 0.0) if n < 1e-9 else (dx / n, dy / n)


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _world_velocity(obs) -> tuple[float, float]:
    c, s = math.cos(obs.heading), math.sin(obs.heading)
    vx, vy = obs.vel_body
    return vx * c - vy * s, vx * s + vy * c


def _safe_center(obs, ring: int = 8) -> tuple[float, float]:
    """场地安全中心：凹多边形的 centroid 可能在场外，退化时取净空最大的候选点。"""
    cx, cy = obs.arena.centroid
    if obs.arena.signed_clearance((cx, cy)) > 0.25:
        return cx, cy
    best = (cx, cy)
    best_clr = obs.arena.signed_clearance((cx, cy))
    poly = obs.arena.polygon
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)
        for t in (0.35, 0.55, 0.75):
            px = cx + (mx - cx) * t
            py = cy + (my - cy) * t
            clr = obs.arena.signed_clearance((px, py))
            if clr > best_clr:
                best_clr = clr
                best = (px, py)
    _ = ring
    return best


def _predicted_min_distance(obs, horizon: float = 0.35):
    opp = obs.opponent
    if opp is None:
        return None
    rx, ry = opp.pos[0] - obs.pos[0], opp.pos[1] - obs.pos[1]
    ox, oy = _world_velocity(obs)
    rvx, rvy = opp.vel[0] - ox, opp.vel[1] - oy
    vv = rvx * rvx + rvy * rvy
    if vv < 1e-8:
        return math.hypot(rx, ry), 0.0
    t = -(rx * rvx + ry * rvy) / vv
    t = 0.0 if t < 0.0 else (horizon if t > horizon else t)
    return math.hypot(rx + rvx * t, ry + rvy * t), t


def _to_action(obs, wx: float, wy: float, face: tuple[float, float] | None, yaw_gain: float):
    """世界系速度 → 机体指令（限幅 + 朝向控制）。"""
    c, s = math.cos(obs.heading), math.sin(obs.heading)
    vx = wx * c + wy * s
    vy = -wx * s + wy * c
    vx = _clip(vx, VX_MIN, VX_MAX)
    vy = _clip(vy, -VY_MAX, VY_MAX)
    if face is None:
        wz = 0.0
    else:
        bearing = math.atan2(face[1], face[0]) - obs.heading
        while bearing > math.pi:
            bearing -= 2 * math.pi
        while bearing <= -math.pi:
            bearing += 2 * math.pi
        wz = _clip(yaw_gain * bearing, -WZ_MAX, WZ_MAX)
    return vx, vy, wz


# --------------------------------------------------------------------- 主体
def act_ctrl(obs, p: dict) -> tuple[float, float, float]:
    """返回 (vx, vy, wz)。``p`` 是 ``params_from_vector`` 产出的参数字典。"""
    standoff = p["standoff"]
    push_speed = p["push_speed"]
    travel = p["travel_speed"]
    gap = p["gap"]
    lead = p["lead_time"]
    cut = p["cut_gain"]
    margin = p["edge_margin"]
    scan_wz = p["scan_wz"]
    press = p["near_edge_press"]
    tang = p["tangential_bias"]
    yaw_gain = p["yaw_gain"]
    retreat = p["retreat"]
    press_gap = p["press_gap"]

    cx, cy = _safe_center(obs)
    px, py = obs.pos
    self_clr = obs.arena.signed_clearance((px, py))

    # ---- 1. 边界自保（最高优先级：自己出界 = 直接丢一分）----
    if self_clr < margin:
        ux, uy = _unit(cx - px, cy - py)
        urgency = _clip((margin - self_clr) / max(margin, 1e-6), 0.0, 1.0)
        spd = 0.45 + 0.55 * urgency
        return _to_action(obs, ux * spd, uy * spd, (ux, uy), yaw_gain)

    opp = obs.opponent
    fresh = opp is not None and float(getattr(opp, "age", 0.0)) < 0.65

    # ---- 2. 丢失目标：回安全中心附近 + 原地旋转扫 FOV ----
    if not fresh:
        d_c = math.hypot(cx - px, cy - py)
        if d_c > 0.45:
            ux, uy = _unit(cx - px, cy - py)
            return _to_action(obs, ux * min(travel, 0.6), uy * min(travel, 0.6), None, yaw_gain)
        # 在中心附近：小半径绕圈 + 扫描
        tx, ty = cx - py, cy + px  # 绕中心的切向
        ux, uy = _unit(tx - px, ty - py)
        vx, vy, _wz = _to_action(obs, ux * 0.25, uy * 0.25, None, yaw_gain)
        return vx, vy, scan_wz

    ox_, oy_ = opp.pos
    oclr = obs.arena.signed_clearance((ox_, oy_))
    # 场心 → 对手 的方向 u（把对手往外推的方向）
    ux, uy = _unit(ox_ - cx, oy_ - cy)
    # 对手切向（沿边界逃逸的方向）
    tx, ty = -uy, ux

    # 前瞻：对手正在移动时，站位点往前挪，堵住逃跑路线
    ovx, ovy = opp.vel
    avx, avy = abs(ovx), abs(ovy)
    move = math.hypot(avx, avy)
    lead_x = ovx * lead if move > 0.15 else 0.0
    lead_y = ovy * lead if move > 0.15 else 0.0
    # 贴边时加切向偏置：选择离对手运动方向更近的一侧，堵沿边逃跑
    if oclr < 0.75:
        sgn = 1.0 if (ovx * tx + ovy * ty) >= 0.0 else -1.0
        lead_x += tx * tang * sgn
        lead_y += ty * tang * sgn

    # 站位点：对手内侧 standoff，再沿 u 方向多压一点（cut_gain）
    sla = standoff + cut * max(0.0, 1.0 - oclr / 1.2)  # 对手越贴边，站得越近
    tgt_x = ox_ - ux * sla + lead_x
    tgt_y = oy_ - uy * sla + lead_y

    # 目标点不能在界外：出界就沿"对手→场心"收回来
    if obs.arena.signed_clearance((tgt_x, tgt_y)) < 0.25:
        bx, by = _unit(cx - ox_, cy - oy_)
        tgt_x = ox_ + bx * sla * 0.8
        tgt_y = oy_ + by * sla * 0.8

    d_tgt = math.hypot(tgt_x - px, tgt_y - py)
    dist = math.hypot(ox_ - px, oy_ - py)
    face = (ox_ - px, oy_ - py)  # 始终面向对手（别把盲区给它）

    # ---- 3. 防碰撞（预测最近距离 < gap：停前压 + 侧闪 + 后撤）----
    pm = _predicted_min_distance(obs, 0.35)
    pred_min = pm[0] if pm is not None else dist
    danger = min(dist, pred_min)
    eff_gap = gap + 0.10 * max(0.0, -(pred_min - dist) / 0.35 if pred_min < dist else 0.0)
    if danger < eff_gap:
        away_x, away_y = _unit(px - ox_, py - oy_)
        sx, sy = -away_y, away_x
        # 选净空更大的一侧侧闪
        ca = obs.arena.signed_clearance((px + sx * 0.5, py + sy * 0.5))
        cb = obs.arena.signed_clearance((px - sx * 0.5, py - sy * 0.5))
        if cb > ca + 0.05:
            sx, sy = -sx, -sy
        urg = _clip((eff_gap - danger) / max(eff_gap, 1e-6), 0.0, 1.0)
        wx = sx * (0.30 + 0.35 * urg) + away_x * retreat * urg
        wy = sy * (0.30 + 0.35 * urg) + away_y * retreat * urg
        return _to_action(obs, wx, wy, face, yaw_gain)

    # ---- 4. 已经站好位：压住"环"，缓压 + 封侧向逃跑 ----
    if d_tgt < 0.30:
        uo_x, uo_y = _unit(ox_ - px, oy_ - py)
        # 越接近对手，允许的前压速度越小（软缓冲，避免贴上去判碰撞）
        vcap = max(0.0, (dist - press_gap) / 0.25)
        spd = min(push_speed * (press if oclr < 0.85 else 1.0), vcap)
        wx, wy = uo_x * spd, uo_y * spd
        # 对手沿边界跑：往同侧加一点切向速度堵住逃跑路线（但别超过横移上限）
        if oclr < 1.0 and move > 0.20:
            sgn = 1.0 if (ovx * tx + ovy * ty) >= 0.0 else -1.0
            blk = 0.55 * tang
            wx += tx * sgn * blk
            wy += ty * sgn * blk
        return _to_action(obs, wx, wy, face, yaw_gain)

    # ---- 5. 走位到站位点 ----
    ux_t = (tgt_x - px) / max(d_tgt, 1e-6)
    uy_t = (tgt_y - py) / max(d_tgt, 1e-6)
    spd = min(travel, 0.35 + 0.55 * min(1.0, d_tgt / 1.5))
    return _to_action(obs, ux_t * spd, uy_t * spd, face, yaw_gain)

LEARNED = {
    "standoff": 0.90172,
    "push_speed": 0.63537,
    "travel_speed": 0.9501,
    "gap": 1.0,
    "lead_time": 0.19054,
    "cut_gain": 0.18942,
    "edge_margin": 0.60948,
    "scan_wz": 1.00102,
    "near_edge_press": 1.39689,
    "tangential_bias": 0.26224,
    "yaw_gain": 2.45618,
    "retreat": 0.28681,
    "press_gap": 0.78
}

FITNESS = 0.5420


@register_strategy
class LearnedGame2Herd(Strategy):
    id = "learned_game2_herd"
    name = "陪练27（策略2.0 · 学习卡位驱赶）"
    description = (
        "站到对手内侧、把它往边界挤；不接触（接触即 0 分）。"
        "12 个参数由 ES 在 28 个陪练 × 10 个场地上调出。"
    )
    tags = ("learned", "herding", "strategy2.0")

    params_schema = (
        ParamSpec("standoff", "站位距离 m", "float", LEARNED["standoff"],
                  0.60, 1.60, 0.05, "站在对手内侧多远"),
        ParamSpec("push_speed", "压迫速度 m/s", "float", LEARNED["push_speed"],
                  0.25, 1.00, 0.05, "贴上去时的前压速度上限"),
        ParamSpec("gap", "防碰撞中心距 m", "float", LEARNED["gap"],
                  0.58, 1.00, 0.02, "预测中心距小于它就开始侧闪/后撤"),
        ParamSpec("attack", "压迫开关", "bool", True, description="关掉只走位不压"),
    )

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self._p = dict(LEARNED)
        for key in PARAM_NAMES:
            if key in self.params:
                try:
                    self._p[key] = float(self.params[key])
                except (TypeError, ValueError):
                    pass
        self._attack = bool(self.params.get("attack", True))
        self._limits = (1.0, -0.6, 0.5, 1.5)

    def reset(self, ctx) -> None:
        # 引擎允许按机器人档案缩放执行能力；策略必须遵守 ctx.robot 的限幅。
        robot = getattr(ctx, "robot", None)
        if robot is not None:
            try:
                self._limits = (float(robot.vx_max), float(robot.vx_min),
                                float(robot.vy_max), float(robot.wz_max))
            except (AttributeError, TypeError, ValueError):
                pass

    def _clip_action(self, vx: float, vy: float, wz: float) -> Action:
        vx_max, vx_min, vy_max, wz_max = self._limits
        return Action(
            vx=min(vx_max, max(vx_min, float(vx))),
            vy=min(vy_max, max(-vy_max, float(vy))),
            wz=min(wz_max, max(-wz_max, float(wz))),
        )

    def act(self, obs) -> Action:
        vx, vy, wz = act_ctrl(obs, self._p)
        if not self._attack:
            # 只走位：把前压分量换成 0（仍保留自保/走位/防碰撞）
            vx, vy, wz = act_ctrl(obs, {**self._p, "push_speed": 0.0})
        return self._clip_action(vx, vy, wz)

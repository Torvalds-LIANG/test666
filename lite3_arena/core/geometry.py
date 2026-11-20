"""2D 几何工具：向量/角度、简单多边形、胶囊体（纯 Python，无第三方依赖）。

坐标与单位约定（见 docs/DESIGN.md 附录 A）
-----------------------------------------
- 世界系：+x 向右、+y 向上；角度从 +x 逆时针为正，单位 rad。
- 场地多边形：**CCW 简单多边形**，首尾不重复，内部位于每条有向边的左侧。
- 狗体胶囊（capsule）：轴线端点
  ``p0 = pos - half_length * dir(heading)``、``p1 = pos + half_length * dir(heading)``，
  半径 ``radius``。``half_length = (body_length - body_width) / 2``。
- 带符号距离：多边形内部为正，外部为负。

实现说明
--------
几何函数处于仿真内循环（100 Hz × 2 狗 × 多边形所有边），因此：
- 全部使用 Python float 与 ``math.hypot``，不引入 numpy 数组开销；
- 输入接受任意 ``(x, y)`` 序列（tuple/list/np.ndarray），内部转 float 元组；
- 函数均为无状态纯函数，可安全复用/缓存入参。

``lite3_arena/core/types.py`` 内已有少量私有几何实现（ArenaSpec 用），
本模块独立实现同一套约定，保证两者数值一致。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

__all__ = [
    "Point",
    "EPS",
    "CapsuleContact",
    "clamp",
    "wrap_angle",
    "angle_diff",
    "sign",
    "vec",
    "add",
    "sub",
    "scale",
    "dot",
    "cross",
    "length",
    "distance",
    "normalize",
    "rotate",
    "rotate_about",
    "heading_dir",
    "dir_heading",
    "body_to_world",
    "world_to_body",
    "polygon_signed_area",
    "polygon_area",
    "ensure_ccw",
    "polygon_edges",
    "polygon_centroid",
    "polygon_perimeter",
    "polygon_bounds",
    "is_convex",
    "is_simple_polygon",
    "point_in_polygon",
    "closest_point_on_segment",
    "distance_point_segment",
    "segment_segment_closest",
    "segment_segment_distance",
    "distance_point_polygon_boundary",
    "signed_distance_to_polygon",
    "capsule_axis",
    "capsule_boundary_points",
    "capsule_capsule_contact",
    "capsule_capsule_gap",
    "capsule_polygon_clearance",
    "capsule_max_extent",
    "polygon_inscribed_radius_estimate",
    "transform_polygon",
]

Point = tuple[float, float]
Sequence2 = Sequence[float]

#: 几何数值容差（长度单位 m）。
EPS: float = 1e-12


# ---------------------------------------------------------------------------
# 标量与向量
# ---------------------------------------------------------------------------


def clamp(x: float, lo: float, hi: float) -> float:
    """把 ``x`` 限制到闭区间 ``[lo, hi]``。"""
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def wrap_angle(a: float) -> float:
    """把角度归一化到 ``(-pi, pi]``（与 types.wrap_angle 一致）。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float) -> float:
    """``a - b`` 的最小等价角，范围 ``(-pi, pi]``。"""
    return wrap_angle(a - b)


def sign(x: float) -> int:
    """符号函数，返回 -1 / 0 / 1。"""
    if x > 0.0:
        return 1
    if x < 0.0:
        return -1
    return 0


def vec(x: float, y: float) -> Point:
    """构造二维点/向量。"""
    return (float(x), float(y))


def add(a: Sequence2, b: Sequence2) -> Point:
    return (float(a[0]) + float(b[0]), float(a[1]) + float(b[1]))


def sub(a: Sequence2, b: Sequence2) -> Point:
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def scale(v: Sequence2, s: float) -> Point:
    return (float(v[0]) * float(s), float(v[1]) * float(s))


def dot(a: Sequence2, b: Sequence2) -> float:
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1])


def cross(a: Sequence2, b: Sequence2) -> float:
    return float(a[0]) * float(b[1]) - float(a[1]) * float(b[0])


def length(v: Sequence2) -> float:
    return math.hypot(float(v[0]), float(v[1]))


def distance(a: Sequence2, b: Sequence2) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def normalize(v: Sequence2) -> Point:
    """单位化；零向量返回 ``(0, 0)``（调用方需自行处理退化）。"""
    n = length(v)
    if n <= EPS:
        return (0.0, 0.0)
    return (float(v[0]) / n, float(v[1]) / n)


def rotate(v: Sequence2, angle: float) -> Point:
    """绕原点逆时针旋转 ``angle`` 弧度。"""
    c, s = math.cos(angle), math.sin(angle)
    x, y = float(v[0]), float(v[1])
    return (x * c - y * s, x * s + y * c)


def rotate_about(p: Sequence2, center: Sequence2, angle: float) -> Point:
    """点 ``p`` 绕过 ``center`` 的逆时针旋转。"""
    return add(rotate(sub(p, center), angle), center)


def heading_dir(heading: float) -> Point:
    """朝向角 → 单位方向向量。"""
    return (math.cos(heading), math.sin(heading))


def dir_heading(direction: Sequence2) -> float:
    """方向向量 → 朝向角（零向量返回 0）。"""
    return math.atan2(float(direction[1]), float(direction[0]))


def body_to_world(heading: float, v_body: Sequence2) -> Point:
    """机体系 (vx 前, vy 左) → 世界系速度。"""
    return rotate(v_body, heading)


def world_to_body(heading: float, v_world: Sequence2) -> Point:
    """世界系速度 → 机体系 (vx 前, vy 左)。"""
    c, s = math.cos(heading), math.sin(heading)
    x, y = float(v_world[0]), float(v_world[1])
    return (x * c + y * s, -x * s + y * c)


# ---------------------------------------------------------------------------
# 多边形基础
# ---------------------------------------------------------------------------


def _to_points(poly: Iterable[Sequence2]) -> list[Point]:
    return [(float(p[0]), float(p[1])) for p in poly]


def _clean_polygon(poly: Iterable[Sequence2], eps: float = 1e-12) -> list[Point]:
    """去掉相邻重复点与首尾重复点。"""
    pts = _to_points(poly)
    cleaned: list[Point] = []
    for p in pts:
        if not cleaned or abs(p[0] - cleaned[-1][0]) > eps or abs(p[1] - cleaned[-1][1]) > eps:
            cleaned.append(p)
    if len(cleaned) > 1 and distance(cleaned[0], cleaned[-1]) <= eps:
        cleaned.pop()
    return cleaned


def polygon_signed_area(poly: Iterable[Sequence2]) -> float:
    """有向面积：CCW 为正，CW 为负。"""
    pts = _clean_polygon(poly)
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def polygon_area(poly: Iterable[Sequence2]) -> float:
    """多边形面积（正值）。"""
    return abs(polygon_signed_area(poly))


def ensure_ccw(poly: Iterable[Sequence2]) -> list[Point]:
    """返回 CCW 顶点列表（若输入为 CW 则反转）。"""
    pts = _clean_polygon(poly)
    if polygon_signed_area(pts) < 0.0:
        pts.reverse()
    return pts


def polygon_edges(poly: Iterable[Sequence2]) -> list[tuple[Point, Point]]:
    """返回多边形所有有向边 ``(pi, p(i+1))``。"""
    pts = _clean_polygon(poly)
    n = len(pts)
    return [(pts[i], pts[(i + 1) % n]) for i in range(n)]


def polygon_centroid(poly: Iterable[Sequence2]) -> Point:
    """多边形面积质心（退化时退回顶点均值）。"""
    pts = _clean_polygon(poly)
    n = len(pts)
    if n == 0:
        return (0.0, 0.0)
    a = 0.0
    cx = cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        a += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    if abs(a) < 1e-12:  # pragma: no cover - ArenaSpec 已保证非零面积
        return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)
    a *= 0.5
    return (cx / (6.0 * a), cy / (6.0 * a))


def polygon_perimeter(poly: Iterable[Sequence2]) -> float:
    """多边形周长。"""
    pts = _clean_polygon(poly)
    n = len(pts)
    if n < 2:
        return 0.0
    return sum(distance(pts[i], pts[(i + 1) % n]) for i in range(n))


def polygon_bounds(poly: Iterable[Sequence2]) -> tuple[float, float, float, float]:
    """包围盒 ``(min_x, min_y, max_x, max_y)``。"""
    pts = _to_points(poly)
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def is_convex(poly: Iterable[Sequence2]) -> bool:
    """是否为严格凸多边形（允许共线点）。"""
    pts = _clean_polygon(poly)
    n = len(pts)
    if n < 3:
        return False
    last = 0
    for i in range(n):
        a, b, c = pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        cr = cross(sub(b, a), sub(c, b))
        s = sign(cr)
        if s != 0:
            if last != 0 and s != last:
                return False
            last = s
    return True


def is_simple_polygon(poly: Iterable[Sequence2], eps: float = 1e-9) -> bool:
    """校验简单多边形：顶点数 ≥ 3、面积非零、非相邻边不相交、无折叠尖刺。"""
    pts = _clean_polygon(poly, eps=eps)
    n = len(pts)
    if n < 3:
        return False
    if abs(polygon_signed_area(pts)) <= eps:
        return False
    # 非相邻边不允许相交/接触
    for i in range(n):
        a0, a1 = pts[i], pts[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue  # 相邻边共享顶点，天然"接触"
            b0, b1 = pts[j], pts[(j + 1) % n]
            if _segments_intersect(a0, a1, b0, b1, eps):
                return False
    # 相邻边不允许反向共线重叠（退化尖刺，如 A-B-A）
    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        c = pts[(i + 2) % n]
        e1 = sub(b, a)
        e2 = sub(c, b)
        if abs(cross(e1, e2)) <= eps and dot(e1, e2) < 0.0:
            return False
    return True


def _segments_intersect(a0: Sequence2, a1: Sequence2, b0: Sequence2, b1: Sequence2,
                        eps: float = 1e-12) -> bool:
    """线段相交或接触判定（含端点接触、共线重叠）。"""
    def orient(p: Sequence2, q: Sequence2, r: Sequence2) -> float:
        return cross(sub(q, p), sub(r, p))

    def on_segment(p: Sequence2, q: Sequence2, r: Sequence2) -> bool:
        return (min(p[0], q[0]) - eps <= r[0] <= max(p[0], q[0]) + eps
                and min(p[1], q[1]) - eps <= r[1] <= max(p[1], q[1]) + eps)

    o1 = orient(a0, a1, b0)
    o2 = orient(a0, a1, b1)
    o3 = orient(b0, b1, a0)
    o4 = orient(b0, b1, a1)
    if sign(round(o1, 15)) * sign(round(o2, 15)) < 0 and sign(round(o3, 15)) * sign(round(o4, 15)) < 0:
        return True
    if abs(o1) <= eps and on_segment(a0, a1, b0):
        return True
    if abs(o2) <= eps and on_segment(a0, a1, b1):
        return True
    if abs(o3) <= eps and on_segment(b0, b1, a0):
        return True
    if abs(o4) <= eps and on_segment(b0, b1, a1):
        return True
    return False


def point_in_polygon(p: Sequence2, poly: Iterable[Sequence2]) -> bool:
    """射线法点在多边形内测试（与 types 的实现一致；边界返回结果不确定但距离为 0）。"""
    pts = _clean_polygon(poly)
    n = len(pts)
    if n < 3:
        return False
    x, y = float(p[0]), float(p[1])
    inside = False
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xin = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xin > x:
                inside = not inside
    return inside


# ---------------------------------------------------------------------------
# 点 / 线段 / 多边形距离
# ---------------------------------------------------------------------------


def closest_point_on_segment(p: Sequence2, a: Sequence2, b: Sequence2) -> Point:
    """点 ``p`` 到线段 ``ab`` 的最近点。"""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    px, py = float(p[0]), float(p[1])
    abx, aby = bx - ax, by - ay
    denom = abx * abx + aby * aby
    if denom <= EPS:
        return (ax, ay)
    t = ((px - ax) * abx + (py - ay) * aby) / denom
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    return (ax + t * abx, ay + t * aby)


def distance_point_segment(p: Sequence2, a: Sequence2, b: Sequence2) -> float:
    """点 ``p`` 到线段 ``ab`` 的距离。"""
    q = closest_point_on_segment(p, a, b)
    return distance(p, q)


def segment_segment_closest(a0: Sequence2, a1: Sequence2, b0: Sequence2, b1: Sequence2
                            ) -> tuple[Point, Point, float]:
    """两线段最近点对与距离（Ericson《Real-Time Collision Detection》5.1.9）。"""
    ax0, ay0 = float(a0[0]), float(a0[1])
    ax1, ay1 = float(a1[0]), float(a1[1])
    bx0, by0 = float(b0[0]), float(b0[1])
    bx1, by1 = float(b1[0]), float(b1[1])
    d1x, d1y = ax1 - ax0, ay1 - ay0
    d2x, d2y = bx1 - bx0, by1 - by0
    rx, ry = ax0 - bx0, ay0 - by0
    a = d1x * d1x + d1y * d1y
    e = d2x * d2x + d2y * d2y
    f = d2x * rx + d2y * ry
    s = 0.0
    t = 0.0
    if a <= EPS and e <= EPS:  # 两个退化点
        s = t = 0.0
    elif a <= EPS:  # a 退化为点
        t = clamp(f / e, 0.0, 1.0)
    else:
        c = d1x * rx + d1y * ry
        if e <= EPS:  # b 退化为点
            t = 0.0
            s = clamp(-c / a, 0.0, 1.0)
        else:
            bb = d1x * d2x + d1y * d2y
            denom = a * e - bb * bb
            if denom > EPS:
                s = clamp((bb * f - c * e) / denom, 0.0, 1.0)
            else:
                s = 0.0
            t = (bb * s + f) / e
            if t < 0.0:
                t = 0.0
                s = clamp(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t = 1.0
                s = clamp((bb - c) / a, 0.0, 1.0)
    pa = (ax0 + d1x * s, ay0 + d1y * s)
    pb = (bx0 + d2x * t, by0 + d2y * t)
    return pa, pb, distance(pa, pb)


def segment_segment_distance(a0: Sequence2, a1: Sequence2, b0: Sequence2, b1: Sequence2) -> float:
    """两线段最短距离。"""
    return segment_segment_closest(a0, a1, b0, b1)[2]


def distance_point_polygon_boundary(p: Sequence2, poly: Iterable[Sequence2]) -> float:
    """点到多边形边界（所有边）的最短距离（正值）。"""
    best = math.inf
    for a, b in polygon_edges(poly):
        d = distance_point_segment(p, a, b)
        if d < best:
            best = d
    return best


def signed_distance_to_polygon(p: Sequence2, poly: Iterable[Sequence2]) -> float:
    """点到简单多边形边界的带符号距离：内部为正、外部为负。"""
    pts = list(poly)
    d = distance_point_polygon_boundary(p, pts)
    return d if point_in_polygon(p, pts) else -d


# ---------------------------------------------------------------------------
# 胶囊体
# ---------------------------------------------------------------------------


def capsule_axis(pos: Sequence2, heading: float, half_length: float) -> tuple[Point, Point]:
    """胶囊轴线两端点 ``(p0, p1)``（p1 指向机头方向）。"""
    hx, hy = math.cos(heading), math.sin(heading)
    x, y = float(pos[0]), float(pos[1])
    hl = float(half_length)
    return ((x - hl * hx, y - hl * hy), (x + hl * hx, y + hl * hy))


def capsule_max_extent(half_length: float, radius: float) -> float:
    """胶囊体上任意点到中心的距离上界（用于快速保守判定）。"""
    return float(half_length) + float(radius)


def capsule_boundary_points(pos: Sequence2, heading: float, half_length: float,
                            radius: float) -> list[Point]:
    """胶囊轮廓采样点（用于中心在多边形外的保守带符号距离估计）。"""
    x, y = float(pos[0]), float(pos[1])
    hx, hy = math.cos(heading), math.sin(heading)
    nx, ny = -hy, hx  # 机体左侧法向
    hl = float(half_length)
    outs: list[Point] = []
    for s in (-hl, -0.5 * hl, 0.0, 0.5 * hl, hl):
        bx, by = x + s * hx, y + s * hy
        outs.append((bx, by))
        outs.append((bx + radius * nx, by + radius * ny))
        outs.append((bx - radius * nx, by - radius * ny))
    # 轴向两端再向外延伸 radius
    for s in (-(hl + radius), hl + radius):
        outs.append((x + s * hx, y + s * hy))
    return outs


@dataclass(frozen=True)
class CapsuleContact:
    """两胶囊体的接触信息。

    属性
    ----
    gap: 表面间隙 = 轴线最近距离 - 两半径之和；``gap < 0`` 表示穿透。
    axis_distance: 两条轴线的最短距离。
    normal: 从 A 指向 B 的单位法线（退化时用中心连线）。
    point_a / point_b: A/B 轴线上最近点。
    """

    gap: float
    axis_distance: float
    normal: Point
    point_a: Point
    point_b: Point

    @property
    def touching(self) -> bool:
        """是否接触（间隙 ≤ 0）。"""
        return self.gap <= 0.0

    @property
    def penetration(self) -> float:
        """穿透深度（未接触为 0）。"""
        return max(0.0, -self.gap)


def capsule_capsule_contact(pos_a: Sequence2, heading_a: float, half_length_a: float, radius_a: float,
                            pos_b: Sequence2, heading_b: float, half_length_b: float, radius_b: float
                            ) -> CapsuleContact:
    """两胶囊体接触检测（DESIGN §4.2）。"""
    a0, a1 = capsule_axis(pos_a, heading_a, half_length_a)
    b0, b1 = capsule_axis(pos_b, heading_b, half_length_b)
    pa, pb, d = segment_segment_closest(a0, a1, b0, b1)
    gap = d - float(radius_a) - float(radius_b)
    if d > 1e-9:
        n = ((pb[0] - pa[0]) / d, (pb[1] - pa[1]) / d)
    else:  # 轴线重合/退化：用中心连线
        cx, cy = float(pos_b[0]) - float(pos_a[0]), float(pos_b[1]) - float(pos_a[1])
        cn = math.hypot(cx, cy)
        if cn > 1e-9:
            n = (cx / cn, cy / cn)
        else:  # 完全重合：任意固定方向
            n = (math.cos(heading_a), math.sin(heading_a))
    return CapsuleContact(gap=gap, axis_distance=d, normal=n, point_a=pa, point_b=pb)


def capsule_capsule_gap(pos_a: Sequence2, heading_a: float, half_length_a: float, radius_a: float,
                        pos_b: Sequence2, heading_b: float, half_length_b: float, radius_b: float
                        ) -> float:
    """两胶囊体表面间隙（<0 穿透），无接触时可直接当"最近接近距离"。"""
    return capsule_capsule_contact(pos_a, heading_a, half_length_a, radius_a,
                                   pos_b, heading_b, half_length_b, radius_b).gap


def capsule_polygon_clearance(pos: Sequence2, heading: float, half_length: float,
                              radius: float, poly: Iterable[Sequence2]) -> float:
    """胶囊体到简单多边形的带符号净空（内部为正，单位 m）。

    中心在多边形内：精确算法——轴线到各边的线段-线段最短距离减半径；
    中心在多边形外：用轮廓采样点的带符号距离取最小（保守估计，DESIGN §4.3 允许）。
    """
    pts = _clean_polygon(poly)
    p0, p1 = capsule_axis(pos, heading, half_length)
    if point_in_polygon(pos, pts):
        best = math.inf
        for a, b in polygon_edges(pts):
            d = segment_segment_distance(p0, p1, a, b)
            if d < best:
                best = d
        return best - float(radius)
    best_sd = signed_distance_to_polygon(pos, pts)
    for q in capsule_boundary_points(pos, heading, half_length, radius):
        sd = signed_distance_to_polygon(q, pts)
        if sd < best_sd:
            best_sd = sd
    return best_sd


def polygon_inscribed_radius_estimate(poly: Iterable[Sequence2], grid: int = 25
                                      ) -> tuple[Point, float]:
    """估计多边形的最大内切圆（网格采样）：返回 ``(中心, 半径)``。

    用于出生点采样的兜底（例如极窄的 hourglass 场地找不到满足净空的位置时）。
    """
    pts = _clean_polygon(poly)
    if len(pts) < 3:
        return (0.0, 0.0), 0.0
    min_x, min_y, max_x, max_y = polygon_bounds(pts)
    best_p: Point = polygon_centroid(pts)
    best_r = signed_distance_to_polygon(best_p, pts)
    if grid <= 0:
        return best_p, max(0.0, best_r)
    for i in range(grid + 1):
        for j in range(grid + 1):
            p = (min_x + (max_x - min_x) * i / grid, min_y + (max_y - min_y) * j / grid)
            if not point_in_polygon(p, pts):
                continue
            d = distance_point_polygon_boundary(p, pts)
            if d > best_r:
                best_r = d
                best_p = p
    return best_p, max(0.0, best_r)


def transform_polygon(poly: Iterable[Sequence2], angle: float = 0.0,
                      offset: Sequence2 = (0.0, 0.0)) -> list[Point]:
    """先绕原点旋转 ``angle`` 再平移 ``offset``（用于感知误差实验的场地扰动）。"""
    ox, oy = float(offset[0]), float(offset[1])
    c, s = math.cos(angle), math.sin(angle)
    out: list[Point] = []
    for p in poly:
        x, y = float(p[0]), float(p[1])
        out.append((x * c - y * s + ox, x * s + y * c + oy))
    return out

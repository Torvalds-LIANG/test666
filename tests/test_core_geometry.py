"""CORE 几何模块测试（多边形/胶囊体/向量）。不依赖引擎其余部分。"""
from __future__ import annotations

import math

import pytest

from lite3_arena.core import geometry as g

SQUARE = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
LSHAPE = [(0.0, 0.0), (3.0, 0.0), (3.0, 1.2), (1.2, 1.2), (1.2, 3.0), (0.0, 3.0)]


class TestScalars:
    def test_wrap_angle(self) -> None:
        assert g.wrap_angle(0.5) == pytest.approx(0.5)
        assert abs(g.wrap_angle(math.pi)) == pytest.approx(math.pi)
        assert abs(g.wrap_angle(-math.pi)) == pytest.approx(math.pi)
        assert abs(g.wrap_angle(3.0 * math.pi)) == pytest.approx(math.pi)
        assert abs(g.wrap_angle(2.0 * math.pi + 0.1) - 0.1) < 1e-12
        assert -math.pi - 1e-12 <= g.wrap_angle(-10.0) <= math.pi + 1e-12
        assert g.wrap_angle(g.wrap_angle(12.34)) == pytest.approx(g.wrap_angle(12.34))

    def test_angle_diff(self) -> None:
        assert g.angle_diff(0.1, 6.2) == pytest.approx(0.1 - (6.2 - 2 * math.pi))
        assert g.angle_diff(math.pi - 0.01, -math.pi + 0.01) == pytest.approx(-0.02)

    def test_vectors(self) -> None:
        v = g.rotate((1.0, 0.0), math.pi / 2)
        assert v[0] == pytest.approx(0.0, abs=1e-12)
        assert v[1] == pytest.approx(1.0)
        assert g.length(g.add((1, 2), (3, 4))) == pytest.approx(math.hypot(4, 6))
        assert g.cross((1, 0), (0, 1)) == pytest.approx(1.0)
        assert g.normalize((0.0, 0.0)) == (0.0, 0.0)
        assert g.normalize((3.0, 4.0)) == pytest.approx((0.6, 0.8))
        assert g.heading_dir(0.0) == pytest.approx((1.0, 0.0))

    def test_body_world_roundtrip(self) -> None:
        heading = 0.7
        v_body = (0.8, -0.3)
        world = g.body_to_world(heading, v_body)
        back = g.world_to_body(heading, world)
        assert back == pytest.approx(v_body)

    def test_clamp(self) -> None:
        assert g.clamp(1.5, 0.0, 1.0) == 1.0
        assert g.clamp(-0.5, 0.0, 1.0) == 0.0
        assert g.clamp(0.5, 0.0, 1.0) == 0.5


class TestPolygon:
    def test_area_ccw_cw(self) -> None:
        assert g.polygon_signed_area(SQUARE) == pytest.approx(4.0)
        assert g.polygon_area(list(reversed(SQUARE))) == pytest.approx(4.0)
        assert g.polygon_signed_area(list(reversed(SQUARE))) == pytest.approx(-4.0)
        assert g.polygon_area(LSHAPE) == pytest.approx(5.76)

    def test_ensure_ccw(self) -> None:
        cw = list(reversed(LSHAPE))
        fixed = g.ensure_ccw(cw)
        assert g.polygon_signed_area(fixed) > 0
        assert g.polygon_area(fixed) == pytest.approx(g.polygon_area(LSHAPE))

    def test_centroid(self) -> None:
        assert g.polygon_centroid(SQUARE) == pytest.approx((0.0, 0.0))
        # 3x1.2 底边 + 1.2x1.8 竖边 组成的 L 形质心手工计算
        rect1 = (3.0 * 1.2, (1.5, 0.6))    # 底边矩形 x:0~3, y:0~1.2
        rect2 = (1.2 * 1.8, (0.6, 2.1))    # 上半段 x:0~1.2, y:1.2~3.0
        cx = (rect1[0] * rect1[1][0] + rect2[0] * rect2[1][0]) / (rect1[0] + rect2[0])
        cy = (rect1[0] * rect1[1][1] + rect2[0] * rect2[1][1]) / (rect1[0] + rect2[0])
        assert g.polygon_centroid(LSHAPE) == pytest.approx((cx, cy))

    def test_perimeter_bounds(self) -> None:
        assert g.polygon_perimeter(SQUARE) == pytest.approx(8.0)
        assert g.polygon_bounds(SQUARE) == (-1.0, -1.0, 1.0, 1.0)

    def test_point_in_polygon(self) -> None:
        assert g.point_in_polygon((0.0, 0.0), SQUARE)
        assert not g.point_in_polygon((1.5, 0.0), SQUARE)
        assert g.point_in_polygon((2.0, 0.5), LSHAPE)
        assert g.point_in_polygon((0.5, 2.0), LSHAPE)
        assert not g.point_in_polygon((2.0, 2.0), LSHAPE)  # L 形缺口

    def test_signed_distance(self) -> None:
        assert g.signed_distance_to_polygon((0.0, 0.0), SQUARE) == pytest.approx(1.0)
        assert g.signed_distance_to_polygon((2.0, 0.0), SQUARE) == pytest.approx(-1.0)
        assert g.signed_distance_to_polygon((2.0, 2.0), SQUARE) == pytest.approx(
            -math.hypot(1.0, 1.0))
        # (1.5,1.5) 在 L 缺口内，最近边界是竖边 x=1.2 → -0.3
        assert g.signed_distance_to_polygon((1.5, 1.5), LSHAPE) == pytest.approx(-0.3)
        assert g.signed_distance_to_polygon((0.6, 0.6), LSHAPE) > 0

    def test_convex_simple(self) -> None:
        assert g.is_convex(SQUARE)
        assert not g.is_convex(LSHAPE)
        assert g.is_simple_polygon(SQUARE)
        assert g.is_simple_polygon(LSHAPE)
        assert not g.is_simple_polygon([(0, 0), (1, 1), (1, 0), (0, 1)])  # 自交
        assert not g.is_simple_polygon([(0, 0), (1, 0), (0, 0), (0, 1)])  # 退化尖刺
        assert not g.is_simple_polygon([(0, 0), (1, 0)])
        assert not g.is_simple_polygon([(0, 0), (1, 0), (2, 0)])  # 零面积

    def test_inscribed_radius(self) -> None:
        center, radius = g.polygon_inscribed_radius_estimate(SQUARE, grid=10)
        assert radius == pytest.approx(1.0, abs=0.05)
        assert center == pytest.approx((0.0, 0.0), abs=0.2)


class TestSegments:
    def test_distance_point_segment(self) -> None:
        assert g.distance_point_segment((0, 1), (-1, 0), (1, 0)) == pytest.approx(1.0)
        assert g.distance_point_segment((2, 0), (-1, 0), (1, 0)) == pytest.approx(1.0)
        assert g.closest_point_on_segment((0, 2), (-1, 0), (1, 0)) == pytest.approx(
            (0.0, 0.0))
        # 退化线段
        assert g.distance_point_segment((0, 0), (3, 4), (3, 4)) == pytest.approx(5.0)

    def test_segment_segment_closest(self) -> None:
        # 平行线
        pa, pb, d = g.segment_segment_closest((0, 0), (1, 0), (0, 1), (1, 1))
        assert d == pytest.approx(1.0)
        # 十字交叉
        _, _, d2 = g.segment_segment_closest((0, -1), (0, 1), (-1, 0), (1, 0))
        assert d2 == pytest.approx(0.0)
        # 端点间
        assert g.segment_segment_distance((0, 0), (1, 0), (3, 0), (2, 0)) == pytest.approx(1.0)
        # 退化点-线段
        assert g.segment_segment_distance((0.5, 2), (0.5, 2), (0, 0), (1, 0)) == pytest.approx(2.0)
        # 对称性
        d3 = g.segment_segment_distance((0, 0), (1, 2), (2, 0), (0, 3))
        d4 = g.segment_segment_distance((2, 0), (0, 3), (0, 0), (1, 2))
        assert d3 == pytest.approx(d4)


class TestCapsule:
    def test_axis(self) -> None:
        p0, p1 = g.capsule_axis((1.0, 2.0), 0.0, 0.12)
        assert p0 == pytest.approx((0.88, 2.0))
        assert p1 == pytest.approx((1.12, 2.0))
        p0, p1 = g.capsule_axis((0.0, 0.0), math.pi / 2, 0.12)
        assert p0 == pytest.approx((0.0, -0.12))
        assert p1 == pytest.approx((0.0, 0.12))

    def test_capsule_capsule_contact(self) -> None:
        # 两个胶囊正对，中心距 0.8：轴线最近距离 0.8-0.24=0.56，间隙 0.56-0.37=0.19
        c = g.capsule_capsule_contact((0, 0), 0.0, 0.12, 0.185,
                                      (0.8, 0), math.pi, 0.12, 0.185)
        assert c.axis_distance == pytest.approx(0.56)
        assert c.gap == pytest.approx(0.19)
        assert c.normal == pytest.approx((1.0, 0.0))
        assert not c.touching
        # 中心距 0.5 → 穿透
        c2 = g.capsule_capsule_contact((0, 0), 0.0, 0.12, 0.185,
                                       (0.5, 0), 0.0, 0.12, 0.185)
        assert c2.touching
        assert c2.penetration == pytest.approx(0.11)  # gap = 0.26-0.37 = -0.11
        # 垂直方向：A 水平轴 (-0.12..0.12,0)，B 竖直中心 (0,0.65) 轴 (0,0.53..0.77)
        c3 = g.capsule_capsule_contact((0, 0), 0.0, 0.12, 0.185,
                                       (0, 0.65), math.pi / 2, 0.12, 0.185)
        assert c3.axis_distance == pytest.approx(0.53)
        assert c3.gap == pytest.approx(0.16)
        # 完全重合：不崩溃，法线为固定方向
        c4 = g.capsule_capsule_contact((0, 0), 0.0, 0.12, 0.185,
                                       (0, 0), 0.0, 0.12, 0.185)
        assert c4.touching
        assert g.length(c4.normal) == pytest.approx(1.0)
        assert g.capsule_capsule_gap((0, 0), 0, 0.12, 0.185, (0.8, 0), 0, 0.12, 0.185) == pytest.approx(0.19)

    def test_capsule_polygon_clearance(self) -> None:
        # 圆形狗（half_length=0）在正方形中心：1 - 0.185
        clear = g.capsule_polygon_clearance((0, 0), 0.0, 0.0, 0.185, SQUARE)
        assert clear == pytest.approx(0.815)
        # 靠近右边界，圆形狗：中心 x=0.9 → 0.1-0.185 <0
        assert g.capsule_polygon_clearance((0.9, 0), 0.0, 0.0, 0.185, SQUARE) == pytest.approx(-0.085)
        # 胶囊沿 x 轴放在 (0.7,0)：轴线 0.58..0.82 → 到 x=1 距离 0.18 → 0.18-0.185<0
        assert g.capsule_polygon_clearance((0.7, 0), 0.0, 0.12, 0.185, SQUARE) < 0
        # 中心在场地外：带符号距离为负
        out = g.capsule_polygon_clearance((2.0, 0), 0.0, 0.12, 0.185, SQUARE)
        assert out < -0.5
        # 竖直胶囊在中心：到左右边界 1，到上下边界 1 → 1 - 0.12 - 0.185 = 0.695
        assert g.capsule_polygon_clearance((0, 0), math.pi / 2, 0.12, 0.185,
                                           SQUARE) == pytest.approx(0.695)

    def test_capsule_boundary_points_inside_capsule(self) -> None:
        pose = (0.3, 0.2, 0.4)
        points = g.capsule_boundary_points(pose[:2], pose[2], 0.12, 0.185)
        assert len(points) > 5
        for p in points:
            # 每个采样点都在中心 max_extent 范围内（大致）
            assert g.distance(p, pose[:2]) <= g.capsule_max_extent(0.12, 0.185) + 1e-9

    def test_transform_polygon(self) -> None:
        moved = g.transform_polygon(SQUARE, angle=math.pi / 2, offset=(2.0, 0.0))
        assert g.polygon_area(moved) == pytest.approx(g.polygon_area(SQUARE))
        # 中心 (1,-1) 旋转 90° 后 → 原 (1,-1) → (1,1) 再平移 (2,0) → (3,1)
        assert g.polygon_centroid(moved) == pytest.approx((2.0, 0.0))

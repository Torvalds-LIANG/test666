"""CORE 场地库与预设档案测试（预设、校验、用户场地读写、深拷贝、meta）。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from lite3_arena import ARENA_DIR
from lite3_arena.core import arenas, geometry, profiles
from lite3_arena.core.types import (
    ArenaSpec,
    RobotProfile,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
)

EXPECTED_ARENA_IDS = {
    "square_3m", "square_4m", "rect_5x3", "circle_4m", "octagon_5m",
    "lshape", "hourglass", "dumbbell", "star6", "polygon6_irregular",
}


class TestArenaPresets:
    def test_preset_count_and_ids(self) -> None:
        ids = {a.id for a in arenas.ARENA_PRESETS}
        assert EXPECTED_ARENA_IDS <= ids
        assert len(ids) == len(arenas.ARENA_PRESETS)  # id 唯一
        assert len(ids) >= 10

    def test_preset_geometry_valid(self) -> None:
        for arena in arenas.ARENA_PRESETS:
            poly = arena.polygon
            assert len(poly) >= 3
            assert geometry.is_simple_polygon(poly), arena.id
            assert geometry.polygon_signed_area(poly) > 0, f"{arena.id} 必须 CCW"
            assert 2.0 <= arena.area, arena.id
            min_x, min_y, max_x, max_y = arena.bounds
            # 尺度在 3~5 m 级别（外接尺寸不超过 6 m，不小于 2.5 m）
            span = max(max_x - min_x, max_y - min_y)
            assert 2.5 <= span <= 6.0, arena.id
            # 质心在原点附近（预设坐标以质心为原点）
            cx, cy = arena.centroid
            assert abs(cx) < 1e-5 and abs(cy) < 1e-5, arena.id
            assert "preset" in arena.tags
            assert arena.name
            assert arena.description

    def test_preset_shapes_include_concave(self) -> None:
        convex = [a for a in arenas.ARENA_PRESETS if geometry.is_convex(a.polygon)]
        concave = [a for a in arenas.ARENA_PRESETS if not geometry.is_convex(a.polygon)]
        assert len(convex) >= 5
        assert len(concave) >= 3

    def test_preset_json_files_exist_and_match(self) -> None:
        for arena in arenas.ARENA_PRESETS:
            path = ARENA_DIR / f"{arena.id}.json"
            assert path.exists(), f"缺少预设场地 JSON: {path}"
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["id"] == arena.id
            assert data["name"] == arena.name
            loaded = ArenaSpec.from_dict(data)
            assert loaded.polygon == arena.polygon
            assert loaded.area == pytest.approx(arena.area)

    def test_all_presets_have_5m_circle_area(self) -> None:
        """用户要求：所有预设场地不论形状，大小≈直径 5 m 圆（面积 π×2.5²）。"""
        import math
        target = math.pi * 2.5 ** 2
        for arena in arenas.ARENA_PRESETS:
            assert arena.area == pytest.approx(target, rel=0.01), arena.id

    def test_list_arenas(self) -> None:
        listed = arenas.list_arenas()
        ids = [a.id for a in listed]
        assert ids[: len(arenas.ARENA_PRESETS)] == [a.id for a in arenas.ARENA_PRESETS]
        assert len(ids) == len(set(ids))  # 去重

    def test_get_arena(self) -> None:
        arena = arenas.get_arena("square_4m")
        assert arena.id == "square_4m"
        assert arenas.get_arena("lshape").id == "lshape"
        with pytest.raises(KeyError):
            arenas.get_arena("does_not_exist")

    def test_default_pool(self) -> None:
        pool = arenas.default_arena_pool()
        assert len(pool) >= 10
        assert all(isinstance(a, ArenaSpec) for a in pool)
        assert {a.id for a in pool} == {a.id for a in arenas.ARENA_PRESETS}

    def test_arena_contains_and_clearance(self) -> None:
        arena = arenas.get_arena("square_4m")
        assert arena.contains((0.0, 0.0))
        assert not arena.contains((3.0, 0.0))
        # 预设已统一为"≈5 m 圆面积"的尺度；中心到边界净空应 > 2 m
        assert arena.signed_clearance((0.0, 0.0)) > 2.0


class TestArenaValidation:
    def test_validate_polygon_ok(self) -> None:
        pts = arenas.validate_polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
        assert geometry.polygon_signed_area(pts) > 0
        # CW 输入会被自动转成 CCW
        pts_cw = arenas.validate_polygon([(0, 0), (0, 2), (2, 2), (2, 0)])
        assert geometry.polygon_signed_area(pts_cw) > 0

    def test_validate_polygon_rejects(self) -> None:
        with pytest.raises(ValueError):
            arenas.validate_polygon([(0, 0), (1, 0)])  # 顶点不足
        with pytest.raises(ValueError):
            arenas.validate_polygon([(0, 0), (1, 1), (1, 0), (0, 1)])  # 自交
        with pytest.raises(ValueError):
            arenas.validate_polygon([(0, 0), (1, 0), (2, 0)])  # 零面积

    def test_make_arena(self) -> None:
        arena = arenas.make_arena("我的场地", [(0, 0), (2, 0), (2, 2), (0, 2)],
                                  description="测试")
        assert arena.id.startswith("user_")
        assert arena.name == "我的场地"
        assert arena.area == pytest.approx(4.0)
        # 同一多边形+名称 → 稳定 id
        arena2 = arenas.make_arena("我的场地", [(0, 0), (2, 0), (2, 2), (0, 2)],
                                   description="测试")
        assert arena2.id == arena.id

    def test_validate_polygon_from_types(self) -> None:
        with pytest.raises(ValueError):
            ArenaSpec(id="bad", name="bad", polygon=((0, 0), (1, 1), (1, 0), (0, 1)))
        # ArenaSpec 自身只查面积/顶点数；简单性由 arenas.arena_from_dict 校验
        with pytest.raises(ValueError):
            arenas.arena_from_dict({"id": "bad", "name": "bad",
                                    "polygon": [[0, 0], [1, 1], [1, 0], [0, 1]]})


class TestUserArenaStorage:
    @pytest.fixture()
    def isolated_dir(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> Path:
        target = tmp_path / "arenas"
        target.mkdir()
        monkeypatch.setattr(arenas, "ARENA_DIR", target)
        return target

    def test_save_list_get_delete(self, isolated_dir: Path) -> None:
        custom = arenas.make_arena("用户场地", [(-1, -1), (1, -1), (1, 1), (-1, 1)])
        saved = arenas.save_arena(custom)
        assert saved.id.startswith("user_")
        assert (isolated_dir / f"{saved.id}.json").exists()
        # list/get 可见
        ids = {a.id for a in arenas.list_arenas()}
        assert saved.id in ids
        got = arenas.get_arena(saved.id)
        assert got.name == "用户场地"
        assert got.area == pytest.approx(4.0)
        # 覆盖保存同一 id
        saved2 = arenas.save_arena(saved)
        assert saved2.id == saved.id
        # 删除
        arenas.delete_arena(saved.id)
        assert not (isolated_dir / f"{saved.id}.json").exists()
        with pytest.raises(KeyError):
            arenas.get_arena(saved.id)

    def test_save_with_preset_id_gets_new_id(self, isolated_dir: Path) -> None:
        arena = arenas.make_arena("伪装预设", [(-1, -1), (1, -1), (1, 1), (-1, 1)])
        saved = arenas.save_arena(arena)
        assert saved.id.startswith("user_")
        # 预设 id 不允许被覆盖：用 ArenaSpec 直接构造 preset id 保存
        fake = ArenaSpec(id="square_4m", name="假的", polygon=((-1, -1), (1, -1), (1, 1), (-1, 1)))
        saved_fake = arenas.save_arena(fake)
        assert saved_fake.id != "square_4m"
        assert arenas.get_arena("square_4m").name != "假的"

    def test_delete_rules(self, isolated_dir: Path) -> None:
        with pytest.raises(ValueError):
            arenas.delete_arena("square_4m")
        with pytest.raises(ValueError):
            arenas.delete_arena("not_prefixed")
        with pytest.raises(KeyError):
            arenas.delete_arena("user_missing")

    def test_corrupt_file_skipped(self, isolated_dir: Path) -> None:
        (isolated_dir / "user_broken.json").write_text("{not json", encoding="utf-8")
        listed = arenas.list_arenas()  # 不应抛异常
        assert listed
        assert all(a.id != "user_broken" for a in listed)

    def test_arena_dir_helper(self, isolated_dir: Path) -> None:
        assert arenas.arena_dir() == isolated_dir
        assert isolated_dir.exists()


class TestProfiles:
    def test_robot_presets(self) -> None:
        assert "lite3_pro" in profiles.ROBOT_PRESETS
        assert "lite3_fast" in profiles.ROBOT_PRESETS
        assert "lite3_slow" in profiles.ROBOT_PRESETS
        pro = profiles.get_robot("lite3_pro")
        assert isinstance(pro, RobotProfile)
        assert pro.body_length_m == pytest.approx(0.61)
        assert pro.body_width_m == pytest.approx(0.37)
        assert pro.capsule_radius == pytest.approx(0.185)
        assert pro.capsule_half_length == pytest.approx(0.12)
        # 标定建议：a_forward≈4.0、wz_max=2.0、执行延迟 50ms、死区 0.015
        assert pro.a_forward_max == pytest.approx(4.0)
        assert pro.wz_max == pytest.approx(2.0)
        assert pro.actuation_latency_s == pytest.approx(0.05)
        assert pro.command_deadband == pytest.approx(0.015)
        fast = profiles.get_robot("lite3_fast")
        slow = profiles.get_robot("lite3_slow")
        assert fast.vx_max > pro.vx_max > slow.vx_max

    def test_sensor_presets(self) -> None:
        ids = set(profiles.SENSOR_PRESETS)
        assert {"ideal", "realistic", "harsh"} <= ids
        ideal = profiles.get_sensor("ideal")
        assert ideal.fov_deg == pytest.approx(360.0)
        assert ideal.detect_latency_s == 0.0
        assert ideal.pos_noise_std == 0.0
        assert ideal.odom_drift_mps == 0.0
        realistic = profiles.get_sensor("realistic")
        assert realistic.fov_deg == pytest.approx(120.0)
        assert realistic.range_m == pytest.approx(4.0)
        assert realistic.detect_latency_s == pytest.approx(0.10)
        assert realistic.pos_noise_std == pytest.approx(0.06)
        harsh = profiles.get_sensor("harsh")
        assert harsh.fov_deg < realistic.fov_deg
        assert harsh.pos_noise_std > realistic.pos_noise_std
        assert harsh.detect_latency_s > realistic.detect_latency_s

    def test_rules_presets(self) -> None:
        ids = set(profiles.RULES_PRESETS)
        assert {"official_corrected", "experiment_push"} <= ids
        official = profiles.get_rules("official_corrected")
        assert official.contact_mode == "fault"
        assert official.boundary_mode == "body"
        assert official.rounds == 3
        assert official.round_seconds == pytest.approx(45.0)
        assert official.timeout_outcome == "draw"
        push = profiles.get_rules("experiment_push")
        assert push.contact_mode == "push"

    def test_spawn_presets(self) -> None:
        ids = set(profiles.SPAWN_PRESETS)
        assert ids == {"symmetric", "random", "fixed", "near_edge"}
        for key, spawn in profiles.SPAWN_PRESETS.items():
            assert isinstance(spawn, SpawnConfig)
            assert spawn.mode == key or key == "symmetric"

    def test_get_returns_deep_copy(self) -> None:
        rules = profiles.get_rules("official_corrected")
        rules.rounds = 99
        rules.description = "被修改"
        assert profiles.RULES_PRESETS["official_corrected"].rounds == 3
        assert profiles.get_rules("official_corrected").rounds == 3
        robot = profiles.get_robot("lite3_pro")
        robot.vx_max = 9.9
        assert profiles.ROBOT_PRESETS["lite3_pro"].vx_max == pytest.approx(1.0)
        sensor = profiles.get_sensor("realistic")
        sensor.fov_deg = 10.0
        assert profiles.SENSOR_PRESETS["realistic"].fov_deg == pytest.approx(120.0)
        spawn = profiles.get_spawn("symmetric")
        spawn.separation_m = 9.9
        assert profiles.SPAWN_PRESETS["symmetric"].separation_m == pytest.approx(1.6)

    def test_get_by_dict_or_instance(self) -> None:
        robot = profiles.get_robot({"id": "custom", "name": "自定义", "vx_max": 0.8})
        assert isinstance(robot, RobotProfile)
        assert robot.vx_max == pytest.approx(0.8)
        robot2 = profiles.get_robot(robot)
        assert robot2 is not robot
        assert robot2.to_dict() == robot.to_dict()
        rules = profiles.get_rules({"rounds": 1, "round_seconds": 5.0})
        assert rules.rounds == 1
        assert rules.round_seconds == pytest.approx(5.0)

    def test_get_unknown_key(self) -> None:
        with pytest.raises(KeyError):
            profiles.get_robot("nope")
        with pytest.raises(KeyError):
            profiles.get_sensor("nope")
        with pytest.raises(KeyError):
            profiles.get_rules("nope")
        with pytest.raises(KeyError):
            profiles.get_spawn("nope")

    def test_get_bad_type(self) -> None:
        with pytest.raises(TypeError):
            profiles.get_robot(123)  # type: ignore[arg-type]

    def test_presets_meta(self) -> None:
        meta = profiles.presets_meta()
        assert set(meta) == {"robots", "sensors", "rules", "spawns"}
        for group, entries in meta.items():
            assert entries, group
            for entry in entries:
                assert set(entry) >= {"id", "name", "description", "data"}
                assert entry["id"]
                assert entry["name"]
                assert isinstance(entry["data"], dict)
        # 可 JSON 序列化（Web /api/meta 依赖）
        text = json.dumps(meta, ensure_ascii=False)
        assert "lite3_pro" in text
        assert "official_corrected" in text
        # 深拷贝：改返回值不影响预设
        meta["robots"][0]["data"]["vx_max"] = 99.0
        assert profiles.presets_meta()["robots"][0]["data"]["vx_max"] != 99.0

    def test_reset_presets(self) -> None:
        original = profiles.ROBOT_PRESETS["lite3_pro"].vx_max
        profiles.ROBOT_PRESETS["lite3_pro"].vx_max = 42.0
        profiles.reset_presets()
        assert profiles.ROBOT_PRESETS["lite3_pro"].vx_max == original

    def test_defaults_are_valid(self) -> None:
        assert isinstance(profiles.get_rules(profiles.DEFAULT_RULES), RulesConfig)
        assert isinstance(profiles.get_sensor(profiles.DEFAULT_SENSOR), SensorProfile)
        assert isinstance(profiles.get_robot(profiles.DEFAULT_ROBOT), RobotProfile)
        assert isinstance(profiles.get_spawn(profiles.DEFAULT_SPAWN), SpawnConfig)

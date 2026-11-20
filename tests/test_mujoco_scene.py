"""双狗 MuJoCo 场景合成测试（P0）。"""

from __future__ import annotations

import math

import pytest

mujoco = pytest.importorskip("mujoco")

from lite3_arena.core.types import ArenaSpec
from lite3_arena.mujoco.scene import (
    COLLISION_MODE_FULL,
    COLLISION_MODE_TORSO_FEET,
    DEFAULT_WALL_HEIGHT,
    DOG_PREFIXES,
    LEGS,
    JOINT_KINDS,
    build_scene_xml,
    build_two_dog_model,
    clear_scene_cache,
    default_arena,
    dog_model_maps,
    model_info,
    polygon_walls,
    scene_summary,
)


@pytest.fixture(scope="module")
def model():
    clear_scene_cache()
    m = build_two_dog_model(default_arena())
    yield m
    clear_scene_cache()


def test_scene_compiles_and_counts(model):
    info = model_info(model)
    # 两狗（每狗 19 nq / 18 nv / 12 执行器）+ 地面/墙
    assert info["nq"] == 38
    assert info["nv"] == 36
    assert info["nu"] == 24
    assert info["nbody"] == 35
    assert info["njnt"] == 26
    assert info["nkey"] == 1
    assert info["mass_kg"] == pytest.approx(23.875, abs=0.01)
    assert info["timestep"] == pytest.approx(0.002)


def test_two_free_joints_and_actuators(model):
    free = [i for i in range(model.njnt) if int(model.jnt_type[i]) == 0]
    assert len(free) == 2
    a, b = dog_model_maps(model)
    assert len(a.joint_qpos_addr) == 12 and len(b.joint_qpos_addr) == 12
    assert len(a.actuator_ids) == 12 and len(b.actuator_ids) == 12
    assert a.free_qpos_addr == 0
    assert b.free_qpos_addr == 19
    assert a.body_id == model.body("a_TORSO").id
    # 力矩峰值：HipX/HipY ±24，Knee ±36
    for dog in (a, b):
        for leg in LEGS:
            for kind in JOINT_KINDS:
                aid = model.actuator(f"{dog.prefix}{leg}_{kind}_joint_ctrl").id
                peak = 36.0 if kind == "Knee" else 24.0
                assert model.actuator_ctrlrange[aid][1] == pytest.approx(peak)


def test_all_names_prefixed_and_unique(model):
    names = [model.body(i).name for i in range(1, model.nbody)]
    named = [n for n in names if n]
    assert len(named) == len(set(named)), "body 名字必须唯一"
    for prefix in DOG_PREFIXES:
        dog_bodies = [n for n in named if n.startswith(prefix)]
        assert len(dog_bodies) == 17, "每狗 17 个 body（躯干+4 髋+4 大腿+4 小腿+4 脚）"
    # 执行器 / 关节 / geom 都带前缀
    for i in range(model.nu):
        assert model.actuator(i).name.startswith(DOG_PREFIXES), model.actuator(i).name
    for i in range(1, model.njnt):
        assert model.joint(i).name.startswith(DOG_PREFIXES), model.joint(i).name
    for i in range(model.ngeom):
        nm = model.geom(i).name
        if nm and nm not in ("arena_floor",) and not nm.startswith("wall_"):
            assert nm.startswith(DOG_PREFIXES), nm
    # 相机：两狗各 2 + 场地 2
    cams = {model.camera(i).name for i in range(model.ncam)}
    assert {"arena_camera", "top_camera"} <= cams
    assert {"a_front_camera", "a_side_camera", "b_front_camera", "b_side_camera"} <= cams


def test_scene_xml_prefixes_references():
    xml = build_scene_xml(default_arena())
    # mesh 名与引用都带前缀，且文件路径复用同一份 meshes
    assert 'mesh="a_torso.STL"' in xml
    assert 'mesh="b_torso.STL"' in xml
    assert 'file="meshes/torso.STL"' in xml
    assert "a_floating_base" in xml and "b_floating_base" in xml
    assert 'joint="a_FL_HipX_joint"' in xml
    assert "a_TORSO_site" in xml and "b_TORSO_site" in xml
    # 两狗各自 12 个 motor
    assert xml.count("<motor name=") == 24
    # 视觉 geom 用每狗专属材质（蓝/红）
    assert 'material="a_body_mat"' in xml
    assert 'material="b_body_mat"' in xml


def test_walls_generated_from_polygon():
    poly = ((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0))
    walls = polygon_walls(poly, height=0.35, thickness=0.06)
    assert len(walls) == 4
    for wall in walls:
        assert wall["size"][2] == pytest.approx(0.175)
        # 墙中心应在多边形外侧 3 cm（内表面与边界对齐）
        x, y, _ = wall["pos"]
        assert max(abs(x), abs(y)) <= 2.0 + 0.031
    # 不规则 5 边形 → 5 段墙
    irregular = ArenaSpec(id="irr", name="不规则", polygon=(
        (-2, -2), (2.4, -2), (2.4, 1.2), (0.5, 2.4), (-2, 2.0)))
    model = build_two_dog_model(irregular)
    wall_names = [model.geom(i).name for i in range(model.ngeom)
                  if (model.geom(i).name or "").startswith("wall_")]
    assert len(wall_names) == 5
    assert model.geom("arena_floor").id >= 0


def test_initial_keyframe_places_two_dogs(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    a, b = dog_model_maps(model)
    za = float(data.qpos[a.free_qpos_addr + 2])
    zb = float(data.qpos[b.free_qpos_addr + 2])
    assert 0.28 < za < 0.40 and 0.28 < zb < 0.40
    # keyframe 中两只狗 x 不同（默认出生位姿分开）
    xa = float(data.qpos[a.free_qpos_addr])
    xb = float(data.qpos[b.free_qpos_addr])
    assert abs(xa - xb) > 0.5
    assert data.ncon > 0, "keyframe 站位应踩到地面"


def test_dog_dog_collision_masks():
    """官方 MJCF 默认两狗互穿；场景合成后必须能检测到狗-狗接触。"""
    model = build_two_dog_model(default_arena(), collision_mode=COLLISION_MODE_TORSO_FEET)
    data = mujoco.MjData(model)
    a, b = dog_model_maps(model)
    data.qpos[:] = 0.0
    mujoco.mj_resetDataKeyframe(model, data, 0)
    # 两只狗躯干重叠 0.25 m
    data.qpos[a.free_qpos_addr:a.free_qpos_addr + 3] = [0.0, 0.0, 0.33]
    data.qpos[b.free_qpos_addr:b.free_qpos_addr + 3] = [0.25, 0.0, 0.33]
    data.qpos[a.free_qpos_addr + 3:a.free_qpos_addr + 7] = [1, 0, 0, 0]
    data.qpos[b.free_qpos_addr + 3:b.free_qpos_addr + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    pairs = set()
    for i in range(data.ncon):
        con = data.contact[i]
        n1 = model.geom(con.geom1).name or ""
        n2 = model.geom(con.geom2).name or ""
        if (n1.startswith("a_") and n2.startswith("b_")) or (
                n1.startswith("b_") and n2.startswith("a_")):
            pairs.add((min(n1, n2), max(n1, n2)))
    assert len(pairs) > 0, "两狗重叠时必须产生狗-狗接触"
    # 自身碰撞应被掩码关闭：不应出现 a_ ↔ a_ 的碰撞几何接触
    for i in range(data.ncon):
        con = data.contact[i]
        n1 = model.geom(con.geom1).name or ""
        n2 = model.geom(con.geom2).name or ""
        assert not (n1.startswith("a_") and n2.startswith("a_") and
                    ("collision" in n1 and "collision" in n2)
                    and "FOOT" not in n1 and "FOOT" not in n2), f"自碰撞未关闭: {n1} {n2}"


def test_full_collision_mode_still_compiles():
    model = build_two_dog_model(default_arena(), collision_mode=COLLISION_MODE_FULL)
    info = model_info(model)
    assert info["nq"] == 38 and info["nu"] == 24
    # full 模式保留官方全部碰撞 mesh（49 → 73，含墙/地面）
    assert info["ngeom"] > 60


def test_scene_cache_and_summary():
    clear_scene_cache()
    m1 = build_two_dog_model(default_arena())
    m2 = build_two_dog_model(default_arena())
    assert m1 is m2, "同参数应命中模型缓存"
    clear_scene_cache()
    m3 = build_two_dog_model(default_arena())
    assert m3 is not m1
    summary = scene_summary(default_arena())
    assert summary["model"]["nq"] == 38
    assert summary["dogs"]["a_"]["n_actuators"] == 12
    assert summary["dogs"]["b_"]["n_joints"] == 12


def test_default_arena_ccw():
    arena = default_arena()
    assert arena.area == pytest.approx(16.0)
    assert default_arena().polygon[0] == (-2.0, -2.0)
    assert math.isclose(DEFAULT_WALL_HEIGHT, 0.35)

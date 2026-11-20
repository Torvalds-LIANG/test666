"""Lite3 双狗 MuJoCo 场景合成（P0）。

把官方 Lite3 MJCF（`assets/lite3_mjcf/Lite3.xml` + `meshes/`，来源
DeepRoboticsLab/deep_robotics_model）程序化扩展成：

* 两只同名空间化的狗：所有 body / geom / mesh / joint / actuator / site /
  camera / sensor / contact-exclude 名字分别加 ``a_`` / ``b_`` 前缀，
  引用（mesh file、joint、actuator target、sensor site/objname）同步修正；
* 由 :class:`lite3_arena.core.types.ArenaSpec` 多边形生成的薄 box 围栏
  （高度可调，默认 0.35 m）与大面积地面；
* 光照、相机、地面材质、共享视觉材质；
* 两狗互撞掩码（官方 MJCF 的 collision geom 是 ``contype=0/conaffinity=1``，
  默认两狗直接互穿；这里在编译前改成 ``a_``: 1/4，``b_``: 4/1，
  保持"自身连杆不互撞"的原行为）；
* 一个 ``home`` keyframe（两狗站立姿态 + 初始位姿），便于渲染/查看器。

实现方式：用 :mod:`xml.etree.ElementTree` 拼接 XML，再通过
``mujoco.MjModel.from_xml_string`` 编译（加载瞬间 chdir 到模型目录，规避
MuJoCo C++ 层对含非 ASCII 绝对路径的限制）。
"""

from __future__ import annotations

import copy
import math
import os
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

try:  # 无 mujoco 环境必须能 import 本模块（优雅降级）
    import mujoco  # type: ignore

    HAVE_MUJOCO = True
    MUJOCO_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - 取决于运行环境
    mujoco = None  # type: ignore
    HAVE_MUJOCO = False
    MUJOCO_ERROR = f"{type(_exc).__name__}: {_exc}"

from ..core.types import ArenaSpec

# ---------------------------------------------------------------------------
# 常量 / 路径
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_DIR = PROJECT_ROOT / "assets" / "lite3_mjcf"
SOURCE_MODEL = ASSET_DIR / "Lite3.xml"
MESH_DIR_NAME = "meshes"

DOG_PREFIXES: tuple[str, str] = ("a_", "b_")
LEGS: tuple[str, ...] = ("FL", "FR", "HL", "HR")
JOINT_KINDS: tuple[str, ...] = ("HipX", "HipY", "Knee")

# 每只狗的碰撞掩码 (contype, conaffinity)：
#   a 狗: 1/4, b 狗: 4/1 → 狗-狗碰（1&1 / 4&4），自身不碰（1&4=0）
#   地面/墙: 1/1 → 与两只狗都碰
COLLISION_MASKS: dict[str, tuple[int, int]] = {"a_": (1, 4), "b_": (4, 1)}
WORLD_CONTYPE = 1
WORLD_CONAFFINITY = 1

DEFAULT_WALL_HEIGHT = 0.35      # m，DESIGN 要求 0.3~0.5，recon 建议 0.25~0.35
DEFAULT_WALL_THICKNESS = 0.06   # m
DEFAULT_FLOOR_MU = 0.9          # 目标有效 μ≈0.9（足端 class 同为 0.9）
DEFAULT_TIMESTEP = 0.002        # 官方 500 Hz（Game1 MJX 训练一致）

#: 碰撞几何模式
#: * ``"torso_feet"``（默认）：保留躯干 mesh + 4 个足端球；去掉 hip/thigh/shank
#:   mesh 碰撞。原因：官方 shank mesh 实际包含足端球（两者都在足底接触），
#:   多 mesh-地面接触点会带来大量摩擦/接触噪声，且 mesh 接触明显更慢；
#:   recon 也建议 Game 2 派生"足端 + 躯干"版本。狗-狗碰撞仍由躯干 mesh 负责。
#: * ``"full"``：保留官方全部碰撞 mesh（保真对照/实验用）。
COLLISION_MODE_TORSO_FEET = "torso_feet"
COLLISION_MODE_FULL = "full"
DEFAULT_COLLISION_MODE = COLLISION_MODE_TORSO_FEET
COLLISION_MODES = (COLLISION_MODE_TORSO_FEET, COLLISION_MODE_FULL)

#: 狗 A / B 在模型里的默认出生位姿 (x, y, heading)：仅用于 keyframe / 渲染，
#: 实际对局位置由 backend.reset() 写 freejoint qpos。
DEFAULT_HOME_POSES: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-0.8, 0.0, 0.0),
    (0.8, 0.0, math.pi),
)

_compiler_lock = threading.RLock()
_model_cache: dict[tuple[Any, ...], Any] = {}


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def require_mujoco() -> Any:
    """返回 mujoco 模块；不可用时抛清晰的 RuntimeError。"""
    if not HAVE_MUJOCO:
        raise RuntimeError(
            "mujoco 不可用：请先安装（pip install mujoco，本项目 venv 已装 4.x）。"
            f" 原始导入错误：{MUJOCO_ERROR}"
        )
    return mujoco


def _mesh_file(name: str) -> str:
    """官方 asset 里 file='./meshes/xxx.STL' → 'meshes/xxx.STL'（相对模型目录）。"""
    name = name.strip()
    if name.startswith("./"):
        name = name[2:]
    return name


class _chdir:
    """进程级 chdir 上下文（配合锁）：MuJoCo 编译时用相对路径打开 mesh。"""

    def __init__(self, path: Path | str) -> None:
        self._path = str(path)
        self._old: str | None = None

    def __enter__(self) -> None:
        _compiler_lock.acquire()
        self._old = os.getcwd()
        os.chdir(self._path)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._old is not None:
            os.chdir(self._old)
        _compiler_lock.release()


def default_arena() -> ArenaSpec:
    """4 m × 4 m 正方形场地（无外部依赖的兜底场地）。"""
    return ArenaSpec(
        id="square_4m",
        name="正方形 4m（默认）",
        polygon=((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)),
        description="MuJoCo 场景默认场地",
        tags=("preset",),
    )


def _as_arena(arena: ArenaSpec | None) -> ArenaSpec:
    if arena is None:
        return default_arena()
    if not isinstance(arena, ArenaSpec):
        raise TypeError(f"arena 必须是 ArenaSpec，收到 {type(arena).__name__}")
    return arena


# ---------------------------------------------------------------------------
# 名字空间化：把单狗子树 / 执行器 / 传感器前缀化并修正引用
# ---------------------------------------------------------------------------


def _remove_children_matching(parent: ET.Element, keep: Any) -> None:
    """递归删除 parent 下不满足 keep(tag, name) 的子元素。"""
    for child in list(parent):
        if child.tag in ("geom", "body") and not keep(child.tag, child.get("name") or ""):
            parent.remove(child)
        else:
            _remove_children_matching(child, keep)


def _prefix_dog_subtree(
    body_el: ET.Element,
    prefix: str,
    collision_mode: str = DEFAULT_COLLISION_MODE,
) -> ET.Element:
    """深拷贝 TORSO body 子树，给所有 name 加前缀并同步修正子内部引用。"""
    body = copy.deepcopy(body_el)
    if collision_mode == COLLISION_MODE_TORSO_FEET:
        # 只保留躯干碰撞 mesh + 足端碰撞球（body 元素本身要保留 → keep 对 body 恒真）
        def _keep(tag: str, name: str) -> bool:
            if tag != "geom":
                return True
            if not name.endswith("_collision"):
                return True
            return name.endswith("_FOOT_collision") or name == "TORSO_collision"

        _remove_children_matching(body, _keep)
    names: dict[str, str] = {}
    for el in body.iter():
        old = el.get("name")
        if old is not None:
            names[old] = prefix + old
            el.set("name", prefix + old)

    def _ref(value: str | None) -> str:
        if not value:
            return value or ""
        return names.get(value, value)

    # geom → mesh 引用（mesh 名同样加前缀）；视觉 geom 换成每狗专属材质
    for el in body.iter("geom"):
        mesh = el.get("mesh")
        if mesh:
            el.set("mesh", prefix + mesh)
        if el.get("class") == "visual":
            el.set("material", prefix + "body_mat")
        if el.get("class") == "collision":
            contype, conaffinity = COLLISION_MASKS[prefix]
            el.set("contype", str(contype))
            el.set("conaffinity", str(conaffinity))
        # site / body 引用（本模型内目前无，兜底）
        for key in ("site", "body", "joint"):
            if el.get(key):
                el.set(key, _ref(el.get(key)))
    return body


def _prefix_actuators(actuator_el: ET.Element, prefix: str) -> list[ET.Element]:
    out: list[ET.Element] = []
    for el in actuator_el:
        new = copy.deepcopy(el)
        new.set("name", prefix + (el.get("name") or ""))
        joint = el.get("joint")
        if joint:
            new.set("joint", prefix + joint)
        # 力矩峰值：HipX/HipY ±24 N·m，Knee ±36 N·m（Game1 已验证值）
        peak = 36.0 if (joint or "").endswith("Knee_joint") else 24.0
        new.set("ctrlrange", f"-{peak:g} {peak:g}")
        out.append(new)
    return out


def _prefix_sensors(sensor_el: ET.Element, prefix: str) -> list[ET.Element]:
    out: list[ET.Element] = []
    for el in sensor_el:
        new = copy.deepcopy(el)
        name = el.get("name")
        new.set("name", prefix + name if name else prefix + el.tag)
        for key in ("site", "objname"):
            if el.get(key):
                new.set(key, prefix + el.get(key))
        out.append(new)
    return out


def _prefix_excludes(contact_el: ET.Element | None, prefix: str) -> list[ET.Element]:
    if contact_el is None:
        return []
    out: list[ET.Element] = []
    for el in contact_el:
        new = copy.deepcopy(el)
        for key in ("body1", "body2"):
            if el.get(key):
                new.set(key, prefix + el.get(key))
        out.append(new)
    return out


# ---------------------------------------------------------------------------
# 场地几何：多边形 → 薄 box 墙
# ---------------------------------------------------------------------------


def polygon_walls(
    polygon: Sequence[tuple[float, float]],
    *,
    height: float = DEFAULT_WALL_HEIGHT,
    thickness: float = DEFAULT_WALL_THICKNESS,
) -> list[dict[str, Any]]:
    """CCW 简单多边形 → 沿边放置的薄 box 墙参数（内部在边的左侧，墙向外偏移）。"""
    pts = [(float(p[0]), float(p[1])) for p in polygon]
    walls: list[dict[str, Any]] = []
    for i, p0 in enumerate(pts):
        p1 = pts[(i + 1) % len(pts)]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        ux, uy = dx / length, dy / length
        # CCW 多边形：内部在左侧，外法线 = 方向右转 90°
        nx, ny = uy, -ux
        cx = 0.5 * (p0[0] + p1[0]) + nx * (thickness * 0.5)
        cy = 0.5 * (p0[1] + p1[1]) + ny * (thickness * 0.5)
        # 两端各延长半个厚度，闭合转角缝隙
        half_len = 0.5 * length + thickness * 0.5
        yaw = math.atan2(uy, ux)
        qz, qw = math.sin(yaw * 0.5), math.cos(yaw * 0.5)
        walls.append(
            {
                "name": f"wall_{i}",
                "pos": (cx, cy, height * 0.5),
                "size": (half_len, thickness * 0.5, height * 0.5),
                "quat": (qw, 0.0, 0.0, qz),
            }
        )
    return walls


def _look_at_xyaxes(
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
) -> tuple[float, ...]:
    """生成 MJCF camera 的 ``xyaxes``（相机沿本地 -z 看，+y 为上）。"""
    f = (target[0] - pos[0], target[1] - pos[1], target[2] - pos[2])
    n = math.sqrt(sum(c * c for c in f))
    if n <= 1e-9:
        f = (1.0, 0.0, 0.0)
        n = 1.0
    f = (f[0] / n, f[1] / n, f[2] / n)
    zc = (-f[0], -f[1], -f[2])  # 相机本地 +z = 视线反方向
    up_world = (0.0, 0.0, 1.0)
    if abs(zc[2]) > 0.99:  # 近似俯视：换一个上方向
        up_world = (0.0, 1.0, 0.0)
    # 本地 x = normalize(up × z)，本地 y = z × x
    xc = (
        up_world[1] * zc[2] - up_world[2] * zc[1],
        up_world[2] * zc[0] - up_world[0] * zc[2],
        up_world[0] * zc[1] - up_world[1] * zc[0],
    )
    xn = math.sqrt(sum(c * c for c in xc))
    xc = (xc[0] / xn, xc[1] / xn, xc[2] / xn)
    yc = (
        zc[1] * xc[2] - zc[2] * xc[1],
        zc[2] * xc[0] - zc[0] * xc[2],
        zc[0] * xc[1] - zc[1] * xc[0],
    )
    return tuple(xc) + tuple(yc)


def _camera_xml(
    name: str,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    *,
    fovy: float = 45.0,
) -> ET.Element:
    el = ET.Element("camera")
    el.set("name", name)
    el.set("pos", _fmt3(pos))
    el.set("xyaxes", " ".join(f"{c:.9g}" for c in _look_at_xyaxes(pos, target)))
    el.set("fovy", f"{fovy:g}")
    return el


# ---------------------------------------------------------------------------
# XML 组装
# ---------------------------------------------------------------------------


def _fmt3(v: Sequence[float]) -> str:
    return " ".join(f"{float(c):.9g}" for c in v[:3])


def _touch(el: ET.Element, **attrs: Any) -> ET.Element:
    for k, v in attrs.items():
        if isinstance(v, (tuple, list)):
            el.set(k, " ".join(f"{float(c):.9g}" for c in v))
        elif isinstance(v, bool):
            el.set(k, "true" if v else "false")
        else:
            el.set(k, str(v))
    return el


def build_scene_xml(
    arena: ArenaSpec | None = None,
    *,
    wall_height: float = DEFAULT_WALL_HEIGHT,
    wall_thickness: float = DEFAULT_WALL_THICKNESS,
    floor_mu: float = DEFAULT_FLOOR_MU,
    timestep: float = DEFAULT_TIMESTEP,
    home_poses: Sequence[Sequence[float]] | None = None,
    collision_mu: float = 0.9,
    collision_mode: str = DEFAULT_COLLISION_MODE,
) -> str:
    """生成双狗 + 围栏 + 地面/光照/相机的完整 MJCF 字符串（未编译）。

    参数
    ----
    arena : ArenaSpec | None
        场地多边形；None 用 4m 正方形。
    wall_height : float
        围栏高度（m），默认 0.35（DESIGN 允许 0.3~0.5）。
    wall_thickness : float
        围栏厚度（m）。
    floor_mu : float
        地面摩擦；足端 class 摩擦同值，有效 μ≈floor_mu。
    timestep : float
        物理步长（官方 500 Hz = 0.002）。
    home_poses : ((x,y,heading), (x,y,heading)) | None
        两狗在 keyframe 中的默认位姿。
    collision_mu : float
        狗碰撞几何（足端/躯干）摩擦系数。
    collision_mode : str
        ``"torso_feet"``（默认，躯干+足端球，推荐）或 ``"full"``（官方全部 mesh）。
    """
    if collision_mode not in COLLISION_MODES:
        raise ValueError(f"collision_mode 非法: {collision_mode!r}（可选 {COLLISION_MODES}）")
    arena = _as_arena(arena)
    if not SOURCE_MODEL.exists():  # pragma: no cover - 资产缺失属环境错误
        raise RuntimeError(f"找不到官方 Lite3 模型：{SOURCE_MODEL}（请检查 assets/lite3_mjcf/）")
    src = ET.parse(str(SOURCE_MODEL)).getroot()
    src_world = src.find("worldbody")
    src_torso = src_world.find("body") if src_world is not None else None
    if src_torso is None:  # pragma: no cover
        raise RuntimeError("官方 Lite3.xml 结构异常：缺少 worldbody/body")
    src_asset = src.find("asset")
    src_default = src.find("default")
    src_actuator = src.find("actuator")
    src_sensor = src.find("sensor")
    src_contact = src.find("contact")
    if src_asset is None or src_default is None or src_actuator is None:
        raise RuntimeError("官方 Lite3.xml 结构异常：缺少 default/asset/actuator")

    if home_poses is None:
        home_poses = DEFAULT_HOME_POSES
    if len(home_poses) != 2:
        raise ValueError("home_poses 必须是 2 个 (x, y, heading)")

    # ---- 从 kinematics 拿标称姿态（避免循环 import：controller 不 import scene）
    from .controller import NOMINAL_BASE_HEIGHT, NOMINAL_JOINT_Q

    root = ET.Element("mujoco", {"model": "lite3_arena_two_dogs"})

    # ---- compiler / option / visual / statistic ----
    ET.SubElement(
        root,
        "compiler",
        {"angle": "radian", "autolimits": "true", "eulerseq": "xyz"},
    )
    ET.SubElement(
        root,
        "option",
        {"timestep": f"{timestep:.9g}", "integrator": "Euler", "gravity": "0 0 -9.81"},
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "1280", "offheight": "720"})
    ET.SubElement(visual, "quality", {"shadowsize": "2048"})
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": "0.35 0.35 0.40", "diffuse": "0.45 0.45 0.45", "specular": "0.1 0.1 0.1"},
    )
    ET.SubElement(visual, "map", {"znear": "0.01", "zfar": "100", "fogstart": "8", "fogend": "40"})
    cx, cy = arena.centroid
    xs = [p[0] for p in arena.polygon]
    ys = [p[1] for p in arena.polygon]
    extent = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    ET.SubElement(root, "statistic", {"center": _fmt3((cx, cy, 0.2)), "extent": f"{extent:.6g}"})

    # ---- default：沿用官方 class 定义，但把 collision 摩擦调到场地值 ----
    default_el = copy.deepcopy(src_default)
    _patch_collision_default(default_el, friction=collision_mu)
    root.append(default_el)

    # ---- asset：共享材质 + 两套前缀化 mesh ----
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "material", {"name": "default_material", "rgba": "0.7 0.7 0.7 1"})
    ET.SubElement(
        asset,
        "material",
        {"name": "collision_material", "rgba": "0.0 0.4 0.8 0.2"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "ground_mat", "rgba": "0.44 0.46 0.50 1", "specular": "0.08", "shininess": "0.1"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "wall_mat", "rgba": "0.80 0.42 0.16 1", "specular": "0.15", "shininess": "0.2"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "a_body_mat", "rgba": "0.16 0.42 0.85 1", "specular": "0.35", "shininess": "0.4"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "b_body_mat", "rgba": "0.88 0.26 0.16 1", "specular": "0.35", "shininess": "0.4"},
    )
    src_meshes = [el for el in src_asset if el.tag == "mesh"]
    for prefix in DOG_PREFIXES:
        for mesh_el in src_meshes:
            new = ET.SubElement(asset, "mesh")
            new.attrib.update({k: v for k, v in mesh_el.attrib.items() if k != "name"})
            new.set("name", prefix + (mesh_el.get("name") or ""))
            new.set("file", _mesh_file(mesh_el.get("file") or ""))

    # ---- worldbody：光照 / 地面 / 围栏 / 相机 / 两只狗 ----
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "light",
        {
            "name": "key_light",
            "directional": "true",
            "pos": _fmt3((cx + 2.0, cy - 2.0, 4.0)),
            "dir": "-0.35 0.35 -1",
            "diffuse": "0.75 0.75 0.75",
            "specular": "0.25 0.25 0.25",
            "castshadow": "true",
        },
    )
    ET.SubElement(
        world,
        "light",
        {
            "name": "fill_light",
            "directional": "true",
            "pos": _fmt3((cx - 2.0, cy + 2.0, 3.0)),
            "dir": "0.4 -0.3 -1",
            "diffuse": "0.30 0.32 0.36",
            "specular": "0.0 0.0 0.0",
            "castshadow": "false",
        },
    )
    floor_half = max(6.0, 0.5 * extent + 3.0)
    floor = ET.SubElement(world, "geom")
    _touch(
        floor,
        name="arena_floor",
        type="plane",
        size=(floor_half, floor_half, 0.1),
        pos=(cx, cy, 0.0),
        material="ground_mat",
        friction=(floor_mu, 0.01, 0.01),
        contype=WORLD_CONTYPE,
        conaffinity=WORLD_CONAFFINITY,
        group=0,
    )
    for wall in polygon_walls(arena.polygon, height=wall_height, thickness=wall_thickness):
        wall_el = ET.SubElement(world, "geom")
        _touch(
            wall_el,
            name=wall["name"],
            type="box",
            size=wall["size"],
            pos=wall["pos"],
            quat=wall["quat"],
            material="wall_mat",
            friction=(collision_mu, 0.01, 0.01),
            contype=WORLD_CONTYPE,
            conaffinity=WORLD_CONAFFINITY,
            group=0,
        )

    # 相机：俯瞰全景 + 顶视
    radius = max(1.5, 0.5 * extent + 1.2)
    world.append(
        _camera_xml(
            "arena_camera",
            (cx + radius * 0.85, cy - radius * 0.85, radius * 0.85),
            (cx, cy, 0.15),
            fovy=42.0,
        )
    )
    world.append(
        _camera_xml(
            "top_camera",
            (cx, cy, radius * 1.8),
            (cx, cy, 0.0),
            fovy=40.0,
        )
    )

    # 两只狗（保留官方 body 结构；默认出生位置写进 body pos，freejoint 初始 qpos 即此）
    for prefix, pose in zip(DOG_PREFIXES, home_poses):
        dog_body = _prefix_dog_subtree(src_torso, prefix, collision_mode)
        x, y, heading = float(pose[0]), float(pose[1]), float(pose[2])
        dog_body.set("pos", _fmt3((x, y, NOMINAL_BASE_HEIGHT)))
        dog_body.set(
            "quat",
            " ".join(
                f"{c:.9g}"
                for c in (math.cos(heading * 0.5), 0.0, 0.0, math.sin(heading * 0.5))
            ),
        )
        world.append(dog_body)

    # ---- contact：每只狗各自的 self-collision exclude 对 ----
    contact_el = ET.SubElement(root, "contact")
    for prefix in DOG_PREFIXES:
        for ex in _prefix_excludes(src_contact, prefix):
            contact_el.append(ex)

    # ---- actuator：两只狗各 12 个力矩电机 ----
    actuator_el = ET.SubElement(root, "actuator")
    for prefix in DOG_PREFIXES:
        for act in _prefix_actuators(src_actuator, prefix):
            actuator_el.append(act)

    # ---- sensor：两只狗各一套（IMU / 基座位姿等） ----
    sensor_el = ET.SubElement(root, "sensor")
    if src_sensor is not None:
        for prefix in DOG_PREFIXES:
            for sen in _prefix_sensors(src_sensor, prefix):
                sensor_el.append(sen)

    # ---- keyframe：home（两只狗站立），供渲染/查看器直接使用 ----
    key = ET.SubElement(root, "keyframe")
    home = ET.SubElement(key, "key", {"name": "home"})
    qpos: list[float] = []
    qvel: list[float] = []
    ctrl: list[float] = []
    for pose in home_poses:
        x, y, heading = float(pose[0]), float(pose[1]), float(pose[2])
        qpos.extend([x, y, NOMINAL_BASE_HEIGHT, math.cos(heading * 0.5), 0.0, 0.0,
                     math.sin(heading * 0.5)])
        for _leg in LEGS:
            qpos.extend(NOMINAL_JOINT_Q)
        qvel.extend([0.0] * 6)
    ctrl.extend([0.0] * (12 * 2))
    home.set("qpos", " ".join(f"{v:.9g}" for v in qpos))
    home.set("qvel", " ".join(f"{v:.9g}" for v in qvel))
    home.set("ctrl", " ".join(f"{v:.9g}" for v in ctrl))

    return ET.tostring(root, encoding="unicode")


def _patch_collision_default(default_el: ET.Element, *, friction: float) -> None:
    """修改官方 <default class="collision"> 里 geom 的摩擦系数。"""

    def _walk(el: ET.Element) -> None:
        for child in el:
            if child.tag == "default" and child.get("class") == "collision":
                for geom_el in child.findall("geom"):
                    geom_el.set("friction", f"{friction:g} 0.01 0.01")
            _walk(child)

    _walk(default_el)


# ---------------------------------------------------------------------------
# 编译 / 缓存 / 模型信息
# ---------------------------------------------------------------------------


def _scene_cache_key(
    arena: ArenaSpec,
    wall_height: float,
    wall_thickness: float,
    floor_mu: float,
    timestep: float,
    collision_mu: float,
    home_poses: Sequence[Sequence[float]] | None,
    collision_mode: str,
) -> tuple[Any, ...]:
    if home_poses is None:
        home_poses = DEFAULT_HOME_POSES
    return (
        arena.id,
        tuple((round(float(x), 9), round(float(y), 9)) for x, y in arena.polygon),
        float(wall_height),
        float(wall_thickness),
        float(floor_mu),
        float(timestep),
        float(collision_mu),
        tuple(tuple(float(c) for c in p) for p in home_poses),
        collision_mode,
    )


def build_two_dog_model(
    arena: ArenaSpec | None = None,
    *,
    wall_height: float = DEFAULT_WALL_HEIGHT,
    wall_thickness: float = DEFAULT_WALL_THICKNESS,
    floor_mu: float = DEFAULT_FLOOR_MU,
    timestep: float = DEFAULT_TIMESTEP,
    collision_mu: float = 0.9,
    home_poses: Sequence[Sequence[float]] | None = None,
    collision_mode: str = DEFAULT_COLLISION_MODE,
    use_cache: bool = True,
) -> Any:
    """构建"两只 Lite3 + 不规则围栏 + 地面/光照/相机"的 :class:`mujoco.MjModel`。

    同一个 (arena, 参数) 组合默认返回缓存模型（编译一次约 1~2 s）。
    """
    mj = require_mujoco()
    arena = _as_arena(arena)
    key = _scene_cache_key(arena, wall_height, wall_thickness, floor_mu, timestep,
                           collision_mu, home_poses, collision_mode)
    if use_cache and key in _model_cache:
        return _model_cache[key]
    xml = build_scene_xml(
        arena,
        wall_height=wall_height,
        wall_thickness=wall_thickness,
        floor_mu=floor_mu,
        timestep=timestep,
        collision_mu=collision_mu,
        home_poses=home_poses,
        collision_mode=collision_mode,
    )
    with _chdir(ASSET_DIR):
        model = mj.MjModel.from_xml_string(xml)
    model.opt.timestep = float(timestep)
    if use_cache:
        _model_cache[key] = model
    return model


def clear_scene_cache() -> None:
    _model_cache.clear()


# ---------------------------------------------------------------------------
# 模型结构映射（backend / 测试共用）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DogModelMap:
    """一只狗在合成模型里的 id / 地址映射。"""

    prefix: str
    body_id: int
    free_qpos_addr: int
    free_dof_addr: int
    joint_qpos_addr: tuple[int, ...]     # 12 关节，顺序 FL/FR/HL/HR × HipX/HipY/Knee
    joint_dof_addr: tuple[int, ...]
    actuator_ids: tuple[int, ...]
    foot_geom_ids: tuple[int, ...]
    collision_geom_ids: tuple[int, ...]


def _jid(model: Any, objtype: int, name: str) -> int:
    jid = mujoco.mj_name2id(model, objtype, name)
    if jid < 0:
        raise RuntimeError(f"模型中找不到 {name!r}")
    return int(jid)


def dog_model_maps(model: Any) -> tuple[DogModelMap, DogModelMap]:
    """提取两只狗的关键 id / qpos / qvel / actuator 地址。"""
    require_mujoco()
    maps: list[DogModelMap] = []
    for prefix in DOG_PREFIXES:
        body_id = _jid(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}TORSO")
        fj_id = _jid(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}floating_base")
        qpos_adr = int(model.jnt_qposadr[fj_id])
        dof_adr = int(model.jnt_dofadr[fj_id])
        jq: list[int] = []
        jd: list[int] = []
        act: list[int] = []
        for leg in LEGS:
            for kind in JOINT_KINDS:
                jid = _jid(model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{leg}_{kind}_joint")
                jq.append(int(model.jnt_qposadr[jid]))
                jd.append(int(model.jnt_dofadr[jid]))
                act.append(
                    _jid(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{leg}_{kind}_joint_ctrl")
                )
        feet = [
            _jid(model, mujoco.mjtObj.mjOBJ_GEOM, f"{prefix}{leg}_FOOT_collision")
            for leg in LEGS
        ]
        collision = [
            g for g in range(model.ngeom)
            if (model.geom(g).name or "").startswith(prefix)
            and (model.geom(g).name or "").endswith("_collision")
        ]
        maps.append(
            DogModelMap(
                prefix=prefix,
                body_id=body_id,
                free_qpos_addr=qpos_adr,
                free_dof_addr=dof_adr,
                joint_qpos_addr=tuple(jq),
                joint_dof_addr=tuple(jd),
                actuator_ids=tuple(act),
                foot_geom_ids=tuple(feet),
                collision_geom_ids=tuple(collision),
            )
        )
    return maps[0], maps[1]


def model_info(model: Any) -> dict[str, Any]:
    """模型摘要（用于标定 JSON / 文档 / 测试断言）。"""
    return {
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "njnt": int(model.njnt),
        "nsensor": int(model.nsensor),
        "nkey": int(model.nkey),
        "mass_kg": round(float(model.body_mass.sum()), 4),
        "timestep": float(model.opt.timestep),
    }


def scene_summary(arena: ArenaSpec | None = None, **kwargs: Any) -> dict[str, Any]:
    """构建并返回模型摘要 + 双狗结构校验信息（不保留模型引用）。"""
    arena = _as_arena(arena)
    model = build_two_dog_model(arena, **kwargs)
    a, b = dog_model_maps(model)
    return {
        "arena": {"id": arena.id, "polygon": list(arena.polygon), "area": round(arena.area, 4)},
        "model": model_info(model),
        "dogs": {
            a.prefix: {"body_id": a.body_id, "free_qpos_addr": a.free_qpos_addr,
                      "n_actuators": len(a.actuator_ids), "n_joints": len(a.joint_qpos_addr),
                      "n_collision_geoms": len(a.collision_geom_ids)},
            b.prefix: {"body_id": b.body_id, "free_qpos_addr": b.free_qpos_addr,
                      "n_actuators": len(b.actuator_ids), "n_joints": len(b.joint_qpos_addr),
                      "n_collision_geoms": len(b.collision_geom_ids)},
        },
    }

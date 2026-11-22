"""场地库：预设不规则场地、几何校验、用户场地读写（DESIGN §11.5.3）。

约定
----
- 场地是 **CCW 简单多边形**，首尾不重复，坐标以场地质心为原点（单位 m，尺度 3~5 m）。
- 预设场地在代码中定义（``ARENA_PRESETS``），同时在 ``data/arenas/*.json`` 保存一份
  可读副本；:func:`list_arenas` 会合并"代码预设 + 用户自定义 JSON"，并按 id 去重
  （预设文件不会重复出现）。
- 用户场地 id 统一以 ``user_`` 开头；:func:`save_arena` 会为无前缀的场地自动生成
  ``user_<hash8>``。
- 找不到场地 :func:`get_arena` 抛 ``KeyError``（CLI/Web 依赖该行为）。

几何实现见 :mod:`lite3_arena.core.geometry`。
"""
from __future__ import annotations

import json
import logging
import math
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence

from lite3_arena import ARENA_DIR
from lite3_arena.core import geometry
from lite3_arena.core.types import ArenaSpec

__all__ = [
    "ARENA_PRESETS",
    "PRESET_IDS",
    "list_arenas",
    "get_arena",
    "save_arena",
    "delete_arena",
    "default_arena_pool",
    "make_arena",
    "validate_polygon",
    "arena_from_dict",
    "write_preset_files",
    "arena_dir",
]

logger = logging.getLogger(__name__)

Point = tuple[float, float]


def arena_dir() -> Path:
    """场地 JSON 目录（``data/arenas/``），不存在时创建。"""
    ARENA_DIR.mkdir(parents=True, exist_ok=True)
    return ARENA_DIR


# ---------------------------------------------------------------------------
# 形状构造
# ---------------------------------------------------------------------------


def _regular_polygon(n: int, radius: float, rotation: float = 0.0) -> list[Point]:
    """正 n 边形（外接圆半径 radius，可旋转）。"""
    return [
        (radius * math.cos(rotation + 2.0 * math.pi * i / n),
         radius * math.sin(rotation + 2.0 * math.pi * i / n))
        for i in range(n)
    ]


def _rect(width: float, height: float) -> list[Point]:
    hw, hh = 0.5 * width, 0.5 * height
    return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]


def _center(poly: Iterable[Sequence[float]]) -> list[Point]:
    """按多边形面积质心平移到原点，并四舍五入到 1e-6（保证 JSON 稳定可读）。"""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    cx, cy = geometry.polygon_centroid(pts)
    return [(round(x - cx, 6), round(y - cy, 6)) for x, y in pts]


def _make_arena(arena_id: str, name: str, polygon: Iterable[Sequence[float]],
                description: str, tags: tuple[str, ...],
                spawns: tuple[Point, Point] | None = None) -> ArenaSpec:
    """构造并校验预设场地（自动质心归零；异常说明是哪块场地）。"""
    poly = _center(polygon)
    if not geometry.is_simple_polygon(poly):
        raise ValueError(f"预设场地 {arena_id!r} 不是简单多边形: {poly}")
    return ArenaSpec(
        id=arena_id,
        name=name,
        polygon=tuple(poly),
        description=description,
        tags=("preset",) + tuple(tags),
        spawns=((spawns[0][0], spawns[0][1]), (spawns[1][0], spawns[1][1]))
        if spawns is not None else None,
    )


#: 预设场地统一目标面积：直径 5 m 圆的面积（π×2.5²）
_TARGET_AREA = math.pi * 2.5 ** 2
#: L 形缺角边长（使外接 5×5 方的面积≈_TARGET_AREA）
_L_NOTCH = 5.0 - math.sqrt(25.0 - _TARGET_AREA)


def _fit_area(poly, target=_TARGET_AREA):
    """按面积等比缩放多边形（绕原点），让所有预设场地的"大小"≈直径 5 m 圆。"""
    pts = [(float(p[0]), float(p[1])) for p in poly]
    area = abs(geometry.polygon_area(pts))
    if area <= 1e-12:
        raise ValueError(f"场地面积过小，无法缩放: {pts}")
    factor = math.sqrt(float(target) / area)
    return [(x * factor, y * factor) for x, y in pts]


def _hourglass_polygon(corridor_width, center_half_height):
    """沙漏形：上下两片 5 m 宽区域 + 中间窄通道（面积由调用方再归一化）。"""
    w = float(corridor_width)
    c = float(center_half_height)
    h = (_TARGET_AREA - 2.0 * w * c) / 10.0 + c
    return [
        (-2.5, -h), (2.5, -h), (2.5, -c), (w / 2.0, -c),
        (w / 2.0, c), (2.5, c), (2.5, h), (-2.5, h),
        (-2.5, c), (-w / 2.0, c), (-w / 2.0, -c), (-2.5, -c),
    ]


def _star_polygon(outer_r, inner_r, points):
    """正 n 角星（外/内半径交替）；面积由调用方归一化。"""
    out = []
    for i in range(points * 2):
        r = outer_r if i % 2 == 0 else inner_r
        a = math.pi / 2.0 + i * math.pi / points
        out.append((r * math.cos(a), r * math.sin(a)))
    return out


def _build_presets():
    """构造 10 个预设场地：面积统一≈直径 5 m 圆的面积（π×2.5²≈19.63 m²）。

    这样"不管什么形状，场地大小一致"，便于把"形状差异"和"场地面积差异"分开比较：
    面积相等时，策略在边界附近的平均距离/机动需求相当；不同形状只改变几何结构。
    """
    presets = [
        _make_arena(
            "square_3m", "正方形（≈5 m 圆）",
            _fit_area(_rect(1.0, 1.0)),
            "正方形（4.43 m×4.43 m，面积≈19.63 m²）：四角均匀，基础对抗场地。",
            ("convex", "size_5m", "regular"),
        ),
        _make_arena(
            "square_4m", "正六边形（≈5 m 圆）",
            _fit_area(_regular_polygon(6, 1.0)),
            "正六边形（外接直径≈5.5 m，面积≈19.63 m²）：六个方向到边界的对抗相似，"
            "没有正方形那样明显的四角；历史 id 保留为 square_4m。",
            ("convex", "size_5m", "regular"),
        ),
        _make_arena(
            "rect_5x3", "长方形（≈5 m 圆）",
            _fit_area(_rect(5.0, 3.0)),
            "长方形（5.72 m×3.43 m，面积≈19.63 m²）：横向空间大，适合侧向压迫与绕后。",
            ("convex", "size_5m", "rect"),
        ),
        _make_arena(
            "circle_4m", "圆形（直径 5 m）",
            _fit_area(_regular_polygon(32, 1.0)),
            "圆形（32 边近似，直径≈5.02 m，面积≈19.63 m²）：任意方向到边界距离均匀，无角落优势。",
            ("convex", "size_5m", "round"),
        ),
        _make_arena(
            "octagon_5m", "八边形（≈5 m 圆）",
            _fit_area(_regular_polygon(8, 1.0, rotation=math.pi / 8.0)),
            "正八边形（外接直径≈4.87 m，面积≈19.63 m²）：兼顾圆形均匀性与多边形切角博弈。",
            ("convex", "size_5m", "regular"),
        ),
        _make_arena(
            "lshape", "L 形（≈5 m 圆）",
            _fit_area([
                (-2.5, -2.5), (2.5, -2.5), (2.5, -2.5 + _L_NOTCH),
                (-2.5 + _L_NOTCH, -2.5 + _L_NOTCH), (-2.5 + _L_NOTCH, 2.5), (-2.5, 2.5),
            ]),
            "L 形凹场地（外接 5×5 m，面积≈19.63 m²）：直角走廊形成'死胡同'，可把对手逼入死角。",
            ("irregular", "size_5m", "concave"),
        ),
        _make_arena(
            "hourglass", "沙漏（≈5 m 圆）",
            _fit_area(_hourglass_polygon(1.5, 1.0)),
            "沙漏形（外接 5.0×5.3 m，面积≈19.63 m²）：中间 1.5 m 宽通道连接上下空间，卡口碰撞风险高。",
            ("irregular", "size_5m", "concave", "corridor"),
        ),
        _make_arena(
            "dumbbell", "哑铃（≈5 m 圆）",
            _fit_area([
                (-2.6, -2.4), (-0.7, -2.4), (-0.7, -0.7), (0.7, -0.7),
                (0.7, -2.4), (2.6, -2.4), (2.6, 2.4), (0.7, 2.4),
                (0.7, 0.7), (-0.7, 0.7), (-0.7, 2.4), (-2.6, 2.4),
            ]),
            "哑铃形（外接 5.1×4.7 m，面积≈19.63 m²）：左右两个房间由 1.38 m 宽走廊连接，"
            "适合测试分段控制与封路。",
            ("irregular", "size_5m", "concave", "corridor"),
        ),
        _make_arena(
            "star6", "六角星（≈5 m 圆）",
            _fit_area(_star_polygon(2.8, 2.2, 6)),
            "六角星（外接≈5.8 m，面积≈19.63 m²）：6 个尖角与外凹谷，贴边容易被'借力'推出。",
            ("irregular", "size_5m", "star", "concave"),
        ),
        _make_arena(
            "polygon6_irregular", "不规则六边形（≈5 m 圆）",
            _fit_area([
                (-2.2, -1.2), (0.3, -1.8), (2.4, -0.6),
                (1.8, 1.4), (-0.6, 1.9), (-2.4, 0.5),
            ]),
            "不规则六边形（外接≈6.0 m，面积≈19.63 m²）：边长与角度都不均匀，模拟真实'画出来'的比赛场地。",
            ("irregular", "size_5m"),
        ),
    ]
    return tuple(presets)


#: 全部预设场地（顺序固定，供 UI 展示；默认场地池即此列表）
ARENA_PRESETS: list[ArenaSpec] = list(_build_presets())

#: 预设 id 集合（用于区分用户场地）
PRESET_IDS: frozenset[str] = frozenset(a.id for a in ARENA_PRESETS)
_PRESET_BY_ID: dict[str, ArenaSpec] = {a.id: a for a in ARENA_PRESETS}


# ---------------------------------------------------------------------------
# 用户场地读写
# ---------------------------------------------------------------------------


def validate_polygon(polygon: Iterable[Sequence[float]]) -> list[Point]:
    """校验并返回清理后的 CCW 顶点列表；非法时抛 ``ValueError``。"""
    pts = geometry.ensure_ccw(polygon)
    if len(pts) < 3:
        raise ValueError("场地至少需要 3 个顶点")
    if not geometry.is_simple_polygon(pts):
        raise ValueError("场地必须是不自交的简单多边形（请检查交叉/重复/退化边）")
    if geometry.polygon_area(pts) < 1e-6:
        raise ValueError("场地面积过小（< 1e-6 m²）")
    return pts


def _custom_arena_id(polygon: Sequence[Sequence[float]], name: str) -> str:
    """由顶点/名称生成稳定的 ``user_<hash8>`` id。"""
    payload = "|".join(f"{float(p[0]):.6f},{float(p[1]):.6f}" for p in polygon)
    crc = zlib.crc32((payload + "|" + name).encode("utf-8"))
    return f"user_{crc:08x}"


def make_arena(name: str, polygon: Iterable[Sequence[float]], description: str = "",
               tags: Sequence[str] = ("custom",)) -> ArenaSpec:
    """从任意多边形创建用户场地（自动生成 user_ id；非法多边形抛 ValueError）。"""
    pts = validate_polygon(polygon)
    clean_name = (name or "").strip() or "自定义场地"
    return ArenaSpec(
        id=_custom_arena_id(pts, clean_name),
        name=clean_name,
        polygon=tuple(pts),
        description=description,
        tags=tuple(tags),
    )


def arena_from_dict(data: dict[str, Any]) -> ArenaSpec:
    """从字典还原场地（做简单性校验）。"""
    spec = ArenaSpec.from_dict(data)
    validate_polygon(spec.polygon)
    return spec


def _user_arena_files() -> list[Path]:
    """data/arenas 下所有 JSON 文件（按文件名排序，跳过无法解析的文件）。"""
    directory = arena_dir()
    return sorted(p for p in directory.glob("*.json") if p.is_file())


def _load_user_arenas(include_presets: bool = False) -> list[ArenaSpec]:
    """读取 data/arenas/*.json 中非预设场地；坏文件记 warning 并跳过。"""
    out: list[ArenaSpec] = []
    for path in _user_arena_files():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            spec = arena_from_dict(data)
        except Exception as exc:  # pragma: no cover - 用户文件损坏时容错
            logger.warning("跳过无法解析的场地文件 %s: %s", path.name, exc)
            continue
        if not include_presets and spec.id in PRESET_IDS:
            continue
        out.append(spec)
    return out


def list_arenas() -> list[ArenaSpec]:
    """全部场地：预设在前 + 用户自定义（按 id 排序）在后。"""
    return list(ARENA_PRESETS) + _load_user_arenas()


def get_arena(arena_id: str) -> ArenaSpec:
    """按 id 获取场地；找不到抛 ``KeyError``。"""
    if arena_id in _PRESET_BY_ID:
        return _PRESET_BY_ID[arena_id]
    for spec in _load_user_arenas():
        if spec.id == arena_id:
            return spec
    avail = ", ".join(sorted(PRESET_IDS))
    raise KeyError(f"未知场地 id: {arena_id!r}；预设场地：{avail}")


def _arena_path(arena_id: str) -> Path:
    return arena_dir() / f"{arena_id}.json"


def save_arena(arena: ArenaSpec) -> ArenaSpec:
    """保存用户场地到 ``data/arenas/<id>.json``，返回实际写入的 ArenaSpec。

    - 非 ``user_`` 前缀的场地会自动分配 ``user_<hash8>`` id；
    - 已存在的 ``user_`` 场地允许覆盖（编辑器"保存"语义）；
    - 预设 id 不允许覆盖（会另生成 user_ id）。
    """
    pts = validate_polygon(arena.polygon)
    arena_id = arena.id
    if not arena_id.startswith("user_") or arena_id in PRESET_IDS:
        arena_id = _custom_arena_id(pts, arena.name)
    saved = ArenaSpec(
        id=arena_id,
        name=arena.name or "自定义场地",
        polygon=tuple(pts),
        description=arena.description,
        tags=arena.tags,
        spawns=arena.spawns,
    )
    path = _arena_path(arena_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(saved.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("已保存场地 %s -> %s", saved.id, path)
    return saved


def delete_arena(arena_id: str) -> None:
    """删除用户场地；仅允许 ``user_`` 前缀，否则抛 ValueError。"""
    if not arena_id.startswith("user_"):
        raise ValueError(f"仅允许删除 user_ 前缀的自定义场地，收到 {arena_id!r}")
    if arena_id in PRESET_IDS:
        raise ValueError(f"不允许删除预设场地 {arena_id!r}")
    path = _arena_path(arena_id)
    if not path.exists():
        raise KeyError(f"场地不存在: {arena_id!r}")
    path.unlink()
    logger.info("已删除场地 %s", arena_id)


def default_arena_pool() -> list[ArenaSpec]:
    """默认场地池（锦标赛在 ``arena_ids`` 为空时轮换使用）。"""
    return list(ARENA_PRESETS)


# ---------------------------------------------------------------------------
# 预设文件同步（把代码预设写回 data/arenas/*.json，供人工查看/编辑）
# ---------------------------------------------------------------------------


def write_preset_files(overwrite: bool = True) -> list[Path]:
    """把代码中的预设场地写为 ``data/arenas/<id>.json`` 副本，返回写入路径列表。

    预设在代码中是唯一真相源；JSON 文件只是可读副本（便于人工检查/复制改造成
    用户场地）。:func:`list_arenas` 按 id 去重，因此不会重复展示。
    """
    directory = arena_dir()
    written: list[Path] = []
    for spec in ARENA_PRESETS:
        path = directory / f"{spec.id}.json"
        if path.exists() and not overwrite:
            continue
        path.write_text(
            json.dumps(spec.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    return written

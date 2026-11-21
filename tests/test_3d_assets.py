# -*- coding: utf-8 -*-
"""Web 3D 资产与骨架数学自检。

覆盖：
- ``lite3_arena/web/static/models/lite3/model.json`` 结构与资产完整性
- 官方 STL 网格文件尺寸/三角形数
- 纯 JS FK/IK/STL 实现与 MuJoCo 参考的数值对拍（通过 ``scripts/check_web3d.mjs``，需 node）
- model.json 是否与官方 MJCF 保持一致（防止以后改模型忘记重新导出）

运行：``.venv/Scripts/python.exe -m pytest tests/test_3d_assets.py -q``
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "lite3_arena" / "web" / "static"
MODEL_DIR = STATIC / "models" / "lite3"
MODEL_PATH = MODEL_DIR / "model.json"
THREE_PATH = STATIC / "js" / "lib" / "three.module.js"
FK_PATH = STATIC / "js" / "fk.js"
STL_PATH = STATIC / "js" / "stl.js"
CHECK_MJS = ROOT / "scripts" / "check_web3d.mjs"
EXPORTER = ROOT / "scripts" / "export_web_model.py"
MJCF = ROOT / "assets" / "lite3_mjcf" / "Lite3.xml"

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="3D 资产尚未生成")


def _load_model() -> dict:
    return json.loads(MODEL_PATH.read_text(encoding="utf-8"))


def test_static_assets_exist() -> None:
    assert THREE_PATH.exists() and THREE_PATH.stat().st_size > 300_000
    assert "MIT" in (STATIC / "js" / "lib" / "THREE_LICENSE.txt").read_text(encoding="utf-8")
    assert FK_PATH.exists() and STL_PATH.exists()
    for name in ("model.json", "meshes/torso.stl", "meshes/hip.stl",
                 "meshes/thigh.stl", "meshes/shank.stl"):
        path = MODEL_DIR / name
        assert path.exists(), name
        assert path.stat().st_size > 100


def test_model_json_schema() -> None:
    model = _load_model()
    assert model["schema"] == "lite3arena.web3d.model.v1"
    assert model["units"] == "m"
    assert len(model["joint_order"]) == 12
    assert model["joint_order"] == [
        "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
        "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
        "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
        "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint",
    ]
    assert [leg["id"] for leg in model["legs"]] == ["FL", "FR", "HL", "HR"]
    assert 0.25 < model["stand_height_m"] < 0.45
    assert len(model["default_q"]) == 12
    for leg in model["legs"]:
        for link in ("hip", "thigh", "shank"):
            node = leg[link]
            assert len(node["pos"]) == 3
            assert len(node["axis"]) == 3
            assert len(node["quat"]) == 4
            assert len(node["range"]) == 2
            assert node["meshes"], f"{leg['id']}.{link} 缺网格"
        assert leg["foot"]["radius"] > 0
    # reference checks 至少 3 组、每组覆盖 17 个 body
    assert len(model["reference_checks"]) >= 3
    for ref in model["reference_checks"]:
        assert len(ref["q"]) == 12
        assert len(ref["bodies"]) == 17  # TORSO + 4 leg × 4 body
        assert "TORSO" in ref["bodies"]


def test_stl_files_match_manifest() -> None:
    model = _load_model()
    for info in model["meshes"].values():
        path = MODEL_DIR / info["file"]
        data = path.read_bytes()
        assert len(data) == info["bytes"]
        tri = struct.unpack("<I", data[80:84])[0]
        assert tri == info["triangles"]
        assert len(data) == 84 + tri * 50


def test_model_matches_official_mjcf() -> None:
    """model.json 必须等于从官方 MJCF 重新解析的结果（防资产过期）。"""
    spec = importlib.util.spec_from_file_location("export_web_model", EXPORTER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parsed = module.parse_mjcf(MJCF)
    model = _load_model()
    assert model["joint_order"] == parsed["joint_order"]
    for got, want in zip(model["legs"], parsed["legs"]):
        assert got["id"] == want["id"]
        for link in ("hip", "thigh", "shank"):
            assert pytest.approx(got[link]["pos"]) == want[link]["pos"]
            assert pytest.approx(got[link]["axis"]) == want[link]["axis"]
            assert pytest.approx(got[link]["range"]) == want[link]["range"]
        assert pytest.approx(got["foot"]["pos"]) == want["foot"]["pos"]
    # 站立高度：只有装了 mujoco 才能复算
    pytest.importorskip("mujoco")
    stand = module.compute_stand_height(MJCF, parsed["joint_order"], model["default_q"])
    assert abs(stand - model["stand_height_m"]) < 1e-6


@pytest.mark.skipif(shutil.which("node") is None, reason="需要 Node.js")
def test_node_fk_ik_stl_against_mujoco_reference() -> None:
    proc = subprocess.run(
        ["node", str(CHECK_MJS), "--json"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0, out[-3000:]
    assert "FAIL" not in out, out[-3000:]
    summary = json.loads((ROOT / "results" / "_accept" / "web3d_check.json").read_text(encoding="utf-8"))
    assert summary["failed"] == 0
    names = {c["name"] for c in summary["checks"]}
    assert "FK 与 MuJoCo 参考一致（<1e-5 m）" in names
    assert any("IK 收敛" in n for n in names)


def test_no_cdn_in_new_3d_modules() -> None:
    """前端 3D 模块必须离线可用（不允许 CDN 引用）。"""
    for path in (FK_PATH, STL_PATH, STATIC / "js" / "lib" / "three.module.js"):
        text = path.read_text(encoding="utf-8", errors="replace")
        for bad in ("cdn.jsdelivr", "unpkg.com", "cdnjs.cloudflare", "https://threejs.org"):
            assert bad not in text, f"{path.name} 含外链 {bad}"
    assert "import * as THREE" not in FK_PATH.read_text(encoding="utf-8")
    assert "three.module" not in FK_PATH.read_text(encoding="utf-8")

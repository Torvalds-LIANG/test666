#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从官方 Lite3 MJCF/STL 导出 Web 3D 资产。

产物：
    lite3_arena/web/static/models/lite3/model.json      # 骨架/关节/网格映射/参考 FK 检查
    lite3_arena/web/static/models/lite3/meshes/*.stl    # 官方 STL 网格（二进制，原样复制）

做三件事：
1. 解析 ``assets/lite3_mjcf/Lite3.xml`` 的 body/joint/geom/asset，得到 4 条腿的链式结构与
   mesh 映射（含 FR/HR 大腿的 ``scale="1 -1 1"`` 镜像）；
2. 用 MuJoCo 加载同一模型，对若干组关节角做前向运动学，得到各 body 的世界坐标作为
   **参考检查**（写进 model.json 的 reference_checks，供前端/CI 校验 FK 实现）；
3. 用同一套公式（纯 Python，与前端 ``static/js/fk.js`` 完全同构）复算并断言误差 < 1e-5。

用法::

    .venv/Scripts/python.exe scripts/export_web_model.py [--check]

``--check`` 只校验不写文件。
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MJCF = ROOT / "assets" / "lite3_mjcf" / "Lite3.xml"
OUT_DIR = ROOT / "lite3_arena" / "web" / "static" / "models" / "lite3"
LEG_IDS = ("FL", "FR", "HL", "HR")
DEFAULT_Q_LEG = (0.0, -0.8, 1.4)  # Game1 已验证站立姿态：HipX/HipY/Knee


# ---------------------------------------------------------------------------
# 四元数小工具（约定 [w, x, y, z]，与 MuJoCo 一致）
# ---------------------------------------------------------------------------


def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def q_axis_angle(axis, angle):
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    ax, ay, az = ax / n, ay / n, az / n
    s = math.sin(angle * 0.5)
    return (math.cos(angle * 0.5), ax * s, ay * s, az * s)


def q_yaw(yaw):
    return (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))


def q_rotate(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    # q * [0,v] * conj(q)
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (
        vx + w * tx + (y * tz - z * ty),
        vy + w * ty + (z * tx - x * tz),
        vz + w * tz + (x * ty - y * tx),
    )


def q_normalize(q):
    n = math.sqrt(sum(c * c for c in q))
    return tuple(c / n for c in q) if n > 0 else (1.0, 0.0, 0.0, 0.0)


def vec_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


# ---------------------------------------------------------------------------
# MJCF 解析
# ---------------------------------------------------------------------------


def _floats(text: str, n: int, default):
    if text is None:
        return tuple(default)
    vals = [float(x) for x in text.split()]
    if len(vals) != n:
        raise ValueError(f"期望 {n} 个数，得到 {vals!r}")
    return tuple(vals)


def _visual_geoms(body) -> list:
    return [geom for geom in body.findall("geom") if geom.get("class") == "visual"]


def parse_mjcf(path: Path) -> dict:
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag != "mujoco":
        raise ValueError("不是 MuJoCo XML")

    # asset: mesh name -> (file, scale)
    assets: dict[str, tuple[str, tuple[float, float, float]]] = {}
    for mesh in root.findall("./asset/mesh"):
        name = mesh.get("name", "")
        file = mesh.get("file", "")
        scale = _floats(mesh.get("scale"), 3, (1.0, 1.0, 1.0))
        assets[name] = (file, scale)

    torso = None
    for body in root.findall("./worldbody/body"):
        if body.get("name") == "TORSO":
            torso = body
            break
    if torso is None:
        raise ValueError("找不到 TORSO body")

    # TORSO 网格
    torso_meshes = []
    for geom in _visual_geoms(torso):
        if geom.get("type") == "mesh":
            torso_meshes.append(geom.get("mesh"))
    if not torso_meshes:
        raise ValueError("TORSO 没有 visual mesh")

    legs = []
    joint_order: list[str] = []
    for leg_id in LEG_IDS:
        hip = None
        for body in torso.findall("body"):
            if body.get("name") == f"{leg_id}_HIP":
                hip = body
                break
        if hip is None:
            raise ValueError(f"找不到 {leg_id}_HIP")
        thigh = hip.find("body")
        shank = thigh.find("body") if thigh is not None else None
        foot = shank.find("body") if shank is not None else None
        if thigh is None or shank is None or foot is None:
            raise ValueError(f"{leg_id} 腿链不完整")

        def joint_of(body):
            j = body.find("joint")
            if j is None:
                raise ValueError(f"{body.get('name')} 没有 joint")
            return {
                "name": j.get("name", ""),
                "axis": _floats(j.get("axis"), 3, (0.0, 0.0, 1.0)),
                "range": _floats(j.get("range"), 2, (-math.pi, math.pi)),
                "ref": float(j.get("ref", "0") or 0.0),
            }

        def body_of(body):
            return {
                "body": body.get("name", ""),
                "pos": _floats(body.get("pos"), 3, (0.0, 0.0, 0.0)),
                "quat": q_normalize(_floats(body.get("quat"), 4, (1.0, 0.0, 0.0, 0.0))),
            }

        def mesh_of(body, kind):
            meshes = []
            for geom in _visual_geoms(body):
                if geom.get("type") == "mesh":
                    mname = geom.get("mesh", "")
                    file, scale = assets.get(mname, ("", (1.0, 1.0, 1.0)))
                    meshes.append({
                        "mesh": mname,
                        "file": Path(file).name,
                        "scale": list(scale),
                        "geom_pos": _floats(geom.get("pos"), 3, (0.0, 0.0, 0.0)),
                        "geom_quat": q_normalize(_floats(geom.get("quat"), 4, (1.0, 0.0, 0.0, 0.0))),
                    })
            return meshes

        hip_info = {**body_of(hip), **joint_of(hip), "meshes": mesh_of(hip, "hip"),
                    "inertial": _inertial(hip)}
        thigh_info = {**body_of(thigh), **joint_of(thigh), "meshes": mesh_of(thigh, "thigh"),
                      "inertial": _inertial(thigh)}
        shank_info = {**body_of(shank), **joint_of(shank), "meshes": mesh_of(shank, "shank"),
                      "inertial": _inertial(shank)}
        foot_info = {**body_of(foot),
                     "radius": _foot_radius(foot),
                     "inertial": _inertial(foot)}
        joint_order.extend([hip_info["name"], thigh_info["name"], shank_info["name"]])
        legs.append({
            "id": leg_id,
            "hip": hip_info,
            "thigh": thigh_info,
            "shank": shank_info,
            "foot": foot_info,
        })

    # mesh 去重（同一文件 + 同一 scale）
    mesh_table: dict[str, dict] = {}
    for entry in [{"file": Path(f).name, "scale": list(s)} for f, s in assets.values()]:
        key = entry["file"]
        mesh_table.setdefault(key, entry)

    return {
        "torso": {
            "body": "TORSO",
            "pos": _floats(torso.get("pos"), 3, (0.0, 0.0, 1.0)),
            "quat": q_normalize(_floats(torso.get("quat"), 4, (1.0, 0.0, 0.0, 0.0))),
            "meshes": [{"mesh": m, "file": Path(assets[m][0]).name,
                        "scale": list(assets[m][1])} for m in torso_meshes],
            "site": "TORSO_site",
        },
        "legs": legs,
        "joint_order": joint_order,
        "mesh_files": sorted({v["file"] for v in mesh_table.values()}),
    }


def _inertial(body) -> dict:
    inertial = body.find("inertial")
    if inertial is None:
        return {}
    return {
        "mass": float(inertial.get("mass", "0") or 0.0),
        "pos": _floats(inertial.get("pos"), 3, (0.0, 0.0, 0.0)),
        "diaginertia": _floats(inertial.get("diaginertia"), 3, (0.0, 0.0, 0.0)),
    }


def _foot_radius(foot) -> float:
    for geom in _visual_geoms(foot):
        if geom.get("type") == "sphere":
            return float(geom.get("size", "0.022").split()[0])
    return 0.022


# ---------------------------------------------------------------------------
# 纯 Python FK（与 static/js/fk.js 同构）
# ---------------------------------------------------------------------------


def compute_skeleton(model: dict, q: list[float], yaw: float = 0.0,
                     root=(0.0, 0.0, 0.33)) -> dict:
    """返回 {body_name: {"pos":[x,y,z], "quat":[w,x,y,z]}}（世界系）。

    公式（与 MuJoCo 一致，body quat 全为单位四元数）：
        R_child = R_parent · R_body_quat · R_axis(q)
        p_child = p_parent + R_parent · p_body(相对父 body)
    """
    r_root = q_yaw(yaw)
    p_root = tuple(float(v) for v in root)
    out = {"TORSO": {"pos": list(p_root), "quat": list(r_root)}}
    for leg in model["legs"]:
        idx = {"FL": 0, "FR": 1, "HL": 2, "HR": 3}[leg["id"]] * 3
        r_parent, p_parent = r_root, p_root
        chain = (("hip", idx), ("thigh", idx + 1), ("shank", idx + 2))
        for link_name, qi in chain:
            link = leg[link_name]
            p = vec_add(p_parent, q_rotate(r_parent, link["pos"]))
            r = q_mul(q_mul(r_parent, link["quat"]), q_axis_angle(link["axis"], q[qi]))
            r = q_normalize(r)
            out[link["body"]] = {"pos": list(p), "quat": list(r)}
            r_parent, p_parent = r, p
        foot = leg["foot"]
        p_foot = vec_add(p_parent, q_rotate(r_parent, foot["pos"]))
        r_foot = q_mul(r_parent, foot["quat"])
        out[foot["body"]] = {"pos": list(p_foot), "quat": list(r_foot)}
    return out


# ---------------------------------------------------------------------------
# MuJoCo 参考
# ---------------------------------------------------------------------------


def mujoco_reference(model_path: Path, joint_order: list[str], samples: list[dict]) -> list[dict]:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(m)
    body_names = ["TORSO"]
    for leg in LEG_IDS:
        body_names += [f"{leg}_HIP", f"{leg}_THIGH", f"{leg}_SHANK", f"{leg}_FOOT"]
    out = []
    for sample in samples:
        mujoco.mj_resetData(m, d)
        yaw = float(sample["yaw"])
        # freejoint: [x, y, z, qw, qx, qy, qz]
        d.qpos[0:3] = sample["root"]
        d.qpos[3] = math.cos(yaw * 0.5)
        d.qpos[4] = 0.0
        d.qpos[5] = 0.0
        d.qpos[6] = math.sin(yaw * 0.5)
        for jname, qval in zip(joint_order, sample["q"]):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise RuntimeError(f"MuJoCo 模型中找不到关节 {jname}")
            d.qpos[m.jnt_qposadr[jid]] = float(qval)
        mujoco.mj_forward(m, d)
        bodies = {}
        quats = {}
        for name in body_names:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                raise RuntimeError(f"MuJoCo 模型中找不到 body {name}")
            bodies[name] = [round(float(v), 8) for v in d.xpos[bid]]
            quats[name] = [round(float(v), 8) for v in d.xquat[bid]]
        out.append({**sample, "bodies": bodies, "quats": quats})
    return out


def compute_stand_height(model_path: Path, joint_order: list[str],
                         default_q: list[float]) -> float:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(model_path))
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = (0.0, 0.0, 0.30)
    d.qpos[3] = 1.0
    d.qpos[4:7] = 0.0
    for jname, qval in zip(joint_order, default_q):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        d.qpos[m.jnt_qposadr[jid]] = float(qval)
    mujoco.mj_forward(m, d)
    zmin = min(
        float(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_FOOT")][2])
        for leg in LEG_IDS
    )
    radius = 0.022
    # 让最低的足底球刚好接触地面 z=0
    return round(0.30 + radius - zmin, 6)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def build_assets(check_only: bool = False) -> dict:
    parsed = parse_mjcf(MJCF)
    joint_order = parsed["joint_order"]
    default_q = [DEFAULT_Q_LEG[0], DEFAULT_Q_LEG[1], DEFAULT_Q_LEG[2]] * 4
    stand_h = compute_stand_height(MJCF, joint_order, default_q)

    rng_samples = [
        {"q": list(default_q), "yaw": 0.0, "root": [0.0, 0.0, stand_h]},
        {"q": list(default_q), "yaw": 0.7, "root": [0.2, -0.3, stand_h]},
        {"q": [0.0, -0.8, 1.4, 0.10, -0.6, 1.0, -0.10, -1.1, 1.8, 0.05, -0.9, 1.6],
         "yaw": -1.2, "root": [-0.4, 0.5, stand_h]},
        {"q": [0.3, -0.4, 0.9, -0.3, -1.2, 2.0, 0.2, -0.9, 1.7, -0.2, -0.5, 1.1],
         "yaw": 2.0, "root": [1.0, 1.0, stand_h + 0.05]},
    ]
    refs = mujoco_reference(MJCF, joint_order, rng_samples)

    # 用纯 Python FK 复算，断言与 MuJoCo 一致
    model_for_fk = {
        "legs": parsed["legs"],
        "joint_order": joint_order,
    }
    max_err = 0.0
    for ref in refs:
        skel = compute_skeleton(model_for_fk, ref["q"], ref["yaw"], ref["root"])
        for body_name, expected in ref["bodies"].items():
            got = skel[body_name]["pos"]
            err = max(abs(got[i] - expected[i]) for i in range(3))
            max_err = max(max_err, err)
    print(f"[export] 纯 Python FK 与 MuJoCo 最大误差: {max_err:.3e} m")
    if max_err > 1e-5:
        raise SystemExit(f"[export] FK 公式与 MuJoCo 不一致（误差 {max_err:.3e}），拒绝导出")

    # 整理 model.json
    mesh_dir = OUT_DIR / "meshes"
    mesh_files = list(dict.fromkeys(parsed["mesh_files"]))
    mesh_stats = {}
    for fname in mesh_files:
        src = MJCF.parent / "meshes" / fname
        data = src.read_bytes()
        tri = struct.unpack("<I", data[80:84])[0]
        if len(data) != 84 + tri * 50:
            raise SystemExit(f"[export] {fname} 不是标准二进制 STL")
        mesh_stats[fname] = {"bytes": len(data), "triangles": tri}

    model = {
        "schema": "lite3arena.web3d.model.v1",
        "source": "DeepRoboticsLab/deep_robotics_model Lite3 MJCF (MUJOCO)",
        "license": "BSD-3-Clause (see assets/lite3_mjcf/LICENSE.txt)",
        "units": "m",
        "joint_order": joint_order,
        "default_q": default_q,
        "stand_height_m": stand_h,
        "foot_radius_m": 0.022,
        "torso": {
            **{k: parsed["torso"][k] for k in ("body", "pos", "quat")},
            "meshes": [
                {
                    "file": "meshes/" + Path(m["file"]).stem.lower() + ".stl",
                    "scale": m["scale"],
                }
                for m in parsed["torso"]["meshes"]
            ],
        },
        "legs": [
            {
                "id": leg["id"],
                "hip": _web_link(leg["hip"], mesh_subdir="meshes/"),
                "thigh": _web_link(leg["thigh"], mesh_subdir="meshes/"),
                "shank": _web_link(leg["shank"], mesh_subdir="meshes/"),
                "foot": {
                    "body": leg["foot"]["body"],
                    "pos": leg["foot"]["pos"],
                    "quat": leg["foot"]["quat"],
                    "radius": leg["foot"]["radius"],
                },
            }
            for leg in parsed["legs"]
        ],
        "meshes": {
            Path(f).stem.lower() + ".stl": {
                "source": f,
                "file": "meshes/" + Path(f).stem.lower() + ".stl",
                **stats,
            }
            for f, stats in mesh_stats.items()
        },
        "reference_checks": refs,
    }

    if check_only:
        print("[export] --check 模式：不写文件")
        return model

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)
    for fname in mesh_files:
        src = MJCF.parent / "meshes" / fname
        dst = mesh_dir / (Path(fname).stem.lower() + ".stl")
        shutil.copyfile(src, dst)
    (OUT_DIR / "model.json").write_text(
        json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    total = sum(m["bytes"] for m in mesh_stats.values())
    print(f"[export] 写出 {OUT_DIR / 'model.json'}（关节 {len(joint_order)}，腿 {len(model['legs'])}）")
    print(f"[export] 复制网格 {len(mesh_files)} 个，共 {total / 1024:.0f} KB，"
          f"三角形 {sum(m['triangles'] for m in mesh_stats.values())}")
    return model


def _web_link(link: dict, mesh_subdir: str) -> dict:
    return {
        "body": link["body"],
        "pos": link["pos"],
        "quat": link["quat"],
        "joint": link["name"],
        "axis": link["axis"],
        "range": link["range"],
        "meshes": [
            {
                "file": mesh_subdir + Path(m["file"]).stem.lower() + ".stl",
                "scale": m["scale"],
                "geom_pos": m["geom_pos"],
                "geom_quat": m["geom_quat"],
            }
            for m in link["meshes"]
        ],
        "inertial": link.get("inertial", {}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 Lite3 Web 3D 资产")
    parser.add_argument("--check", action="store_true", help="只校验，不写文件")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    model = build_assets(args.check)
    print("[export] 完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())

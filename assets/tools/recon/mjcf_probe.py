#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read Lite3 MJCF via mujoco and dump structured facts. READ-ONLY on source."""
import os, sys, json
import numpy as np
import mujoco

MODEL_DIR = r"C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/sim/models/Lite3"
XML = "Lite3.xml"

os.chdir(MODEL_DIR)
m = mujoco.MjModel.from_xml_path(XML)

print("=== BASIC ===")
print(f"nq={m.nq} nv={m.nv} nu={m.nu} nbody={m.nbody} ngeom={m.ngeom} njnt={m.njnt} nsensor={m.nsensor}")
print(f"nkey={m.nkey} nlight={m.nlight} nmesh={m.nmesh} nmat={m.nmat} nexclude={m.nexclude} nconmax={m.nconmax if hasattr(m,'nconmax') else 'n/a'}")
print(f"timestep={m.opt.timestep} integrator={m.opt.integrator} solver={m.opt.solver} iterations={m.opt.iterations} tolerance={m.opt.tolerance}")
print(f"gravity={m.opt.gravity} density={m.opt.density} viscosity={m.opt.viscosity} cone={m.opt.cone}")
print(f"njnt damp: {m.dof_damping}")
print(f"total mass = {m.body_mass.sum():.4f} kg")
print(f"total inertia diag = {m.body_inertia.sum(axis=0)}")
print(f"world body pos/np:  ...")
print()

print("=== BODIES ===")
for i in range(m.nbody):
    print(f"[{i:2d}] {m.body(i).name:22s} parent={m.body_parentid[i]:2d} mass={m.body_mass[i]:.4f} "
          f"pos={np.round(m.body_pos[i],4)} ipos={np.round(m.body_ipos[i],4)} "
          f"inertia={np.round(m.body_inertia[i],6)}")
print()

print("=== JOINTS ===")
for i in range(m.njnt):
    j = m.joint(i)
    print(f"[{i:2d}] {j.name:24s} type={j.type} bodyid={j.bodyid} qposadr={j.qposadr} dofadr={j.dofadr} "
          f"axis={j.axis} range_deg={np.round(np.degrees(j.range),2)} limited={j.limited}")
print()

print("=== ACTUATORS ===")
for i in range(m.nu):
    a = m.actuator(i)
    print(f"[{i:2d}] {a.name:14s} trnid={a.trnid} gear={a.gear} ctrlrange={a.ctrlrange} "
          f"ctrllimited={a.ctrllimited} forcerange={a.forcerange} gainprm={a.gainprm[:3]} biasprm={a.biasprm[:3]}")
print()

print("=== GEOMS ===")
for i in range(m.ngeom):
    g = m.geom(i)
    bid = int(m.geom_bodyid[i])
    print(f"[{i:2d}] {g.name:20s} body={bid}({m.body(bid).name}) type={g.type} "
          f"size={np.round(g.size,4)} pos={np.round(g.pos,4)} "
          f"contype={g.contype} conaffinity={g.conaffinity} rgba={np.round(g.rgba,2)} "
          f"mat={g.matid} friction={g.friction} solref={g.solref} solimp={g.solimp}")
print()

print("=== SENSORS ===")
for i in range(m.nsensor):
    s = m.sensor(i)
    print(f"[{i:2d}] {s.name:24s} type={s.type} objtype={s.objtype} objid={s.objid} noise={s.noise}")
print()

print("=== KEYS ===")
for k in range(m.nkey):
    print(f"key {k}: name={m.key(k).name} qpos={np.round(m.key_qpos[k],4)} ctrl={m.key_ctrl[k]}")
print()

print("=== TEXTURE/MESH sizes ===")
for i in range(m.nmesh):
    print(f"mesh[{i}] {m.mesh(i).name:14s} vertnum={m.mesh_vertnum[i]} facenum={m.mesh_facenum[i]}")
print()

print("=== RTREE/BVH / other opts ===")
for attr in ("impratio","wind","magnetic","o_margin","o_solref","o_solimp"):
    try: print(attr, getattr(m.opt, attr))
    except Exception as e: print(attr, "n/a", e)

# quick check: default pose qpos limits
print()
print("=== qpos0 ===")
print(np.round(m.qpos0,4))

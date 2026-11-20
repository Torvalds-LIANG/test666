#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""READ-ONLY probe: can we put TWO Lite3 MJCF models in one scene with mujoco.MjSpec?
Checks: attach API, name conflicts, contype/conaffinity (dog-dog collision), step rate."""
import os, sys, time
import numpy as np
import mujoco

MODEL_DIR = r"C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/sim/models/Lite3"
os.chdir(MODEL_DIR)

print("mujoco", mujoco.__version__)
print("MjSpec has attach:", hasattr(mujoco.MjSpec, "attach"))

# --- 1) load single spec
spec = mujoco.MjSpec.from_file("Lite3.xml")
print("single spec bodies:", [b.name for b in spec.bodies][:6], "...")
print("worldbody children:", [b.name for b in spec.worldbody.bodies])

# --- 2) try attach a second dog
dog2 = mujoco.MjSpec.from_file("Lite3.xml")
try:
    frame = spec.worldbody.add_frame(pos=[1.2, 0.0, 0.0])
    spec.attach(dog2, prefix="dog2_", frame=frame)
    print("attach(dog2, prefix='dog2_') OK")
except Exception as e:
    print("ATTACH FAILED:", type(e).__name__, e)
    sys.exit(1)

print("after attach: nbody(spec.bodies)=", len(spec.bodies), "n jnt=", len(spec.joints),
      "n act=", len(spec.actuators), "n geom=", len(spec.geoms))
names = [b.name for b in spec.bodies]
print("dup body names:", len(names) - len(set(names)), "first 8:", names[:8])
print("any dog2 prefixed:", [n for n in names if n.startswith("dog2_")][:6])

try:
    m = spec.compile()
    print("COMPILED OK: nq=", m.nq, "nv=", m.nv, "nu=", m.nu, "nbody=", m.nbody, "ngeom=", m.ngeom,
          "mass=", m.body_mass.sum())
except Exception as e:
    print("COMPILE FAILED:", type(e).__name__, e)
    sys.exit(1)

# --- 3) do the two dogs collide with each other? default contype=0 for robot geoms
d = mujoco.MjData(m)
d.qpos[:] = 0
# place both at same spot / overlapping
# dog1 torso free joint qpos: [0:7], dog2 found by joint name
j1 = m.joint("floating_base")
qadr1 = j1.qposadr[0]
print("dog1 floating_base qposadr", qadr1)
# find dog2 floating joint: print joint names containing floating
fj = [(i, m.joint(i).name, m.joint(i).qposadr[0]) for i in range(m.njnt) if m.jnt_type[i] == 0]
print("free joints:", fj)
qadr2 = fj[1][2]
d.qpos[qadr1:qadr1+7] = [0, 0, 0.327, 1, 0, 0, 0]
d.qpos[qadr2:qadr2+7] = [0.2, 0, 0.327, 1, 0, 0, 0]   # heavily overlapping
mujoco.mj_forward(m, d)
print("ncon with default contype/conaffinity (dogs overlapping):", d.ncon)
for i in range(min(d.ncon, 6)):
    c = d.contact[i]
    print("  contact", m.geom(c.geom1).name, "<->", m.geom(c.geom2).name, "dist", c.dist)

# --- 4) now enable dog-dog collision: robot geoms contype=0 -> torso contype=1
for g in range(m.ngeom):
    n = m.geom(g).name
    if n and ("TORSO_collision" in n):
        m.geom_contype[g] = 1
        m.geom_conaffinity[g] = 1
mujoco.mj_forward(m, d)
print("ncon after setting TORSO_collision contype=1:", d.ncon)
cnt = {}
for i in range(d.ncon):
    c = d.contact[i]
    key = (m.geom(c.geom1).name, m.geom(c.geom2).name)
    cnt[key] = cnt.get(key, 0) + 1
for k, v in list(cnt.items())[:8]:
    print("  ", k, v)

# --- 5) throughput with 2 dogs
d2 = mujoco.MjData(m)
d2.qpos[qadr1:qadr1+7] = [0, 0, 0.327, 1, 0, 0, 0]
d2.qpos[qadr2:qadr2+7] = [2.0, 0, 0.327, 1, 0, 0, 0]
mujoco.mj_forward(m, d2)
for _ in range(500):
    mujoco.mj_step(m, d2)
N = 5000
t0 = time.perf_counter()
for _ in range(N):
    mujoco.mj_step(m, d2)
dt = time.perf_counter() - t0
print(f"2-dog step rate: {N/dt:,.0f} steps/s  = {N/dt*m.opt.timestep:.1f}x realtime")
print("timestep", m.opt.timestep)

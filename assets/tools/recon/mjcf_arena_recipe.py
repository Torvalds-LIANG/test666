#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""READ-ONLY validation of a concrete 2-dog + arena MJCF recipe (MjSpec, masks per dog)."""
import os, time
import numpy as np
import mujoco

os.chdir(r"C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/sim/models/Lite3")

def build_two_dogs(arena_half=3.0, wall_h=0.3, timestep=0.002):
    root = mujoco.MjSpec.from_file("Lite3.xml")
    # ---- arena: drop the demo floor/light from root, add our own floor + walls ----
    for g in list(root.worldbody.geoms):
        if g.name == "floor":
            root.delete(g)
    for l in list(root.lights):
        root.delete(l)
    root.worldbody.add_geom(name="arena_floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[arena_half, arena_half, 0.1], rgba=[0.3, 0.3, 0.3, 1],
                            friction=[1.0, 0.005, 0.0001])
    t = 0.05
    for i, (pos, size) in enumerate([
            ((-arena_half, 0, wall_h/2), (t, arena_half, wall_h/2)),
            (( arena_half, 0, wall_h/2), (t, arena_half, wall_h/2)),
            ((0, -arena_half, wall_h/2), (arena_half, t, wall_h/2)),
            ((0,  arena_half, wall_h/2), (arena_half, t, wall_h/2))]):
        root.worldbody.add_geom(name=f"wall{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=list(pos), size=list(size), rgba=[0.8, 0.2, 0.2, 1],
                                friction=[1.0, 0.01, 0.01])
    # ---- dog2: same XML, strip its own floor/light, attach with prefix ----
    d2 = mujoco.MjSpec.from_file("Lite3.xml")
    for g in list(d2.worldbody.geoms):
        if g.name == "floor":
            d2.delete(g)
    for l in list(d2.lights):
        d2.delete(l)
    root.attach(d2, prefix="dog2_", frame=root.worldbody.add_frame(pos=[0, 0, 0]))
    # ---- per-dog collision masks: allow dog1<->dog2, keep self-collision OFF ----
    #   dog1: contype=1 conaffinity=4 ; dog2: contype=4 conaffinity=1
    #   floor/walls: contype=1 conaffinity=1
    for g in root.geoms:
        nm = g.name or ""
        if nm.startswith("dog2_"):
            if "collision" in nm:
                g.contype = 4; g.conaffinity = 1
        elif "collision" in nm:
            g.contype = 1; g.conaffinity = 4
    m = root.compile()
    m.opt.timestep = timestep
    return m

m = build_two_dogs()
print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom, "mass", round(m.body_mass.sum(), 3))
d = mujoco.MjData(m)
for i in range(m.njnt):
    nm = m.joint(i).name or ""
    if nm.endswith("HipY_joint"):
        d.qpos[m.joint(i).qposadr[0]] = -0.80
    elif nm.endswith("Knee_joint"):
        d.qpos[m.joint(i).qposadr[0]] = 1.40
fj = [(m.joint(i).name, int(m.joint(i).qposadr[0])) for i in range(m.njnt) if m.jnt_type[i] == 0]
print("free joints", fj)
q1, q2 = fj[0][1], fj[1][1]
d.qpos[q1:q1+7] = [0, 0, 0.327, 1, 0, 0, 0]
d.qpos[q2:q2+7] = [0.30, 0, 0.327, 1, 0, 0, 0]
mujoco.mj_forward(m, d)
d1 = set(range(1, 18)); d2 = set(range(18, 35))
def classify(m, d):
    dd = ground = wall = self_ = 0
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == 0 or b2 == 0:
            n1 = m.geom(c.geom1).name or ""; n2 = m.geom(c.geom2).name or ""
            if "wall" in n1 or "wall" in n2:
                wall += 1
            else:
                ground += 1
        elif (b1 in d1) != (b2 in d1):
            dd += 1
        else:
            self_ += 1
    return dd, ground, wall, self_
print("overlap 0.30 m -> (dog-dog, ground, wall, self) =", classify(m, d))

# do the dogs interact dynamically? step 200 times, check separation grows / forces
zf = []
for k in range(200):
    mujoco.mj_step(m, d)
    zf.append((round(float(d.xpos[1][0]), 3), round(float(d.xpos[18][0]), 3)))
print("torso x over 200 steps (first/last):", zf[0], zf[-1])
print("ncon final:", d.ncon, classify(m, d))

# perf with 2 dogs + walls + dog-dog contacts active
d.qpos[q2:q2+3] = [2.0, 0.0, 0.327]
mujoco.mj_forward(m, d)
for _ in range(300):
    mujoco.mj_step(m, d)
N = 3000
t0 = time.perf_counter()
for _ in range(N):
    mujoco.mj_step(m, d)
dt = time.perf_counter() - t0
print(f"2 dogs + 4 walls: {N/dt:,.0f} steps/s = {N/dt*m.opt.timestep:.1f}x realtime @ dt={m.opt.timestep}")

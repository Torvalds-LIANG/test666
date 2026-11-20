#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""READ-ONLY: definitive test of dog-dog collision enabling in official Lite3 MJCF."""
import os, numpy as np, mujoco

os.chdir(r"C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/sim/models/Lite3")

def build(enable_dogdog=True):
    spec = mujoco.MjSpec.from_file("Lite3.xml")
    dog2 = mujoco.MjSpec.from_file("Lite3.xml")
    for g in list(dog2.worldbody.geoms):
        dog2.delete(g)              # drop dog2's duplicate floor
    for l in list(dog2.lights):
        dog2.delete(l)
    spec.attach(dog2, prefix="dog2_", frame=spec.worldbody.add_frame(pos=[0, 0, 0]))
    m = spec.compile()
    if enable_dogdog:
        for g in range(m.ngeom):
            nm = m.geom(g).name or ""
            if "collision" in nm:
                m.geom_contype[g] = 1
                m.geom_conaffinity[g] = 1
    return m

def set_legs(m, d, prefix=""):
    for i in range(m.njnt):
        n = m.joint(i).name or ""
        if not n.startswith(prefix):
            continue
        short = n[len(prefix):]
        qa = int(m.joint(i).qposadr[0])
        if short.endswith("HipY_joint"):
            d.qpos[qa] = -0.80
        elif short.endswith("Knee_joint"):
            d.qpos[qa] = 1.40

def dog_contact_stats(m, d):
    # body 1..17 = dog1, 18..34 = dog2 (0 = world)
    dd = 0; ground = 0
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = int(m.geom_bodyid[c.geom1]); b2 = int(m.geom_bodyid[c.geom2])
        is_d1 = (1 <= b1 <= 17) or (1 <= b2 <= 17)
        is_d2 = (b1 >= 18) or (b2 >= 18)
        if is_d1 and is_d2 and ((1 <= b1 <= 17) != (1 <= b2 <= 17)):
            dd += 1
        if b1 == 0 or b2 == 0:
            ground += 1
    return dd, ground

for en in (False, True):
    m = build(en)
    d = mujoco.MjData(m)
    d.qpos[:] = 0
    d.qpos[0:7] = [0, 0, 0.327, 1, 0, 0, 0]
    d.qpos[19:26] = [0.30, 0, 0.327, 1, 0, 0, 0]
    set_legs(m, d, ""); set_legs(m, d, "dog2_")
    mujoco.mj_forward(m, d)
    dd, ground = dog_contact_stats(m, d)
    print(f"enable_dogdog={en}: ncon={d.ncon:3d} dog-dog={dd:2d} ground={ground:2d}")
    if dd:
        for i in range(d.ncon):
            c = d.contact[i]
            b1 = int(m.geom_bodyid[c.geom1]); b2 = int(m.geom_bodyid[c.geom2])
            if (((1 <= b1 <= 17) != (1 <= b2 <= 17)) and (b1 >= 18 or b2 >= 18)):
                print("   ", m.geom(c.geom1).name, "<->", m.geom(c.geom2).name, "dist", round(float(c.dist), 4))
                break

# sanity: does mask change work on this model at all? zero the floor
m = build(False)
d = mujoco.MjData(m)
d.qpos[0:7] = [0, 0, 0.327, 1, 0, 0, 0]; d.qpos[19:26] = [2.0, 0, 0.327, 1, 0, 0, 0]
set_legs(m, d, ""); set_legs(m, d, "dog2_")
mujoco.mj_forward(m, d)
n0 = d.ncon
gfloor = m.geom("floor").id
m.geom_conaffinity[gfloor] = 0
mujoco.mj_forward(m, d)
print(f"floor mask test: ncon before={n0} after zeroing floor conaffinity={d.ncon}")

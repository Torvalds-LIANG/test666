#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""READ-ONLY debug: dog-dog collision in 2-dog MjSpec scene."""
import os, time
import numpy as np
import mujoco

os.chdir(r"C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/sim/models/Lite3")

spec = mujoco.MjSpec.from_file("Lite3.xml")
# strip floor + light from spec, keep only the robot body
wb = spec.worldbody
for g in list(wb.geoms):
    if g.name == "floor":
        spec.delete(g)
for l in list(spec.lights):
    spec.delete(l)
print("after strip: worldbody children:", [b.name for b in wb.bodies], "geoms:", [g.name for g in wb.geoms])

dog2 = mujoco.MjSpec.from_file("Lite3.xml")
for g in list(dog2.worldbody.geoms):
    if g.name == "floor":
        dog2.delete(g)
for l in list(dog2.lights):
    dog2.delete(l)
frame = spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
spec.attach(dog2, prefix="dog2_", frame=frame)
m = spec.compile()
print("nq", m.nq, "nv", m.nv, "nu", m.nu, "mass", m.body_mass.sum())
print("geoms with collision in name:", sum(1 for i in range(m.ngeom) if "collision" in (m.geom(i).name or "")))
print("contype set:", np.unique(m.geom_contype), "conaffinity:", np.unique(m.geom_conaffinity))

d = mujoco.MjData(m)
# find free joints
fj = [(i, m.joint(i).name, int(m.joint(i).qposadr[0])) for i in range(m.njnt) if m.jnt_type[i] == 0]
print("free joints:", fj)
# nominal standing pose
def set_pose(d, qadr, pos):
    d.qpos[qadr:qadr+3] = pos
    d.qpos[qadr+3:qadr+7] = [1, 0, 0, 0]
    # set all 12 leg joints of this dog to [-0.8 hipY, 1.4 knee]
    return

d.qpos[:] = 0
# dog1: identity; legs: find joints by name suffix
def set_legs(m, d, prefix=""):
    for i in range(m.njnt):
        n = m.joint(i).name
        if not n.startswith(prefix):
            continue
        short = n[len(prefix):]
        if short.endswith("HipY_joint"):
            d.qpos[m.joint(i).qposadr[0]] = -0.8
        elif short.endswith("Knee_joint"):
            d.qpos[m.joint(i).qposadr[0]] = 1.4
        elif short.endswith("HipX_joint"):
            d.qpos[m.joint(i).qposadr[0]] = 0.0

q1, q2 = fj[0][2], fj[1][2]
d.qpos[q1:q1+7] = [0.0, 0.0, 0.327, 1, 0, 0, 0]
d.qpos[q2:q2+7] = [0.35, 0.0, 0.327, 1, 0, 0, 0]
set_legs(m, d, "")
set_legs(m, d, "dog2_")
mujoco.mj_forward(m, d)
print("default masks: ncon =", d.ncon)
print("  terrain/dog-dog contacts:", sum(1 for i in range(d.ncon)
      if "dog2_" in (m.geom(d.contact[i].geom1).name or "") != ("dog2_" in (m.geom(d.contact[i].geom2).name or ""))))

# enable dog-dog: give every collision geom contype=1 conaffinity=1
for g in range(m.ngeom):
    nm = m.geom(g).name or ""
    if "collision" in nm:
        m.geom_contype[g] = 1
        m.geom_conaffinity[g] = 1
print("after mask change: contype uniq", np.unique(m.geom_contype))
mujoco.mj_forward(m, d)
print("after masks: ncon =", d.ncon)
n_dogdog = 0
for i in range(d.ncon):
    c = d.contact[i]
    n1, n2 = m.geom(c.geom1).name or "", m.geom(c.geom2).name or ""
    if ("dog2_" in n1) != ("dog2_" in n2):
        n_dogdog += 1
        if n_dogdog <= 6:
            print("  DOG-DOG:", n1, "<->", n2, "dist", c.dist)
print("dog-dog contacts:", n_dogdog)

# also test: no wall needed; show penetration -> normal force
mujoco.mj_step(m, d)
print("after 1 step: ncon", d.ncon, "ncollision", d.ncon, "qvel[0:6] dog1:", np.round(d.qvel[q1-q1:6], 3))

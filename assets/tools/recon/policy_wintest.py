#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""READ-ONLY test: run the packaged numpy policy + ONNX on this Windows box. No writes to pack."""
import sys, time
import numpy as np

PACK = r"C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/gait_pack_it219_canonical_20261013_0915"
sys.path.insert(0, PACK + "/deploy")
import lite3_policy_numpy as P

pol = P.Policy(PACK + "/policy/weights.npz")
print("weights npz keys:", sorted(np.load(PACK + "/policy/weights.npz").files))

# synthetic obs: standing, zero cmd
obs = pol.build_obs(
    omega_body=[0, 0, 0],
    projected_gravity=[0, 0, -1],
    cmd=[0.0, 0.0, 0.0, 0.0],
    q=P.DEFAULT_Q,
    qd=np.zeros(12),
    last_action=np.zeros(12),
)
print("obs len", obs.shape, "dtype", obs.dtype)
a = pol.forward(obs)
print("action(stand) =", np.round(a, 4))
# timing
N = 5000
t0 = time.perf_counter()
for _ in range(N):
    pol.forward(obs)
dt = (time.perf_counter() - t0) / N
print(f"numpy forward: {dt*1e6:.1f} us/call")

# PD torque for standing
tau = P.pd_torque(P.DEFAULT_Q, np.zeros(12), a)
print("tau(stand) =", np.round(tau, 2), " N*m ; max|tau| =", np.abs(tau).max())

# ONNX path
try:
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(PACK + "/policy/policy.onnx", so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    out = sess.run(None, {name: obs.reshape(1, -1).astype(np.float32)})[0].reshape(-1)
    print("onnx action =", np.round(out, 4))
    print("max|numpy-onnx| =", np.abs(out - a).max())
    t0 = time.perf_counter()
    for _ in range(2000):
        sess.run(None, {name: obs.reshape(1, -1).astype(np.float32)})
    print(f"onnxruntime forward: {(time.perf_counter()-t0)/2000*1e6:.1f} us/call")
except Exception as e:
    print("onnx test failed:", type(e).__name__, e)

# march flag behavior
for cmd in ([0, 0, 0, 1], [0.3, 0, 0, 0], [0, 0.1, 0, 0], [0, 0, 0.3, 0], [0.1, 0, 0, 0]):
    o = pol.build_obs([0, 0, 0], [0, 0, -1], cmd, P.DEFAULT_Q, np.zeros(12), np.zeros(12))
    aa = pol.forward(o)
    print(f"cmd={cmd} -> |a|max={np.abs(aa).max():.3f}  tau_peak={np.abs(P.pd_torque(P.DEFAULT_Q, np.zeros(12), aa)).max():.1f}")

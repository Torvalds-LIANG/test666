/**
 * fk.js —— Lite3 12 自由度骨架前向运动学（纯数学，无任何浏览器/three.js 依赖）
 *
 * 与 MuJoCo 模型严格一致：四元数约定 [w, x, y, z]，世界系 z 向上、x 向前、y 向左；
 * 每条腿的链：TORSO → *_HIP → *_THIGH → *_SHANK → *_FOOT。
 *
 * 公式（MJCF 中所有 body quat 均为单位四元数，关节锚点在 body 原点）：
 *   R_child = R_parent · R_bodyQuat · R_axis(q)
 *   p_child = p_parent + R_parent · p_body
 *
 * 导出函数：
 *   computeSkeleton(model, q12, yaw, root) -> { BODY: {pos:[x,y,z], quat:[w,x,y,z]} }
 *   computeFootPositions(model, q12, yaw, root) -> { FL: [x,y,z], ... }
 *   makeGait(...) / solveLegIK(...) 供平面后端的视觉步态使用（见 model3d.js 调用）
 *
 * 约定：q12 顺序 = [FL_HipX, FL_HipY, FL_Knee, FR_..., HL_..., HR_...]
 *（= MJCF joint 顺序 = Lite3 SDK 关节顺序，Web 后端 MuJoCo 快照的 joint_pos 同序）。
 *
 * 该模块被 tests/test_3d_assets.py 用 node 直接 import，与 model.json 的 reference_checks
 * 做数值对拍；修改公式后必须重新跑 `python scripts/export_web_model.py` 与测试。
 */

export const LEG_IDS = ['FL', 'FR', 'HL', 'HR'];

/** 四元数乘法 a·b（[w,x,y,z]）。 */
export function quatMul(a, b, out = null) {
  const [aw, ax, ay, az] = a;
  const [bw, bx, by, bz] = b;
  const r = [
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ];
  if (out) { out[0] = r[0]; out[1] = r[1]; out[2] = r[2]; out[3] = r[3]; return out; }
  return r;
}

/** 归一化四元数。 */
export function quatNormalize(q) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]);
  return n > 0 ? [q[0] / n, q[1] / n, q[2] / n, q[3] / n] : [1, 0, 0, 0];
}

/** 轴角 → 四元数（axis 无需归一化）。 */
export function quatAxisAngle(axis, angle) {
  const n = Math.hypot(axis[0], axis[1], axis[2]);
  if (n < 1e-12) return [1, 0, 0, 0];
  const s = Math.sin(angle * 0.5) / n;
  return [Math.cos(angle * 0.5), axis[0] * s, axis[1] * s, axis[2] * s];
}

/** 偏航角 → 四元数。 */
export function quatYaw(yaw) {
  return [Math.cos(yaw * 0.5), 0, 0, Math.sin(yaw * 0.5)];
}

/** 用四元数旋转向量 v。 */
export function quatRotate(q, v, out = null) {
  const [w, x, y, z] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy);
  const ty = 2 * (z * vx - x * vz);
  const tz = 2 * (x * vy - y * vx);
  const rx = vx + w * tx + (y * tz - z * ty);
  const ry = vy + w * ty + (z * tx - x * tz);
  const rz = vz + w * tz + (x * ty - y * tx);
  if (out) { out[0] = rx; out[1] = ry; out[2] = rz; return out; }
  return [rx, ry, rz];
}

function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }

/**
 * 12 自由度前向运动学。
 * @param {object} model  model.json
 * @param {number[]} q    12 个关节角（rad）
 * @param {number} yaw    机体偏航角（rad，世界系逆时针）
 * @param {number[]} root 机体中心世界位置 [x,y,z]（z 一般 = stand_height_m）
 * @returns {Record<string,{pos:number[], quat:number[]}>}
 */
export function computeSkeleton(model, q, yaw = 0, root = [0, 0, model.stand_height_m]) {
  const out = Object.create(null);
  const rYaw = quatYaw(yaw);
  out.TORSO = { pos: [root[0], root[1], root[2]], quat: rYaw };
  for (let legIdx = 0; legIdx < model.legs.length; legIdx++) {
    const leg = model.legs[legIdx];
    const base = legIdx * 3;
    let rParent = rYaw;
    let pParent = root;
    const chain = [
      [leg.hip, q[base]],
      [leg.thigh, q[base + 1]],
      [leg.shank, q[base + 2]],
    ];
    for (const [link, angle] of chain) {
      const p = add(pParent, quatRotate(rParent, link.pos));
      const r = quatNormalize(quatMul(quatMul(rParent, link.quat), quatAxisAngle(link.axis, angle)));
      out[link.body] = { pos: p, quat: r };
      rParent = r;
      pParent = p;
    }
    const foot = leg.foot;
    const pFoot = add(pParent, quatRotate(rParent, foot.pos));
    out[foot.body] = { pos: pFoot, quat: quatMul(rParent, foot.quat) };
  }
  return out;
}

/** 四只脚中心的世界坐标。 */
export function computeFootPositions(model, q, yaw = 0, root = [0, 0, model.stand_height_m]) {
  const skel = computeSkeleton(model, q, yaw, root);
  const out = {};
  for (const leg of model.legs) out[leg.id] = skel[leg.foot.body].pos;
  return out;
}

/** 从模型常量得到 IK 需要的髋/腿几何（相对机体中心）。 */
export function legDimensions(model, legId) {
  const leg = model.legs.find((l) => l.id === legId);
  if (!leg) throw new Error(`unknown leg ${legId}`);
  const hip = leg.hip.pos;
  const thigh = leg.thigh.pos;
  const kneeOffset = leg.shank.pos;
  const shankLen = Math.hypot(leg.foot.pos[0], leg.foot.pos[1], leg.foot.pos[2]);
  return {
    leg,
    hipPos: [hip[0], hip[1], hip[2]],
    thighLen: Math.hypot(thigh[0], thigh[1], thigh[2]),
    shankLen,
    footRadius: leg.foot.radius,
    defaultHipY: model.default_q[model.legs.indexOf(leg) * 3 + 1],
    defaultKnee: model.default_q[model.legs.indexOf(leg) * 3 + 2],
  };
}

/**
 * 数值逆运动学（CCD，循环坐标下降）：给定期望的足端位置（机体坐标系），
 * 求该腿 3 个关节角。用于平面后端的"视觉步态"（非物理，只保证脚不穿地/步幅跟随速度）。
 *
 * @param {object} model model.json
 * @param {number} legIdx 0..3
 * @param {number[]} target 机体系足端中心目标 [x,y,z]，原点是**机体中心**（z 一般 < 0，向下；
 *        例如默认站立时约 [±0.17, ±0.16, -0.31]）
 * @param {number[]} q12 当前 12 关节角（初值/可含其它腿）
 * @param {object} opts {iterations=10, tolerance=1e-4}
 * @returns {number[]} 新的 12 关节角（只改该腿 3 个）
 */
export function solveLegIK(model, legIdx, target, q12, opts = {}) {
  const iterations = opts.iterations ?? 12;
  const tol = opts.tolerance ?? 1e-5;
  const q = q12.slice();
  const leg = model.legs[legIdx];
  const base = legIdx * 3;
  const chain = [
    [leg.hip, base],
    [leg.thigh, base + 1],
    [leg.shank, base + 2],
  ];
  const targetLen = Math.hypot(target[0] - leg.hip.pos[0], target[1] - leg.hip.pos[1], target[2] - leg.hip.pos[2]);
  const maxReach = 0.25 + 0.23; // 粗安全界，超界直接夹到可达球面
  if (targetLen > maxReach) {
    const s = maxReach / targetLen;
    target = [
      leg.hip.pos[0] + (target[0] - leg.hip.pos[0]) * s,
      leg.hip.pos[1] + (target[1] - leg.hip.pos[1]) * s,
      leg.hip.pos[2] + (target[2] - leg.hip.pos[2]) * s,
    ];
  }
  const footLocal = (qq) => {
    const skel = computeSkeleton(model, qq, 0, [0, 0, 0]);
    const p = skel[leg.foot.body].pos;
    // 机体系（root 在原点、yaw=0）下与目标比较（髋部固定，目标也是机体系）
    return p;
  };
  for (let it = 0; it < iterations; it++) {
    for (let c = chain.length - 1; c >= 0; c--) {
      const [link, qi] = chain[c];
      // 当前该关节的世界位置：父关节链的世界原点（root 在原点）
      let rParent = [1, 0, 0, 0];
      let pParent = [0, 0, 0];
      for (let k = 0; k <= c; k++) {
        const [lk, qk] = chain[k];
        const p = add(pParent, quatRotate(rParent, lk.pos));
        const r = quatNormalize(quatMul(quatMul(rParent, lk.quat), quatAxisAngle(lk.axis, q[qk])));
        rParent = r;
        pParent = p;
      }
      const jointPos = pParent;
      const axisWorld = quatRotate(rParent, link.axis);
      const foot = footLocal(q);
      const v1 = [foot[0] - jointPos[0], foot[1] - jointPos[1], foot[2] - jointPos[2]];
      const v2 = [target[0] - jointPos[0], target[1] - jointPos[1], target[2] - jointPos[2]];
      if (Math.hypot(v2[0], v2[1], v2[2]) < tol && it > 0) break;
      // 把 v1 旋转到 v2 所需的绕轴角度：投影到垂直于轴的平面
      const n = Math.hypot(axisWorld[0], axisWorld[1], axisWorld[2]);
      if (n < 1e-9) continue;
      const u = [axisWorld[0] / n, axisWorld[1] / n, axisWorld[2] / n];
      const proj = (v) => {
        const d = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
        return [v[0] - d * u[0], v[1] - d * u[1], v[2] - d * u[2]];
      };
      const p1 = proj(v1);
      const p2 = proj(v2);
      const l1 = Math.hypot(p1[0], p1[1], p1[2]);
      const l2 = Math.hypot(p2[0], p2[1], p2[2]);
      if (l1 < 1e-9 || l2 < 1e-9) continue;
      const a = [p1[0] / l1, p1[1] / l1, p1[2] / l1];
      const b = [p2[0] / l2, p2[1] / l2, p2[2] / l2];
      const cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const sin = cross[0] * u[0] + cross[1] * u[1] + cross[2] * u[2];
      const cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
      const delta = Math.atan2(sin, cos);
      q[qi] += Number.isFinite(delta) ? delta * 0.85 : 0;
      q[qi] = clampJoint(link, q[qi]);
    }
    const err = distance(footLocal(q), target);
    if (err < tol) break;
  }
  return q;
}

function distance(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }

function clampJoint(link, val) {
  const r = link.range;
  if (!r) return val;
  return Math.max(r[0], Math.min(r[1], val));
}

export default {
  LEG_IDS,
  quatMul, quatNormalize, quatAxisAngle, quatYaw, quatRotate,
  computeSkeleton, computeFootPositions, legDimensions, solveLegIK,
};

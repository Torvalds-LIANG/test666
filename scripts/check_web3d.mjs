// check_web3d.mjs —— Web 3D 资产/数学自检（Node ESM，无外部依赖）
//
// 校验：
//   1) model.json schema / 关节顺序 / 4 条腿 / 网格登记
//   2) 纯 JS 前向运动学 FK 与 model.json 中 MuJoCo 生成的 reference_checks 数值对拍
//   3) STL 解析：三角形数与 model.json 一致、包围盒量级合理
//   4) IK 收敛性：每条腿以默认足端为目标能收敛回默认姿态附近
//
// 用法（项目根）：node scripts/check_web3d.mjs [--json]
// 退出码 0 = 全部通过。

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, '..');
const staticDir = path.join(root, 'lite3_arena', 'web', 'static');
const modelDir = path.join(staticDir, 'models', 'lite3');

const { computeSkeleton, computeFootPositions, solveLegIK, LEG_IDS } =
  await import(pathToFileURL(path.join(staticDir, 'js', 'fk.js')).href);
const { parseSTL, meshBounds } =
  await import(pathToFileURL(path.join(staticDir, 'js', 'stl.js')).href);

const results = [];
let failed = 0;
function check(name, ok, detail = '') {
  results.push({ name, ok, detail });
  if (!ok) failed += 1;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  ' + detail : ''}`);
}

// ---------------------------------------------------------------- model.json
const modelPath = path.join(modelDir, 'model.json');
check('model.json 存在', fs.existsSync(modelPath));
const model = JSON.parse(fs.readFileSync(modelPath, 'utf8'));
check('schema 正确', model.schema === 'lite3arena.web3d.model.v1', model.schema);
check('关节数 12', model.joint_order.length === 12, String(model.joint_order.length));
check('关节顺序符合 SDK',
  model.joint_order.join(',') === [
    'FL_HipX_joint', 'FL_HipY_joint', 'FL_Knee_joint',
    'FR_HipX_joint', 'FR_HipY_joint', 'FR_Knee_joint',
    'HL_HipX_joint', 'HL_HipY_joint', 'HL_Knee_joint',
    'HR_HipX_joint', 'HR_HipY_joint', 'HR_Knee_joint',
  ].join(','));
check('4 条腿', model.legs.length === 4, model.legs.map((l) => l.id).join(','));
check('站立高度合理', model.stand_height_m > 0.25 && model.stand_height_m < 0.45,
  `${model.stand_height_m} m`);
for (const leg of model.legs) {
  const ok = leg.hip && leg.thigh && leg.shank && leg.foot
    && Array.isArray(leg.hip.pos) && Array.isArray(leg.hip.axis) && Array.isArray(leg.hip.range)
    && leg.hip.meshes.length >= 1 && leg.thigh.meshes.length >= 1 && leg.shank.meshes.length >= 1;
  check(`腿 ${leg.id} 链完整`, !!ok);
}

// ---------------------------------------------------------------- FK 对拍
let maxErr = 0;
let checkedBodies = 0;
for (const ref of model.reference_checks) {
  const skel = computeSkeleton(model, ref.q, ref.yaw, ref.root);
  for (const [body, expected] of Object.entries(ref.bodies)) {
    const got = skel[body] && skel[body].pos;
    if (!got) { maxErr = Infinity; continue; }
    for (let k = 0; k < 3; k++) maxErr = Math.max(maxErr, Math.abs(got[k] - expected[k]));
    checkedBodies += 1;
  }
}
check('FK 与 MuJoCo 参考一致（<1e-5 m）', maxErr < 1e-5,
  `max=${maxErr.toExponential(2)} m，${checkedBodies} 个 body 位置`);

// 默认姿态：四脚应接近地面（足端球底 z ≈ 0）
const feet = computeFootPositions(model, model.default_q, 0, [0, 0, model.stand_height_m]);
let minFootZ = Infinity;
for (const id of LEG_IDS) minFootZ = Math.min(minFootZ, feet[id][2]);
check('默认姿态四脚落地', Math.abs(minFootZ - model.foot_radius_m) < 0.02,
  `foot_center_z=${minFootZ.toFixed(4)}，期望≈${model.foot_radius_m}`);

// ---------------------------------------------------------------- STL 解析
const expectedFiles = Object.entries(model.meshes);
for (const [key, info] of expectedFiles) {
  const filePath = path.join(modelDir, info.file);
  const okFile = fs.existsSync(filePath);
  check(`网格 ${key} 存在`, okFile, info.file);
  if (!okFile) continue;
  const buffer = fs.readFileSync(filePath);
  const bytes = buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
  const mesh = parseSTL(bytes);
  check(`网格 ${key} 三角形数`, mesh.count === info.triangles,
    `${mesh.count} vs ${info.triangles}`);
  const b = meshBounds(mesh.positions);
  const sane = b.size.every((v) => v > 0.02 && v < 1.5) && mesh.positions.length === mesh.count * 9;
  check(`网格 ${key} 包围盒合理`, sane, b.size.map((v) => v.toFixed(3)).join('×'));
}

// ---------------------------------------------------------------- IK 收敛
for (let legIdx = 0; legIdx < 4; legIdx++) {
  const leg = model.legs[legIdx];
  const targetFoot = feet[leg.id];
  const hip = leg.hip.pos;
  const targetLocal = [targetFoot[0] - hip[0], targetFoot[1] - hip[1], targetFoot[2] - hip[2]];
  // solveLegIK 的 target 是"机体中心为原点"的机体系坐标（root=0），
  // 所以把世界坐标（root z=stand_height）平移回机体系。
  const targetForIK = [targetFoot[0], targetFoot[1], targetFoot[2] - model.stand_height_m];
  const solved = solveLegIK(model, legIdx, targetForIK, model.default_q.slice(), { iterations: 16 });
  const skel = computeSkeleton(model, solved, 0, [0, 0, 0]);
  const got = skel[leg.foot.body].pos;
  const err = Math.hypot(got[0] - targetForIK[0], got[1] - targetForIK[1], got[2] - targetForIK[2]);
  check(`IK 收敛 ${leg.id}`, err < 0.01, `err=${err.toFixed(4)} m`);
  void targetLocal;
}

// ---------------------------------------------------------------- 汇总
const summary = { passed: results.filter((r) => r.ok).length, failed, checks: results };
if (process.argv.includes('--json')) {
  const outPath = path.join(root, 'results', '_accept', 'web3d_check.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(summary, null, 2), 'utf8');
  console.log(`\nJSON: ${outPath}`);
}
console.log(`\n${summary.passed} passed, ${failed} failed`);
process.exit(failed === 0 ? 0 : 1);

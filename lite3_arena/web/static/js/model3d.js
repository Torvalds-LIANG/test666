/**
 * model3d.js —— Lite3 官方 3D 模型加载与 12 自由度骨架（three.js）
 *
 * 职责：
 *  1. 加载 `models/lite3/model.json` 与 4 个官方二进制 STL 网格（共享 BufferGeometry）；
 *  2. `Lite3Rig`：按 MJCF 局部变换搭 TORSO→HIP→THIGH→SHANK→FOOT 层级，
 *     关节局部旋转 = bodyQuat ⊗ axisAngle(axis, q)，球足 r=0.022m；
 *  3. MuJoCo 数据：`setJointAngles(joint_pos)` + `setPose(base_z/base_quat)` 直接显示真实物理姿态；
 *  4. 平面/Mock 数据：`updatePlanarGait(dt, state)` 用 fk.js 的 CCD IK 生成
 *     随速度变化的 trot 视觉步态（落点跟随 vel_body、转向差分、身体起伏、静止站立）。
 *
 * 注意：fk.js / stl.js / three.module.js / models/ 由 Lead 维护，本模块只读使用。
 */

import * as THREE from './lib/three.module.js';
import { parseSTL } from './stl.js';
import {
  computeFootPositions,
  solveLegIK,
  quatMul,
  quatAxisAngle,
  quatYaw,
  quatNormalize,
} from './fk.js';

/** 相对本模块解析模型目录，避免硬编码项目路径。 */
const MODEL_ROOT = new URL('../models/lite3/', import.meta.url);

export const TEAM_COLORS = { a: 0x38bdf8, b: 0xfb923c };

/* ------------------------------------------------------------------ */
/* 四元数工具（fk.js 用 [w,x,y,z]，three.js 用 [x,y,z,w]）               */
/* ------------------------------------------------------------------ */

function toThreeQuat(wxyz, out = new THREE.Quaternion()) {
  return out.set(wxyz[1], wxyz[2], wxyz[3], wxyz[0]).normalize();
}

function linkQuatWXYZ(link, angle) {
  return quatNormalize(quatMul(link.quat, quatAxisAngle(link.axis, angle)));
}

/* ------------------------------------------------------------------ */
/* 资产加载（全局缓存，两只狗/两个视图共享）                            */
/* ------------------------------------------------------------------ */

const assetCache = new Map();

/**
 * 低画质 LOD：顶点按网格焊接并丢弃退化三角形，降低软件渲染（SwiftShader）压力。
 * 保留原始顶点位置（每个焊接簇取首个顶点），索引导出平滑法线。
 * @param {Float32Array} positions 非索引三角形顶点
 * @param {number} grid 焊接网格尺寸（m）
 * @returns {THREE.BufferGeometry}
 */
function decimateGeometry(positions, grid = 0.012) {
  const map = new Map();
  const rep = [];
  const index = [];
  const n = positions.length / 3;
  const vertIndex = new Int32Array(n);
  const keyOf = (x, y, z) =>
    `${Math.round(x / grid)}|${Math.round(y / grid)}|${Math.round(z / grid)}`;
  for (let vi = 0; vi < n; vi += 1) {
    const x = positions[vi * 3];
    const y = positions[vi * 3 + 1];
    const z = positions[vi * 3 + 2];
    const key = keyOf(x, y, z);
    let id = map.get(key);
    if (id === undefined) {
      id = rep.length / 3;
      map.set(key, id);
      rep.push(x, y, z);
    }
    vertIndex[vi] = id;
  }
  for (let t = 0; t < n; t += 3) {
    const a = vertIndex[t];
    const b = vertIndex[t + 1];
    const c = vertIndex[t + 2];
    if (a === b || b === c || a === c) continue;
    index.push(a, b, c);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(rep, 3));
  geometry.setIndex(index);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();
  return geometry;
}

/**
 * 加载模型与网格，返回：
 * {model, geometries: {"meshes/torso.stl": BufferGeometry}, bounds, triangles, quality}
 * @param {'high'|'low'} quality low = 低多边形 LOD（软件渲染）
 * @returns {Promise<object>}
 */
export function loadLite3Assets(quality = 'high') {
  const key = quality === 'low' ? 'low' : 'high';
  if (assetCache.has(key)) return assetCache.get(key);
  const promise = (async () => {
    const modelUrl = new URL('model.json', MODEL_ROOT);
    const resp = await fetch(modelUrl.href, { cache: 'force-cache' });
    if (!resp.ok) throw new Error(`模型清单加载失败: HTTP ${resp.status}（${modelUrl.pathname}）`);
    const model = await resp.json();
    if (!model || model.schema !== 'lite3arena.web3d.model.v1') {
      throw new Error(`模型清单 schema 不匹配: ${model && model.schema}`);
    }
    // 收集所有网格文件（torso + 各腿 link 的 meshes）
    const files = new Set();
    for (const m of model.torso.meshes || []) files.add(m.file);
    for (const leg of model.legs) {
      for (const k of ['hip', 'thigh', 'shank']) {
        for (const m of leg[k].meshes || []) files.add(m.file);
      }
    }
    const geometries = {};
    let triangles = 0;
    await Promise.all(
      Array.from(files).map(async (file) => {
        const url = new URL(file, MODEL_ROOT);
        const res = await fetch(url.href, { cache: 'force-cache' });
        if (!res.ok) throw new Error(`网格加载失败: ${file}（HTTP ${res.status}）`);
        const buffer = await res.arrayBuffer();
        const parsed = parseSTL(buffer);
        let geometry;
        if (key === 'low') {
          geometry = decimateGeometry(parsed.positions, 0.011);
        } else {
          geometry = new THREE.BufferGeometry();
          geometry.setAttribute('position', new THREE.BufferAttribute(parsed.positions, 3));
          geometry.setAttribute('normal', new THREE.BufferAttribute(parsed.normals, 3));
          geometry.computeBoundingBox();
          geometry.computeBoundingSphere();
        }
        geometries[file] = geometry;
        triangles += parsed.count;
        geometry.userData.sourceTriangles = parsed.count;
      })
    );
    let renderTriangles = 0;
    for (const geo of Object.values(geometries)) {
      renderTriangles += geo.index ? geo.index.count / 3 : (geo.getAttribute('position')?.count || 0) / 3;
    }
    return {
      model,
      geometries,
      feet: model.foot_radius_m || 0.022,
      triangles,
      renderTriangles,
      quality: key,
      modelRoot: MODEL_ROOT,
    };
  })();
  assetCache.set(key, promise);
  return promise;
}

/** 是否已经成功加载过资产（用于测试/调试）。 */
export function assetsLoaded() {
  return assetCache.size > 0;
}

/* ------------------------------------------------------------------ */
/* 材质                                                                */
/* ------------------------------------------------------------------ */

/**
 * 每只狗一套材质（几何共享，材质区分队伍与部位）。
 * 金属度分区：机身/大腿为金属漆，髋/小腿为深色机架，球足为橡胶。
 */
export function createRigMaterials(teamId = 'a', opts = {}) {
  const team = TEAM_COLORS[teamId] || TEAM_COLORS.a;
  const teamColor = new THREE.Color(team);
  const quality = opts.quality === 'low' ? 'low' : 'high';
  const shell = new THREE.MeshStandardMaterial({
    color: teamColor.clone().multiplyScalar(0.62).add(new THREE.Color(0x0a141c)),
    metalness: 0.55,
    roughness: 0.34,
    emissive: teamColor.clone().multiplyScalar(quality === 'low' ? 0.16 : 0.24),
    emissiveIntensity: 0.55,
  });
  const frame = new THREE.MeshStandardMaterial({
    color: 0x2b3540,
    metalness: 0.82,
    roughness: 0.36,
    emissive: 0x05080c,
    emissiveIntensity: 0.2,
  });
  const accent = new THREE.MeshStandardMaterial({
    color: teamColor.clone().multiplyScalar(0.9),
    metalness: 0.35,
    roughness: 0.4,
    emissive: teamColor.clone().multiplyScalar(0.5),
    emissiveIntensity: 0.9,
  });
  const rubber = new THREE.MeshStandardMaterial({
    color: 0x11161c,
    metalness: 0.05,
    roughness: 0.95,
  });
  const led = new THREE.MeshBasicMaterial({ color: teamColor.clone().multiplyScalar(1.1) });
  return { shell, frame, accent, rubber, led, teamColor };
}

/* ------------------------------------------------------------------ */
/* Lite3Rig：单只狗的骨架与网格                                          */
/* ------------------------------------------------------------------ */

export class Lite3Rig {
  /**
   * @param {object} assets loadLite3Assets() 的返回值
   * @param {{team:'a'|'b', quality?:'high'|'low'}} opts
   */
  constructor(assets, opts = {}) {
    this.assets = assets;
    this.model = assets.model;
    this.team = opts.team === 'b' ? 'b' : 'a';
    this.quality = opts.quality === 'low' ? 'low' : 'high';
    this.materials = createRigMaterials(this.team, { quality: this.quality });
    this.defaultQ = this.model.default_q.slice();
    this.currentQ = this.defaultQ.slice();
    this.targetQ = this.defaultQ.slice();
    this.source = 'planar'; // planar | mujoco | replay-joint
    this.mobilityOk = true;
    this.root = new THREE.Group();
    this.root.name = `lite3_${this.team}`;
    this.meshes = [];
    this._gaitPhase = 0;
    this._simTime = 0;
    this._speed = 0;
    this._bob = 0;
    this._standHeight = this.model.stand_height_m;
    this._footRadius = this.model.foot_radius_m || 0.022;
    this._baseFootLocal = computeFootPositions(this.model, this.defaultQ, 0, [0, 0, 0]);
    this._legs = [];
    this._buildSkeleton();
    this.setJointAngles(this.defaultQ, true);
  }

  /** 按 MJCF 层级创建 TORSO/HIP/THIGH/SHANK/FOOT 节点并挂载官方网格。 */
  _buildSkeleton() {
    const { model, geometries } = this.assets;
    const mats = this.materials;
    const bodyNode = (name) => {
      const node = new THREE.Group();
      node.name = name;
      return node;
    };
    const attachMeshes = (parentNode, meshDefs, materialKey) => {
      for (const def of meshDefs || []) {
        const geometry = geometries[def.file];
        if (!geometry) continue; // pragma: no cover - 加载器已校验
        const mesh = new THREE.Mesh(geometry, mats[materialKey]);
        mesh.name = def.file;
        if (def.geom_pos) mesh.position.fromArray(def.geom_pos);
        if (def.geom_quat) toThreeQuat(def.geom_quat, mesh.quaternion);
        if (def.scale) {
          const s = Array.isArray(def.scale) ? def.scale : [def.scale, def.scale, def.scale];
          mesh.scale.fromArray(s);
        }
        mesh.castShadow = this.quality !== 'low';
        mesh.receiveShadow = this.quality !== 'low';
        mesh.frustumCulled = true;
        parentNode.add(mesh);
        this.meshes.push(mesh);
      }
    };

    // TORSO（根节点，位置/姿态由 setPose 控制）
    const torso = bodyNode('TORSO');
    this.root.add(torso);
    this.torsoNode = torso;
    attachMeshes(torso, model.torso.meshes, 'shell');

    // 队伍 LED 灯带（不影响官方网格，用于 3D 中快速识别 A/B）
    const ledBar = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.022, 0.012), this.materials.led);
    ledBar.position.set(0.0, 0.0, 0.148);
    torso.add(ledBar);
    this.meshes.push(ledBar);
    const ledRing = new THREE.Mesh(new THREE.TorusGeometry(0.055, 0.006, 8, 24), this.materials.led);
    ledRing.rotation.x = Math.PI / 2;
    ledRing.position.set(0.0, 0.0, 0.152);
    torso.add(ledRing);
    this.meshes.push(ledRing);

    // 四条腿
    for (const leg of model.legs) {
      const hip = bodyNode(leg.hip.body);
      hip.position.fromArray(leg.hip.pos);
      torso.add(hip);
      attachMeshes(hip, leg.hip.meshes, 'frame');

      const thigh = bodyNode(leg.thigh.body);
      thigh.position.fromArray(leg.thigh.pos);
      hip.add(thigh);
      attachMeshes(thigh, leg.thigh.meshes, 'shell');

      const shank = bodyNode(leg.shank.body);
      shank.position.fromArray(leg.shank.pos);
      thigh.add(shank);
      attachMeshes(shank, leg.shank.meshes, 'frame');

      const foot = bodyNode(leg.foot.body);
      foot.position.fromArray(leg.foot.pos);
      shank.add(foot);
      const radius = leg.foot.radius || this._footRadius;
      // 球足几何共享一份（4 只脚）
      if (!Lite3Rig._footGeometry || Lite3Rig._footRadius !== radius) {
        Lite3Rig._footGeometry = new THREE.SphereGeometry(radius, 12, 8);
        Lite3Rig._footRadius = radius;
      }
      const footMesh = new THREE.Mesh(Lite3Rig._footGeometry, this.materials.rubber);
      footMesh.castShadow = this.quality !== 'low';
      footMesh.receiveShadow = false;
      foot.add(footMesh);
      this.meshes.push(footMesh);

      this._legs.push({
        id: leg.id,
        spec: leg,
        hip,
        thigh,
        shank,
        foot,
        base: this._baseFootLocal[leg.id].slice(),
      });
    }
  }

  /* ---------------- 姿态 / 关节 ---------------- */

  /**
   * 设置基座位姿。
   * @param {{pos:number[], heading?:number, baseZ?:number|null, baseQuat?:number[]|null,
   *          roll?:number, pitch?:number}} pose
   */
  setPose(pose) {
    const x = pose.pos ? pose.pos[0] : 0;
    const y = pose.pos ? pose.pos[1] : 0;
    let quat;
    if (Array.isArray(pose.baseQuat) && pose.baseQuat.length === 4) {
      quat = toThreeQuat(pose.baseQuat, new THREE.Quaternion());
      this.root.position.set(x, y, pose.baseZ != null ? pose.baseZ : this._standHeight);
    } else {
      const q = quatYaw(pose.heading || 0);
      const roll = pose.roll || 0;
      const pitch = pose.pitch || 0;
      if (roll || pitch) {
        const qr = [Math.cos(roll / 2), Math.sin(roll / 2), 0, 0];
        const qp = [Math.cos(pitch / 2), 0, Math.sin(pitch / 2), 0];
        quat = toThreeQuat(quatMul(quatMul(q, qp), qr), new THREE.Quaternion());
      } else {
        quat = toThreeQuat(q, new THREE.Quaternion());
      }
      const z = pose.baseZ != null ? pose.baseZ : this._standHeight + (pose.zOffset || 0);
      this.root.position.set(x, y, z);
    }
    this.root.quaternion.copy(quat);
  }

  /** 关节目标角（12 个，FL/FR/HL/HR × HipX/HipY/Knee）。 */
  setJointAngles(q12, immediate = false) {
    if (!Array.isArray(q12) || q12.length !== 12) return;
    for (let i = 0; i < 12; i += 1) {
      const v = Number(q12[i]);
      this.targetQ[i] = Number.isFinite(v) ? v : this.defaultQ[i];
    }
    if (immediate) {
      this.currentQ = this.targetQ.slice();
      this._applyJointAngles(this.currentQ);
    }
  }

  _applyJointAngles(q12) {
    for (let legIdx = 0; legIdx < this._legs.length; legIdx += 1) {
      const leg = this._legs[legIdx];
      const base = legIdx * 3;
      const hipQ = linkQuatWXYZ(this.model.legs[legIdx].hip, q12[base]);
      const thighQ = linkQuatWXYZ(this.model.legs[legIdx].thigh, q12[base + 1]);
      const shankQ = linkQuatWXYZ(this.model.legs[legIdx].shank, q12[base + 2]);
      toThreeQuat(hipQ, leg.hip.quaternion);
      toThreeQuat(thighQ, leg.thigh.quaternion);
      toThreeQuat(shankQ, leg.shank.quaternion);
      if (leg.spec.foot.quat) toThreeQuat(leg.spec.foot.quat, leg.foot.quaternion);
    }
  }

  /** 当前关节角（供调试/测试）。 */
  getJointAngles() {
    return this.currentQ.slice();
  }

  /** 设置数据来源：'mujoco' 直接使用关节角；'planar' 走视觉步态。 */
  setSource(source) {
    this.source = source === 'mujoco' ? 'mujoco' : 'planar';
    if (this.source === 'planar') {
      // 从已有关节平滑过渡到步态初值，避免跳变
      this.targetQ = this.currentQ.slice();
    }
  }

  /* ---------------- 平面视觉步态 ---------------- */

  /**
   * 推进视觉步态（每渲染帧调用）。
   * @param {number} dt 帧间隔（s）
   * @param {{velBody:number[], heading?:number, yawRate?:number, pos?:number[],
   *          standHeight?:number, alive?:boolean}} state
   */
  updatePlanarGait(dt, state = {}) {
    const vel = Array.isArray(state.velBody) ? state.velBody : [0, 0];
    const vx = Number(vel[0]) || 0;
    const vy = Number(vel[1]) || 0;
    const yawRate = Number(state.yawRate) || 0;
    let speed = Math.hypot(vx, vy);
    if (!Number.isFinite(speed)) speed = 0;
    const turning = Math.abs(yawRate);
    const moving = speed > 0.03 || turning > 0.12;
    const standH = state.standHeight || this._standHeight;
    // 平滑速度，避免数据抖动导致步态抽动
    this._speed += (speed - this._speed) * Math.min(1, dt * 8);
    this._simTime += dt;
    const spd = this._speed;

    // trot 频率/步幅：速度越大步频步幅越大
    const freq = Math.min(5.2, 2.0 + spd * 2.6 + Math.min(turning, 2) * 0.5);
    const duty = 0.55;
    if (moving) this._gaitPhase = (this._gaitPhase + dt * freq) % 1;
    else this._gaitPhase = (this._gaitPhase + dt * 0.35) % 1; // 站立时极慢相位（呼吸）

    const movingFactor = Math.min(1, spd / 0.55 + turning / 1.8);
    const stride = Math.min(0.34, (spd * duty) / Math.max(freq, 0.1));
    const stepH = 0.045 + Math.min(0.035, spd * 0.035);
    // 速度方向（机体系）
    let dirX = 1;
    let dirY = 0;
    if (spd > 0.02) {
      dirX = vx / Math.max(spd, 1e-6);
      dirY = vy / Math.max(spd, 1e-6);
    }
    // 转向反向差：外侧腿步幅更大
    const turnSign = Math.max(-1, Math.min(1, yawRate / 1.2));

    const q = this.currentQ.slice();
    const phaseOffsets = { FL: 0, FR: 0.5, HL: 0.5, HR: 0 };
    for (let legIdx = 0; legIdx < this._legs.length; legIdx += 1) {
      const leg = this._legs[legIdx];
      const base = leg.base;
      const ph = (this._gaitPhase + (phaseOffsets[leg.id] || 0)) % 1;
      const side = Math.sign(leg.spec.hip.pos[1]) || 1;
      const strideScale = 1 + turnSign * 0.22 * side;
      let ox = 0;
      let oy = 0;
      let oz = 0;
      if (ph < duty) {
        // 支撑相：足端在机体系内向后扫，速度 = 机体前进速度（视觉上不滑脚）
        const t = ph / duty;
        ox = (0.5 - t) * stride * strideScale * dirX;
        oy = (0.5 - t) * stride * strideScale * dirY;
      } else {
        // 摆动相：抬腿从后向前
        const s = (ph - duty) / (1 - duty);
        const ease = s * s * (3 - 2 * s);
        ox = (-0.5 + ease) * stride * strideScale * dirX;
        oy = (-0.5 + ease) * stride * strideScale * dirY;
        oz = stepH * Math.sin(Math.PI * s) * Math.min(1, movingFactor + 0.15);
        // 转向时足端轻微横向洗牌
        oy += Math.sin(Math.PI * s) * 0.012 * turnSign * side;
      }
      // 身体起伏：trot 双频 + 站立呼吸
      const bob = moving
        ? Math.sin(this._gaitPhase * Math.PI * 4) * 0.0065 * Math.min(1, spd / 0.7)
        : Math.sin(this._simTime * 2.2) * 0.0012;
      this._bob = bob;
      const target = [base[0] + ox, base[1] + oy, base[2] + oz + bob * 0.4];
      // 可达范围粗夹取（IK 内部还会按球面裁剪）
      target[0] = Math.max(-0.40, Math.min(0.40, target[0]));
      target[1] = Math.max(-0.30, Math.min(0.30, target[1]));
      target[2] = Math.max(-0.44, Math.min(-0.18, target[2]));
      const iterations = this.quality === 'low' ? 4 : 7;
      const solved = solveLegIK(this.model, legIdx, target, q, { iterations, tolerance: 2e-4 });
      for (let k = 0; k < 3; k += 1) q[legIdx * 3 + k] = solved[legIdx * 3 + k];
    }
    this.currentQ = q;
    this.targetQ = q.slice();
    this._applyJointAngles(q);

    const roll = moving ? Math.sin(this._gaitPhase * Math.PI * 2) * 0.016 * Math.min(1, spd / 0.8) : 0;
    const pitch = Math.max(-0.035, Math.min(0.035, -vx * 0.035 + yawRate * 0.004));
    this.setPose({
      pos: state.pos || [0, 0],
      heading: state.heading || 0,
      baseZ: null,
      zOffset: -standH + standH + this._bob,
      roll,
      pitch,
    });
  }

  /** 每渲染帧更新（MuJoCo 关节平滑 / 平面步态 / 摔倒姿态）。 */
  update(dt, state = {}) {
    const alive = state.alive !== false;
    this.mobilityOk = alive;
    if (!alive) {
      // 移动失效：机身放低并侧倾，视觉上明显异常
      this.setPose({
        pos: state.pos || [0, 0],
        heading: state.heading || 0,
        baseZ: this._standHeight * 0.55,
        roll: 0.9,
        pitch: 0.15,
      });
      return;
    }
    if (this.source === 'mujoco') {
      const k = Math.min(1, dt * 18);
      for (let i = 0; i < 12; i += 1) {
        this.currentQ[i] += (this.targetQ[i] - this.currentQ[i]) * k;
      }
      this._applyJointAngles(this.currentQ);
      return;
    }
    this.updatePlanarGait(dt, state);
  }

  /** 世界坐标足端位置（调试/测试用）。 */
  getFootWorldPositions() {
    const out = {};
    const v = new THREE.Vector3();
    for (const leg of this._legs) {
      leg.foot.getWorldPosition(v);
      out[leg.id] = [v.x, v.y, v.z];
    }
    return out;
  }

  /** 设置可见性（切 2D 时隐藏，仍可保留姿态）。 */
  setVisible(visible) {
    this.root.visible = Boolean(visible);
  }

  /** 释放独享资源（共享几何由 disposeAssets 负责；材质/临时几何在此释放）。 */
  dispose() {
    this.root.traverse((obj) => {
      if (obj.isMesh && obj.geometry && obj.geometry !== Lite3Rig._footGeometry) {
        // 官方网格几何是共享的，不能在这里 dispose
        const file = obj.geometry.userData?.shared;
        void file;
      }
      if (obj.isMesh) {
        obj.castShadow = false;
        obj.receiveShadow = false;
      }
    });
    // LED 等临时几何
    for (const mesh of this.meshes) {
      if (mesh.geometry && mesh.geometry.userData?.owned) mesh.geometry.dispose();
    }
    for (const mat of Object.values(this.materials)) {
      if (mat && typeof mat.dispose === 'function') mat.dispose();
    }
    this.meshes = [];
    if (this.root.parent) this.root.parent.remove(this.root);
  }
}

Lite3Rig._footGeometry = null;
Lite3Rig._footRadius = 0;

/** 释放共享资产（一般无需调用；页面卸载/测试时使用）。 */
export function disposeLite3Assets() {
  if (!assetsPromise) return;
  assetsPromise
    .then((assets) => {
      for (const geo of Object.values(assets.geometries || {})) geo.dispose();
    })
    .catch(() => {});
  if (Lite3Rig._footGeometry) {
    Lite3Rig._footGeometry.dispose();
    Lite3Rig._footGeometry = null;
  }
  assetsPromise = null;
}

export default {
  loadLite3Assets,
  assetsLoaded,
  createRigMaterials,
  Lite3Rig,
  disposeLite3Assets,
  TEAM_COLORS,
};

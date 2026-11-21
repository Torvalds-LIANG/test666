/**
 * renderer3d.js —— 真 3D 观战渲染器（three.js，WebGL2/WebGL1）
 *
 * 能力：
 *  - 3D 场地：多边形地板、0.3m 危险带、低矮发光围栏、网格、比例尺、场外地面；
 *  - 两只官方 Lite3 网格机器狗（12 关节层级，见 model3d.js）；
 *  - 方向光 + 软阴影 + PMREM 程序化环境光（离线）；渲染质量按 WebGL 渲染器自适应；
 *  - FOV 3D 扇形、轨迹线、事件地面特效、HTML 狗名/速度标签；
 *  - 相机轨道：左键旋转、滚轮缩放、右键/Shift 平移、双击复位；预设：全景/俯视/跟随 A/跟随 B；
 *  - 实时快照 update()、回放 loadReplay()/seekReplay()、setMode()、resize()、dispose()；
 *  - WebGL/资产失败时返回 {ok:false,error}，由视图降级回 2D。
 *
 * 世界坐标：与引擎一致，x 前、y 左、z 上（three.js 中把 camera.up 设为 +Z）。
 */

import * as THREE from './lib/three.module.js';
import { loadLite3Assets, Lite3Rig, TEAM_COLORS } from './model3d.js';
import { offsetPolygonInward, centroid, bounds, validatePolygon } from './geometry.js';

const FALLBACK_ERROR = '当前浏览器/显卡不支持 WebGL，已回退 2D 俯视模式';

const EVENT_STYLE = {
  contact: { color: 0xff5f5f, maxScale: 7, life: 0.85, height: 0.06 },
  collision: { color: 0xff5f5f, maxScale: 7, life: 0.9, height: 0.06 },
  out: { color: 0xffa54d, maxScale: 8, life: 1.1, height: 0.06 },
  both_out: { color: 0xffa54d, maxScale: 8, life: 1.1, height: 0.06 },
  near_edge: { color: 0xffd166, maxScale: 3.2, life: 0.8, height: 0.04 },
  round_start: { color: 0x38bdf8, maxScale: 6, life: 0.9, height: 0.03 },
  round_end: { color: 0x38bdf8, maxScale: 6, life: 0.9, height: 0.03 },
  match_start: { color: 0xa78bfa, maxScale: 9, life: 1.2, height: 0.04 },
  match_end: { color: 0xfbbf24, maxScale: 10, life: 1.4, height: 0.05 },
  mobility_failure: { color: 0xff5f5f, maxScale: 6, life: 1.1, height: 0.05 },
  strategy_error: { color: 0xff5f5f, maxScale: 4, life: 0.9, height: 0.04 },
};

function isSoftwareRenderer(gl) {
  try {
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const name = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '') : '';
    return /swiftshader|llvmpipe|software|basic render|microsoft basic/i.test(name);
  } catch (err) {
    return false;
  }
}

function disposeObject3D(root) {
  root.traverse((obj) => {
    if (obj.geometry && obj.geometry.userData && obj.geometry.userData.owned) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (mat && mat.userData && mat.userData.owned) {
          if (mat.map) mat.map.dispose();
          mat.dispose();
        }
      }
    }
  });
}

function markOwned(obj) {
  obj.traverse?.((child) => {
    if (child.geometry) child.geometry.userData.owned = true;
    if (child.material) {
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      for (const mat of mats) if (mat) mat.userData.owned = true;
    }
  });
  if (obj.geometry) obj.geometry.userData.owned = true;
  if (obj.material) {
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) if (mat) mat.userData.owned = true;
  }
  return obj;
}

/* ================================================================== */
/* Renderer3D                                                          */
/* ================================================================== */

export class Renderer3D {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {HTMLElement} overlay 覆盖层容器（用于 HTML 标签）
   * @param {{onError?:Function,onFps?:Function,quality?:'auto'|'high'|'low'}} options
   */
  constructor(canvas, overlay, options = {}) {
    this.canvas = canvas;
    this.overlay = overlay || null;
    this.options = options;
    this.ready = false;
    this.failed = false;
    this.error = '';
    this.quality = 'high';
    this.rendererName = '';
    this.arena = null;
    this.agents = [];
    this.config = null;
    this.backend = 'planar';
    this.dogs = [];
    this.rigs = [];
    this.mode = 'live';
    this.replay = null;
    this.replayIndex = 0;
    this.replayTime = 0;
    this.trails = [[], []];
    this.effects = [];
    this.labels = [];
    this.fps = 0;
    this.animating = true;
    this._lastSnapshot = null;
    this._lastSnapshotT = null;
    this._raf = null;
    this._clock = new THREE.Clock();
    this._disposed = false;
    this._listeners = [];
    this._resizeObserver = null;
    this._arenaGroup = null;
    this._dogGroup = null;
    this._fovMeshes = [];
    this._markers = [];
    this._contactShadows = [];
    this._labelEls = [];
    this._labelHost = null;
    this._resources = [];
    this._pmremRT = null;
    this._camera = null;
    this._scene = null;
    this._threeRenderer = null;
    this._dirLight = null;
    this._cam = {
      target: new THREE.Vector3(0, 0, 0.1),
      radius: 7,
      az: -Math.PI * 0.62,
      el: 0.62,
      offsetAz: 0,
    };
    this._preset = 'overview';
    this._followIdx = -1;
    this._fpsFrames = 0;
    this._fpsTime = 0;
    this._eventSeen = new Set();
    this._gaitDt = 0;
    this.layerOptions = { fov: true, trails: true, events: true };
    this._boundPointerDown = (ev) => this._onPointerDown(ev);
    this._boundPointerMove = (ev) => this._onPointerMove(ev);
    this._boundPointerUp = (ev) => this._onPointerUp(ev);
    this._boundWheel = (ev) => this._onWheel(ev);
    this._boundDblClick = () => this.setCameraPreset(this._defaultPreset || 'overview');
    this._boundContextMenu = (ev) => ev.preventDefault();
  }

  /* ------------------------------------------------------------------ */
  /* 初始化                                                              */
  /* ------------------------------------------------------------------ */

  /**
   * 初始化渲染器（异步加载官方模型）。
   * @returns {Promise<{ok:boolean,error?:string,quality?:string,triangles?:number}>}
   */
  async init() {
    if (this.ready) return { ok: true, quality: this.quality };
    try {
      // MuJoCo/引擎世界系为 z-up：three.js 默认 y-up，这里全局改为 z-up
      THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
      // 1) WebGL 能力探测（失败直接降级，不抛到调用方）
      const probe = document.createElement('canvas');
      const gl = probe.getContext('webgl2') || probe.getContext('webgl');
      if (!gl) throw new Error(FALLBACK_ERROR);
      const software = isSoftwareRenderer(gl);
      this.quality = this.options.quality === 'high' || this.options.quality === 'low'
        ? this.options.quality
        : software ? 'low' : 'high';
      this.rendererName = String(
        (() => {
          try {
            const ext = gl.getExtension('WEBGL_debug_renderer_info');
            return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : '';
          } catch (err) {
            return '';
          }
        })()
      );
      const loseProbe = gl.getExtension('WEBGL_lose_context');
      if (loseProbe) loseProbe.loseContext();

      // 2) 渲染器/场景/相机
      this._threeRenderer = new THREE.WebGLRenderer({
        canvas: this.canvas,
        antialias: this.quality !== 'low',
        alpha: false,
        powerPreference: 'high-performance',
        preserveDrawingBuffer: Boolean(this.options.preserveDrawingBuffer),
      });
      this._threeRenderer.setClearColor(0x05090f, 1);
      this._threeRenderer.outputColorSpace = THREE.SRGBColorSpace;
      this._threeRenderer.toneMapping = THREE.ACESFilmicToneMapping;
      this._threeRenderer.toneMappingExposure = 1.12;
      this._threeRenderer.shadowMap.enabled = this.quality !== 'low';
      this._threeRenderer.shadowMap.type = THREE.PCFSoftShadowMap;
      if ('info' in this._threeRenderer) this._threeRenderer.info.autoReset = true;

      this._scene = new THREE.Scene();
      this._scene.background = new THREE.Color(0x05090f);
      this._scene.fog = new THREE.FogExp2(0x05090f, 0.035);
      this._camera = new THREE.PerspectiveCamera(50, 1, 0.05, 120);
      this._camera.up.set(0, 0, 1);
      this._camera.position.set(0, -6, 5);

      this._setupLights();
      this._setupEnvironment();
      this._dogGroup = new THREE.Group();
      this._dogGroup.name = 'dogs';
      this._scene.add(this._dogGroup);
      this._buildArena(this.arena);
      this._resize();
      this._bindEvents();
      this._attachOverlay();

      // 3) 后台加载官方模型/网格（失败同样降级）
      const assets = await loadLite3Assets(this.quality);
      this.assets = assets;
      this._createRigs();
      if (this._lastSnapshot) this.update(this._lastSnapshot);
      this.ready = true;
      this.failed = false;
      this.start();
      return { ok: true, quality: this.quality, triangles: assets.triangles };
    } catch (err) {
      this.failed = true;
      this.error = (err && err.message) || String(err);
      console.warn('[lite3-arena][3d] 初始化失败，回退 2D：', this.error);
      this._teardownPartial();
      if (typeof this.options.onError === 'function') this.options.onError(this.error);
      return { ok: false, error: this.error };
    }
  }

  _setupLights() {
    this._scene.add(new THREE.HemisphereLight(0x9cc9ea, 0x0a1119, 0.85));
    const ambient = new THREE.AmbientLight(0x8fb4d0, 0.22);
    this._scene.add(ambient);

    const key = new THREE.DirectionalLight(0xffffff, 2.5);
    key.position.set(3.2, -4.2, 7.5);
    key.castShadow = this.quality !== 'low';
    if (key.shadow) {
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.camera.near = 0.5;
      key.shadow.camera.far = 30;
      key.shadow.bias = -0.0004;
      key.shadow.normalBias = 0.02;
      key.shadow.radius = 2;
    }
    this._dirLight = key;
    this._scene.add(key);

    const fill = new THREE.DirectionalLight(0x6aa7d8, 0.55);
    fill.position.set(-5.5, 4.0, 4.0);
    this._scene.add(fill);
    const rim = new THREE.DirectionalLight(0x7c5cff, 0.45);
    rim.position.set(-3.0, -5.5, 2.5);
    this._scene.add(rim);

    // 场地上方的冷色聚光，增加工程感
    const spot = new THREE.SpotLight(0x8fdcff, 28, 14, Math.PI / 4.5, 0.55, 1.4);
    spot.position.set(0, 0, 7.5);
    spot.target.position.set(0, 0, 0);
    this._scene.add(spot);
    this._scene.add(spot.target);
  }

  _setupEnvironment() {
    // 程序化环境贴图（离线；用于金属材质反射）
    try {
      const pmrem = new THREE.PMREMGenerator(this._threeRenderer);
      const envScene = new THREE.Scene();
      envScene.background = new THREE.Color(0x0a1622);
      const panelGeo = new THREE.PlaneGeometry(10, 5);
      const panels = [
        [0xbfe6ff, 2.4, [0, 0, 5], [0, 0, 0]],
        [0x3f78a8, 1.4, [-5, 3, 2], [0.6, 0.3, 0]],
        [0x6a56c8, 1.0, [5, -3, 1], [0.9, -0.4, 0]],
      ];
      for (const [color, intensity, pos, rot] of panels) {
        const mat = new THREE.MeshBasicMaterial({
          color: new THREE.Color(color).multiplyScalar(intensity),
          side: THREE.DoubleSide,
        });
        const mesh = new THREE.Mesh(panelGeo, mat);
        mesh.position.fromArray(pos);
        mesh.rotation.set(rot[0], rot[1], rot[2]);
        envScene.add(mesh);
      }
      this._pmremRT = pmrem.fromScene(envScene, 0.035);
      this._scene.environment = this._pmremRT.texture;
      panelGeo.dispose();
      envScene.traverse((o) => {
        if (o.material) o.material.dispose();
      });
      pmrem.dispose();
    } catch (err) {
      console.warn('[lite3-arena][3d] 环境贴图生成失败（不影响渲染）：', err && err.message);
    }
  }

  /* ------------------------------------------------------------------ */
  /* 场地                                                                */
  /* ------------------------------------------------------------------ */

  /** @param {object|null} arena ArenaSpec */
  setArena(arena, agents) {
    this.arena = arena && Array.isArray(arena.polygon) && arena.polygon.length >= 3 ? arena : null;
    if (agents) this.agents = agents;
    if (this._scene) {
      this._buildArena(this.arena);
      this._updateFovForAll();
    }
  }

  setAgents(agents) {
    this.agents = Array.isArray(agents) ? agents : [];
    this._updateFovForAll();
  }

  /** 3D 图层开关（与 2D 图层栏联动）：FOV / 轨迹 / 事件特效。 */
  setLayerOptions(patch = {}) {
    Object.assign(this.layerOptions, patch || {});
    if (!this.layerOptions.fov) {
      for (const fov of this._fovMeshes) if (fov) fov.group.visible = false;
    }
    if (this._trailLines) {
      for (const info of this._trailLines) {
        if (info) info.line.visible = this.layerOptions.trails !== false;
      }
    }
    if (this.layerOptions.fov) this._updateFovForAll();
  }

  _buildArena(arena) {
    if (!this._scene) return;
    if (this._arenaGroup) {
      this._scene.remove(this._arenaGroup);
      disposeObject3D(this._arenaGroup);
      this._arenaGroup = null;
    }
    const group = new THREE.Group();
    group.name = 'arena';
    this._arenaGroup = group;
    this._scene.add(group);
    markOwned(group);

    if (!arena) {
      // 没有场地时用 4×4 默认地板兜底
      arena = { polygon: [[-2, -2], [2, -2], [2, 2], [-2, 2]], name: '默认场地' };
    }
    const poly = arena.polygon;
    const [x0, y0, x1, y1] = bounds(poly);
    const cx = (x0 + x1) / 2;
    const cy = (y0 + y1) / 2;
    const spanX = Math.max(0.5, x1 - x0);
    const spanY = Math.max(0.5, y1 - y0);
    this._arenaCenter = new THREE.Vector3(cx, cy, 0);
    this._arenaRadius = Math.hypot(spanX, spanY) / 2;

    // 场外地面（接阴影）
    const groundGeo = new THREE.PlaneGeometry(Math.max(40, spanX * 8), Math.max(40, spanY * 8));
    const groundMat = new THREE.MeshStandardMaterial({
      color: 0x070c12,
      metalness: 0.1,
      roughness: 0.96,
    });
    const ground = new THREE.Mesh(groundGeo, groundMat);
    ground.name = 'ground';
    ground.position.set(cx, cy, -0.02);
    ground.castShadow = false;
    ground.receiveShadow = this.quality !== 'low';
    group.add(ground);

    // 场地地板
    const shape = new THREE.Shape(poly.map(([x, y]) => new THREE.Vector2(x, y)));
    const floorGeo = new THREE.ShapeGeometry(shape);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x0d2232,
      metalness: 0.25,
      roughness: 0.82,
      side: THREE.DoubleSide,
    });
    const floor = new THREE.Mesh(floorGeo, floorMat);
    floor.name = 'arena-floor';
    floor.position.z = 0.0;
    floor.castShadow = false;
    floor.receiveShadow = this.quality !== 'low';
    group.add(floor);

    // 危险带（外多边形减去向内偏移 0.3m 的内多边形）
    const inner = offsetPolygonInward(poly, 0.3);
    const innerValid = Array.isArray(inner) && inner.length >= 3 && validatePolygon(inner).ok;
    if (innerValid) {
      try {
        const bandShape = new THREE.Shape(poly.map(([x, y]) => new THREE.Vector2(x, y)));
        const hole = new THREE.Path(inner.map(([x, y]) => new THREE.Vector2(x, y)));
        bandShape.holes.push(hole);
        const bandGeo = new THREE.ShapeGeometry(bandShape);
        const bandMat = new THREE.MeshBasicMaterial({
          color: 0xff9f43,
          transparent: true,
          opacity: 0.14,
          depthWrite: false,
          side: THREE.DoubleSide,
          polygonOffset: true,
          polygonOffsetFactor: -2,
          polygonOffsetUnits: -2,
        });
        const band = new THREE.Mesh(bandGeo, bandMat);
        band.position.z = 0.004;
        band.name = 'danger-band';
        group.add(band);

        // 危险带内边界虚线
        const innerPts = inner.map(([x, y]) => new THREE.Vector3(x, y, 0.014));
        const innerGeo = new THREE.BufferGeometry().setFromPoints([...innerPts, innerPts[0]]);
        const innerMat = new THREE.LineDashedMaterial({
          color: 0xffc46b,
          dashSize: 0.075,
          gapSize: 0.055,
          transparent: true,
          opacity: 0.75,
        });
        const innerLine = new THREE.Line(innerGeo, innerMat);
        innerLine.computeLineDistances();
        innerLine.name = 'danger-dashed';
        group.add(innerLine);
      } catch (err) {
        console.warn('[lite3-arena][3d] 危险带生成失败：', err && err.message);
      }
    }

    // 低矮发光围栏（每边一个实例）
    const edgeCount = poly.length;
    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    const fenceMat = new THREE.MeshStandardMaterial({
      color: 0x0e4a66,
      metalness: 0.6,
      roughness: 0.35,
      emissive: 0x2aa8d8,
      emissiveIntensity: 0.85,
    });
    const fence = new THREE.InstancedMesh(unitBox, fenceMat, edgeCount);
    fence.name = 'boundary-fence';
    fence.castShadow = this.quality !== 'low';
    const m4 = new THREE.Matrix4();
    const quat = new THREE.Quaternion();
    const up = new THREE.Vector3(0, 0, 1);
    for (let i = 0; i < edgeCount; i += 1) {
      const [ax, ay] = poly[i];
      const [bx, by] = poly[(i + 1) % edgeCount];
      const len = Math.hypot(bx - ax, by - ay) || 0.01;
      const angle = Math.atan2(by - ay, bx - ax);
      quat.setFromAxisAngle(up, angle);
      m4.compose(
        new THREE.Vector3((ax + bx) / 2, (ay + by) / 2, 0.035),
        quat,
        new THREE.Vector3(len, 0.022, 0.07)
      );
      fence.setMatrixAt(i, m4);
    }
    fence.instanceMatrix.needsUpdate = true;
    group.add(fence);

    // 边界顶部发光线条
    const topPts = poly.map(([x, y]) => new THREE.Vector3(x, y, 0.075));
    const topGeo = new THREE.BufferGeometry().setFromPoints([...topPts, topPts[0]]);
    const topMat = new THREE.LineBasicMaterial({
      color: 0x7dd3fc,
      transparent: true,
      opacity: 0.95,
    });
    const topLine = new THREE.Line(topGeo, topMat);
    topLine.name = 'boundary-glow';
    group.add(topLine);

    // 网格点阵（多边形内部，工程图纸风格）
    const gridPositions = [];
    const gridStep = 0.5;
    const margin = 0.4;
    for (let gx = Math.ceil((x0 - margin) / gridStep) * gridStep; gx <= x1 + margin; gx += gridStep) {
      for (let gy = Math.ceil((y0 - margin) / gridStep) * gridStep; gy <= y1 + margin; gy += gridStep) {
        if (!this._pointInPolygon(gx, gy, poly)) continue;
        const s = 0.022;
        gridPositions.push(gx - s, gy, 0.012, gx + s, gy, 0.012);
        gridPositions.push(gx, gy - s, 0.012, gx, gy + s, 0.012);
      }
    }
    if (gridPositions.length) {
      const gridGeo = new THREE.BufferGeometry();
      gridGeo.setAttribute('position', new THREE.Float32BufferAttribute(gridPositions, 3));
      const gridMat = new THREE.LineBasicMaterial({
        color: 0x2f6c92,
        transparent: true,
        opacity: 0.45,
      });
      const grid = new THREE.LineSegments(gridGeo, gridMat);
      grid.name = 'grid-crosses';
      group.add(grid);
    }

    // 比例尺：1m 线 + 文字精灵（画在场地外一角）
    this._buildScaleBar(group, new THREE.Vector2(x0, y0), Math.min(spanX, spanY));

    // 中心标记
    const centerGeo = new THREE.RingGeometry(0.05, 0.075, 24);
    const centerMat = new THREE.MeshBasicMaterial({
      color: 0x4b7896,
      transparent: true,
      opacity: 0.5,
      side: THREE.DoubleSide,
    });
    const center = new THREE.Mesh(centerGeo, centerMat);
    center.position.set(cx, cy, 0.012);
    group.add(center);

    // 光照阴影范围随场地缩放
    if (this._dirLight) {
      const r = Math.max(2.2, this._arenaRadius * 1.25);
      const cam = this._dirLight.shadow.camera;
      cam.left = -r;
      cam.right = r;
      cam.top = r;
      cam.bottom = -r;
      cam.updateProjectionMatrix();
    }
    markOwned(group);
    this._fitCameraToArena();
    // 新场地下重建狗的贴地标记大小
    this._rebuildMarkers();
  }

  _pointInPolygon(x, y, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i, i += 1) {
      const [xi, yi] = poly[i];
      const [xj, yj] = poly[j];
      if ((yi > y) !== (yj > y)) {
        const xin = xi + ((y - yi) * (xj - xi)) / (yj - yi);
        if (xin > x) inside = !inside;
      }
    }
    return inside;
  }

  _buildScaleBar(group, corner, span) {
    const poly = (this.arena && this.arena.polygon) || [];
    const barLen = 1.0;
    // 优先放在场地内靠近角落的位置，保证在全景取景内可见
    const candidates = [
      [corner.x + 0.3, corner.y + 0.3],
      [corner.x + 0.3, corner.y + 1.0],
      [this._arenaCenter ? this._arenaCenter.x - 0.5 : 0, this._arenaCenter ? this._arenaCenter.y - 0.5 : 0],
    ];
    let anchor = candidates[0];
    for (const c of candidates) {
      if (this._pointInPolygon(c[0], c[1], poly)) {
        anchor = c;
        break;
      }
    }
    // 尝试让 1m 标尺整体也落在场地内
    if (!this._pointInPolygon(anchor[0] + barLen * 0.5, anchor[1], poly)) {
      anchor = [anchor[0] - barLen * 0.5, anchor[1]];
    }
    const bx = anchor[0];
    const by = anchor[1];
    const z = 0.018;
    // 主尺 + 两端刻度
    const lineGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(bx, by, z),
      new THREE.Vector3(bx + barLen, by, z),
    ]);
    const mat = new THREE.LineBasicMaterial({ color: 0x9fd6ff, transparent: true, opacity: 0.85 });
    const line = new THREE.Line(lineGeo, mat);
    group.add(line);
    const tickGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(bx, by - 0.05, z),
      new THREE.Vector3(bx, by + 0.05, z),
      new THREE.Vector3(bx + barLen, by - 0.05, z),
      new THREE.Vector3(bx + barLen, by + 0.05, z),
    ]);
    const tickMat = new THREE.LineBasicMaterial({ color: 0x9fd6ff, transparent: true, opacity: 0.75 });
    group.add(new THREE.LineSegments(tickGeo, tickMat));
    const sprite = this._makeTextSprite('1 m', { color: '#bfe6ff', bg: 'rgba(5,12,20,0.65)' });
    if (sprite) {
      sprite.scale.set(0.32, 0.16, 1);
      sprite.position.set(bx + barLen / 2, by - 0.13, 0.22);
      group.add(sprite);
    }
    void span;
  }

  _makeTextSprite(text, opts = {}) {
    try {
      const canvas = document.createElement('canvas');
      const ctx = canvas.getContext('2d');
      const font = opts.font || '600 44px "Microsoft YaHei", system-ui, sans-serif';
      ctx.font = font;
      const width = Math.ceil(ctx.measureText(text).width + 36);
      const height = 72;
      canvas.width = width;
      canvas.height = height;
      const ctx2 = canvas.getContext('2d');
      ctx2.font = font;
      if (opts.bg) {
        ctx2.fillStyle = opts.bg;
        const rr = 16;
        ctx2.beginPath();
        ctx2.roundRect(2, 2, width - 4, height - 4, rr);
        ctx2.fill();
      }
      ctx2.fillStyle = opts.color || '#cfe9ff';
      ctx2.textAlign = 'center';
      ctx2.textBaseline = 'middle';
      ctx2.fillText(text, width / 2, height / 2 + 2);
      const texture = new THREE.CanvasTexture(canvas);
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = 2;
      const material = new THREE.SpriteMaterial({
        map: texture,
        transparent: true,
        depthWrite: false,
      });
      const sprite = new THREE.Sprite(material);
      return markOwned(sprite);
    } catch (err) {
      console.warn('[lite3-arena][3d] 文本精灵生成失败：', err && err.message);
      return null;
    }
  }

  /* ------------------------------------------------------------------ */
  /* 机器狗                                                              */
  /* ------------------------------------------------------------------ */

  _createRigs() {
    this._disposeRigs();
    if (!this.assets) return;
    for (let i = 0; i < 2; i += 1) {
      const rig = new Lite3Rig(this.assets, {
        team: i === 0 ? 'a' : 'b',
        quality: this.quality,
      });
      rig.setVisible(true);
      this.rigs[i] = rig;
      this._dogGroup.add(rig.root);
    }
    this._buildMarkers();
    this._buildFovs();
    this._buildTrails();
    this._buildContactShadows();
    this._buildLabels();
  }

  _disposeRigs() {
    for (const rig of this.rigs) {
      if (rig) rig.dispose();
    }
    this.rigs = [];
  }

  _rebuildMarkers() {
    if (!this._scene || !this.rigs.length) return;
    this._buildMarkers();
  }

  _buildMarkers() {
    for (const m of this._markers) {
      if (m.parent) m.parent.remove(m);
      disposeObject3D(m);
    }
    this._markers = [];
    if (!this._dogGroup) return;
    for (let i = 0; i < 2; i += 1) {
      const color = i === 0 ? TEAM_COLORS.a : TEAM_COLORS.b;
      const geo = new THREE.RingGeometry(0.24, 0.285, 40);
      const mat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.28,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const ring = markOwned(new THREE.Mesh(geo, mat));
      ring.name = `team-marker-${i}`;
      ring.position.z = 0.012;
      ring.visible = false;
      this._dogGroup.add(ring);
      this._markers[i] = ring;
    }
  }

  _buildFovs() {
    for (const f of this._fovMeshes) {
      if (f.group && f.group.parent) f.group.parent.remove(f.group);
      disposeObject3D(f.group);
    }
    this._fovMeshes = [];
    if (!this._dogGroup) return;
    for (let i = 0; i < 2; i += 1) {
      const color = i === 0 ? TEAM_COLORS.a : TEAM_COLORS.b;
      const group = new THREE.Group();
      const SEG = 26;
      const fillGeo = new THREE.BufferGeometry();
      fillGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array((SEG + 2) * 3), 3));
      const index = [];
      for (let s = 0; s < SEG; s += 1) index.push(0, s + 1, s + 2);
      fillGeo.setIndex(index);
      const fillMat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: 0.07,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const fill = markOwned(new THREE.Mesh(fillGeo, fillMat));
      fill.frustumCulled = false;
      group.add(fill);
      const edgeGeo = new THREE.BufferGeometry();
      edgeGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array((SEG + 2) * 3), 3));
      const edgeMat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: 0.22,
      });
      const edge = markOwned(new THREE.Line(edgeGeo, edgeMat));
      edge.frustumCulled = false;
      group.add(edge);
      group.visible = false;
      this._dogGroup.add(group);
      this._fovMeshes[i] = { group, fill, edge, SEG, lastPos: null, lastHeading: null };
    }
  }

  _buildTrails() {
    this._trailLines = [];
    if (!this._dogGroup) return;
    for (let i = 0; i < 2; i += 1) {
      const color = i === 0 ? TEAM_COLORS.a : TEAM_COLORS.b;
      const max = 420;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(max * 3), 3));
      geo.setDrawRange(0, 0);
      const mat = new THREE.LineBasicMaterial({
        color,
        transparent: true,
        opacity: 0.62,
      });
      const line = markOwned(new THREE.Line(geo, mat));
      line.frustumCulled = false;
      this._dogGroup.add(line);
      this._trailLines[i] = { line, max };
      this.trails[i] = [];
    }
  }

  _buildContactShadows() {
    this._contactShadows = [];
    if (!this._dogGroup) return;
    for (let i = 0; i < 2; i += 1) {
      const geo = new THREE.CircleGeometry(0.33, 24);
      const mat = new THREE.MeshBasicMaterial({
        color: 0x000000,
        transparent: true,
        opacity: this.quality === 'low' ? 0.2 : 0.12,
        depthWrite: false,
      });
      const shadow = markOwned(new THREE.Mesh(geo, mat));
      shadow.rotation.x = 0;
      shadow.position.z = 0.006;
      shadow.visible = false;
      this._dogGroup.add(shadow);
      this._contactShadows[i] = shadow;
    }
  }

  _buildLabels() {
    this._labelEls = [];
    if (!this.overlay) return;
    if (!this._labelHost) {
      this._labelHost = document.createElement('div');
      this._labelHost.className = 'r3d-labels';
      this.overlay.appendChild(this._labelHost);
    }
    this._labelHost.innerHTML = '';
    for (let i = 0; i < 2; i += 1) {
      const el = document.createElement('div');
      el.className = `r3d-dog-label r3d-team-${i === 0 ? 'a' : 'b'}`;
      el.innerHTML = '<span class="r3d-label-name"></span><span class="r3d-label-meta"></span>';
      this._labelHost.appendChild(el);
      this._labelEls[i] = el;
    }
  }

  /* ------------------------------------------------------------------ */
  /* 数据更新                                                            */
  /* ------------------------------------------------------------------ */

  /** 会话配置（backend/agents），用于后端徽标与 FOV。 */
  setConfig(config) {
    this.config = config || null;
    this.backend = (config && config.backend) || 'planar';
    this.agents = Array.isArray(config && config.agents)
      ? config.agents.map((a, i) => ({
          name: (a && a.display_name) || (i === 0 ? 'A 队' : 'B 队'),
          fovDeg: a && a.sensor && typeof a.sensor === 'object' ? a.sensor.fov_deg : undefined,
          rangeM: a && a.sensor && typeof a.sensor === 'object' ? a.sensor.range_m : undefined,
        }))
      : this.agents;
  }

  /** 当前数据来源徽标：'MuJoCo 物理关节' / '运动学演示'。 */
  getBackendLabel(hasJoints) {
    const joints = hasJoints != null ? hasJoints : this.dogs.some((d) => d && Array.isArray(d.jointPos) && d.jointPos.length === 12);
    if (joints) return 'MuJoCo 物理关节（演示步态）';
    return this.backend === 'mujoco' ? 'MuJoCo（等待关节数据）' : '运动学演示';
  }

  /** 实时快照更新（调用方传入 api.normSnapshot 后的结构）。 */
  update(snapshot) {
    if (!snapshot || !this.ready) {
      if (snapshot) this._lastSnapshot = snapshot;
      return;
    }
    this.mode = 'live';
    this._lastSnapshot = snapshot;
    const now = Number(snapshot.t) || 0;
    const dt = this._lastSnapshotT != null ? Math.max(0, Math.min(0.5, now - this._lastSnapshotT)) : 0;
    this._lastSnapshotT = now;
    void dt;

    const dogs = Array.isArray(snapshot.dogs) ? snapshot.dogs : [];
    for (let i = 0; i < 2; i += 1) {
      const dog = dogs[i] || null;
      this.dogs[i] = dog;
      const rig = this.rigs[i];
      if (!rig || !dog) continue;
      const hasJoints = Array.isArray(dog.jointPos) && dog.jointPos.length === 12;
      rig.setSource(hasJoints ? 'mujoco' : 'planar');
      if (hasJoints) {
        rig.setPose({
          pos: [dog.pos[0], dog.pos[1]],
          heading: dog.heading,
          baseZ: dog.baseZ != null ? Number(dog.baseZ) : null,
          baseQuat: Array.isArray(dog.baseQuat) && dog.baseQuat.length === 4 ? dog.baseQuat : null,
        });
        rig.setJointAngles(dog.jointPos);
      }
      rig.alive = dog.mobilityOk !== false;
      // 轨迹
      this._pushTrail(i, dog.pos);
      // 队伍地面标记
      const marker = this._markers[i];
      if (marker) {
        marker.visible = true;
        marker.position.set(dog.pos[0], dog.pos[1], 0.012);
      }
      const shadow = this._contactShadows[i];
      if (shadow) {
        shadow.visible = this.quality === 'low';
        shadow.position.set(dog.pos[0], dog.pos[1], 0.006);
      }
    }
    // 事件特效（快照 events 是本步新增）
    this._spawnEvents(snapshot.events);
    this._updateLabels();
    this._updateFovForAll();
    this._updateTrailGeometry();
  }

  _pushTrail(i, pos) {
    if (!pos) return;
    const trail = this.trails[i] || (this.trails[i] = []);
    const last = trail[trail.length - 1];
    if (!last || Math.hypot(pos[0] - last[0], pos[1] - last[1]) > 0.018) {
      trail.push([pos[0], pos[1], 0.02]);
      if (trail.length > 420) trail.shift();
    }
  }

  _updateTrailGeometry() {
    if (!this._trailLines) return;
    for (let i = 0; i < 2; i += 1) {
      const info = this._trailLines[i];
      const trail = this.trails[i] || [];
      if (!info) continue;
      const attr = info.line.geometry.getAttribute('position');
      const n = Math.min(trail.length, info.max);
      for (let k = 0; k < n; k += 1) {
        const p = trail[trail.length - n + k];
        attr.setXYZ(k, p[0], p[1], p[2] != null ? p[2] : 0.02);
      }
      attr.needsUpdate = true;
      info.line.geometry.setDrawRange(0, n);
      info.line.visible = this.layerOptions.trails !== false;
    }
  }

  _updateFovForAll() {
    const dogs = this.dogs || [];
    const fovEnabled = this.layerOptions.fov !== false;
    for (let i = 0; i < 2; i += 1) {
      const fov = this._fovMeshes[i];
      const dog = dogs[i];
      if (!fov) continue;
      if (!dog || !this.arena || !fovEnabled) {
        fov.group.visible = false;
        continue;
      }
      const agent = this.agents[i] || {};
      const deg = Number(agent.fovDeg) > 0 ? Number(agent.fovDeg) : 150;
      const range = Math.min(
        Number(agent.rangeM) > 0 ? Number(agent.rangeM) : 6,
        Math.max(1.2, this._arenaRadius * 2.4),
        2.0 // 视觉上限：过大的量程在 3D 里喧宾夺主
      );
      this._updateFov(fov, dog.pos, dog.heading, deg, range);
    }
  }

  /** 从点沿角度射线到场地多边形的最近交点距离（用于把 FOV 裁剪在场地内）。 */
  _rayArenaDistance(px, py, angle, poly) {
    if (!Array.isArray(poly) || poly.length < 3) return Infinity;
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);
    let best = Infinity;
    for (let i = 0; i < poly.length; i += 1) {
      const [ax, ay] = poly[i];
      const [bx, by] = poly[(i + 1) % poly.length];
      const ex = bx - ax;
      const ey = by - ay;
      const den = dx * ey - dy * ex;
      if (Math.abs(den) < 1e-9) continue;
      const t = ((ax - px) * ey - (ay - py) * ex) / den;
      const u = ((ax - px) * dy - (ay - py) * dx) / den;
      if (t > 1e-4 && u >= 0 && u <= 1 && t < best) best = t;
    }
    return best;
  }

  _updateFov(fov, pos, heading, deg, range) {
    const SEG = fov.SEG;
    const half = (deg * Math.PI) / 360;
    const apex = [pos[0], pos[1], 0.018];
    const fillAttr = fov.fill.geometry.getAttribute('position');
    const edgeAttr = fov.edge.geometry.getAttribute('position');
    fillAttr.setXYZ(0, apex[0], apex[1], apex[2]);
    edgeAttr.setXYZ(0, apex[0], apex[1], apex[2]);
    const poly = this.arena && this.arena.polygon;
    for (let s = 0; s <= SEG; s += 1) {
      const a = heading - half + (2 * half * s) / SEG;
      // 射线打到场地边界就截断，避免 FOV 溢出场地（只在场地内显示）
      const wall = poly ? this._rayArenaDistance(pos[0], pos[1], a, poly) : Infinity;
      const r = Math.max(0.01, Math.min(range, Number.isFinite(wall) ? wall : range));
      const x = pos[0] + Math.cos(a) * r;
      const y = pos[1] + Math.sin(a) * r;
      fillAttr.setXYZ(s + 1, x, y, 0.018);
      edgeAttr.setXYZ(s + 1, x, y, 0.018);
    }
    fillAttr.needsUpdate = true;
    edgeAttr.needsUpdate = true;
    fov.group.visible = true;
  }

  /* ------------------------------------------------------------------ */
  /* 事件特效 & 标签                                                      */
  /* ------------------------------------------------------------------ */

  _spawnEvents(events) {
    if (!Array.isArray(events) || this.layerOptions.events === false) return;
    for (const ev of events) {
      if (!ev) continue;
      const style = EVENT_STYLE[ev.type] || EVENT_STYLE.near_edge;
      const pos = (ev.data && ev.data.pos) || ev.pos || this._eventFallbackPos(ev);
      if (!pos) continue;
      this._spawnRing(pos[0], pos[1], style);
    }
  }

  _eventFallbackPos(ev) {
    const dogs = this.dogs || [];
    if (Array.isArray(ev.dogs) && ev.dogs.length) {
      const idx = Math.max(0, Math.min(1, ev.dogs[0]));
      const dog = dogs[idx];
      if (dog) return dog.pos;
    }
    return [this._arenaCenter ? this._arenaCenter.x : 0, this._arenaCenter ? this._arenaCenter.y : 0];
  }

  _spawnRing(x, y, style) {
    try {
      const geo = new THREE.RingGeometry(0.10, 0.145, 36);
      const mat = new THREE.MeshBasicMaterial({
        color: style.color,
        transparent: true,
        opacity: 0.9,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.set(x, y, style.height || 0.05);
      mesh.scale.setScalar(1);
      this._dogGroup.add(mesh);
      this.effects.push({
        mesh,
        age: 0,
        life: style.life || 0.9,
        maxScale: style.maxScale || 6,
      });
      if (this.effects.length > 24) {
        const old = this.effects.shift();
        if (old) {
          if (old.mesh.parent) old.mesh.parent.remove(old.mesh);
          disposeObject3D(old.mesh);
        }
      }
    } catch (err) {
      console.warn('[lite3-arena][3d] 事件特效生成失败：', err && err.message);
    }
  }

  _updateEffects(dt) {
    for (let i = this.effects.length - 1; i >= 0; i -= 1) {
      const fx = this.effects[i];
      fx.age += dt;
      const t = fx.age / fx.life;
      if (t >= 1) {
        if (fx.mesh.parent) fx.mesh.parent.remove(fx.mesh);
        disposeObject3D(fx.mesh);
        this.effects.splice(i, 1);
        continue;
      }
      const scale = 1 + t * (fx.maxScale - 1);
      fx.mesh.scale.setScalar(scale);
      fx.mesh.material.opacity = 0.9 * (1 - t) ** 1.4;
    }
  }

  _updateLabels() {
    if (!this._labelEls || !this._labelEls.length) return;
    for (let i = 0; i < 2; i += 1) {
      const el = this._labelEls[i];
      const dog = this.dogs[i];
      if (!el) continue;
      if (!dog) {
        el.style.display = 'none';
        continue;
      }
      el.style.display = '';
      const nameEl = el.querySelector('.r3d-label-name');
      const metaEl = el.querySelector('.r3d-label-meta');
      if (nameEl) nameEl.textContent = (this.agents[i] && this.agents[i].name) || (i === 0 ? 'A 队' : 'B 队');
      if (metaEl) {
        const speed = Math.hypot(dog.velBody ? dog.velBody[0] : 0, dog.velBody ? dog.velBody[1] : 0);
        const ok = dog.mobilityOk !== false;
        metaEl.textContent = ok ? `${speed.toFixed(2)} m/s` : '移动失效';
        metaEl.classList.toggle('bad', !ok);
      }
    }
    this._projectLabels();
  }

  _projectLabels() {
    if (!this._camera || !this._labelEls) return;
    const rect = this.canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const v = new THREE.Vector3();
    for (let i = 0; i < 2; i += 1) {
      const el = this._labelEls[i];
      const dog = this.dogs[i];
      if (!el || !dog || el.style.display === 'none') continue;
      const z = dog.baseZ != null ? dog.baseZ + 0.5 : 0.55;
      v.set(dog.pos[0], dog.pos[1], z);
      v.project(this._camera);
      if (v.z > 1 || v.z < -1) {
        el.style.display = 'none';
        continue;
      }
      const px = (v.x * 0.5 + 0.5) * rect.width;
      const py = (-v.y * 0.5 + 0.5) * rect.height;
      el.style.transform = `translate(-50%, -100%) translate(${px.toFixed(1)}px, ${py.toFixed(1)}px)`;
    }
  }

  _attachOverlay() {
    if (!this.overlay) return;
    let hint = this.overlay.querySelector('.r3d-hint');
    if (!hint) {
      hint = document.createElement('div');
      hint.className = 'r3d-hint';
      hint.innerHTML = '<span>左键旋转</span><span>滚轮缩放</span><span>右键/Shift 平移</span><span>双击复位</span>';
      this.overlay.appendChild(hint);
    }
  }

  /* ------------------------------------------------------------------ */
  /* 回放                                                                */
  /* ------------------------------------------------------------------ */

  /** @param {object} replayReplay api.normReplay() 后的回放对象 */
  loadReplay(replay) {
    this.mode = 'replay';
    this.replay = replay || null;
    this.replayIndex = 0;
    this.replayTime = 0;
    this._lastSnapshot = null;
    this._lastSnapshotT = null;
    this.effects.forEach((fx) => {
      if (fx.mesh.parent) fx.mesh.parent.remove(fx.mesh);
      disposeObject3D(fx.mesh);
    });
    this.effects = [];
    this.trails = [[], []];
    this._updateTrailGeometry();
    if (this.replay && this.replay.config && this.replay.config.arena) {
      this.setArena(this.replay.config.arena);
      this.setConfig({
        backend: this.replay.config.backend || 'planar',
        agents: this.replay.config.agents || [],
      });
    }
    this._replayHasJoints = Boolean(
      this.replay &&
        this.replay.frames &&
        this.replay.frames.some((f) => (f.dogs || []).some((d) => Array.isArray(d.jointPos) && d.jointPos.length === 12))
    );
    if (this.replay && this.replay.frames && this.replay.frames.length) {
      this.seekReplay(0, true);
    }
  }

  /**
   * 回放定位。
   * @param {number} t 目标时间（s）
   * @param {boolean} force 强制瞬时（拖动时间轴）
   */
  seekReplay(t, force = false) {
    if (!this.replay || !this.replay.frames || !this.replay.frames.length) return;
    const frames = this.replay.frames;
    const target = Math.max(0, Number(t) || 0);
    // 顺序播放时用缓存索引，跳跃时二分查找
    let idx = this.replayIndex;
    if (force || target < (frames[idx] ? frames[idx].t : 0) || target > (frames[Math.min(frames.length - 1, idx + 1)] ? frames[Math.min(frames.length - 1, idx + 1)].t : 0) + 0.5) {
      idx = this._findFrameIndex(frames, target);
    } else {
      while (idx < frames.length - 1 && frames[idx + 1].t <= target) idx += 1;
      while (idx > 0 && frames[idx].t > target) idx -= 1;
    }
    const prevIdx = this.replayIndex;
    const frame = frames[idx] || frames[frames.length - 1];
    this.replayIndex = idx;
    this.replayTime = frame.t;
    const dt = Math.max(-0.2, Math.min(0.2, target - (frames[prevIdx] ? frames[prevIdx].t : target)));
    // 轨迹：最近 8 秒
    const fps = this.replay.fps || 30;
    const trailLen = Math.round(fps * 8);
    const trails = [[], []];
    for (let k = Math.max(0, idx - trailLen); k <= idx; k += 1) {
      const f = frames[k];
      (f.dogs || []).forEach((dog, di) => {
        if (trails[di]) trails[di].push([dog.pos[0], dog.pos[1], 0.02]);
      });
    }
    this.trails = trails;
    this._updateTrailGeometry();
    // 事件（顺序前进时补播）
    if (idx > prevIdx && idx - prevIdx < 180) {
      for (let k = prevIdx + 1; k <= idx; k += 1) {
        this._spawnEvents((frames[k].events || []).map((e) => e));
      }
    }
    // 姿态
    for (let i = 0; i < 2; i += 1) {
      const dog = (frame.dogs || [])[i];
      const rig = this.rigs[i];
      if (!rig || !dog) continue;
      const hasJoints = Array.isArray(dog.jointPos) && dog.jointPos.length === 12;
      rig.setSource(hasJoints ? 'mujoco' : 'planar');
      const base = dog.base && typeof dog.base === 'object' ? dog.base : null;
      this.dogs[i] = {
        pos: dog.pos,
        heading: dog.heading,
        velBody: dog.velBody,
        yawRate: dog.yawRate,
        mobilityOk: dog.mobilityOk,
        jointPos: dog.jointPos,
        baseZ: base ? base.z : dog.baseZ,
        baseQuat: base ? base.q : dog.baseQuat,
      };
      const alive = dog.mobilityOk !== false;
      if (hasJoints) {
        rig.setPose({
          pos: [dog.pos[0], dog.pos[1]],
          heading: dog.heading,
          baseZ: base ? base.z : null,
          baseQuat: base && Array.isArray(base.q) ? base.q : null,
        });
        rig.setJointAngles(dog.jointPos, true);
        if (!alive) {
          const deg = new THREE.Quaternion();
          void deg;
        }
      } else {
        // 平面回放：用步态复现视觉动作（dt 来自时间轴推进）
        const gaitDt = Math.abs(dt) < 1e-4 ? 0 : Math.max(-0.05, Math.min(0.05, dt));
        rig.updatePlanarGait(gaitDt, {
          pos: dog.pos,
          heading: dog.heading,
          velBody: dog.velBody,
          yawRate: dog.yawRate,
          alive,
        });
      }
      if (!alive) {
        rig.setPose({
          pos: [dog.pos[0], dog.pos[1]],
          heading: dog.heading,
          baseZ: this.assets ? this.assets.model.stand_height_m * 0.55 : 0.18,
          roll: 0.9,
          pitch: 0.15,
        });
      }
      const marker = this._markers[i];
      if (marker) {
        marker.visible = true;
        marker.position.set(dog.pos[0], dog.pos[1], 0.012);
      }
      const shadow = this._contactShadows[i];
      if (shadow) {
        shadow.visible = this.quality === 'low';
        shadow.position.set(dog.pos[0], dog.pos[1], 0.006);
      }
    }
    this._updateLabels();
    this._updateFovForAll();
  }

  _findFrameIndex(frames, t) {
    if (t <= frames[0].t) return 0;
    let lo = 0;
    let hi = frames.length - 1;
    while (lo < hi) {
      const mid = Math.ceil((lo + hi) / 2);
      if (frames[mid].t <= t) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  /* ------------------------------------------------------------------ */
  /* 相机                                                                */
  /* ------------------------------------------------------------------ */

  _fitCameraToArena() {
    const r = this._arenaRadius || 2.5;
    const desiredRadius = Math.max(3.6, r * 2.02);
    this._cam.radius = desiredRadius;
    this._cam.az = -Math.PI * 0.62;
    this._cam.el = 0.7;
    if (this._arenaCenter) this._cam.target.copy(this._arenaCenter);
    this._cam.target.z = 0.12;
    this._preset = 'overview';
  }

  setCameraPreset(name) {
    const preset = name || 'overview';
    this._preset = preset;
    this._followIdx = preset === 'followA' ? 0 : preset === 'followB' ? 1 : -1;
    const r = this._arenaRadius || 2.5;
    if (preset === 'overview') {
      this._cam.radius = Math.max(3.6, r * 2.02);
      this._cam.az = -Math.PI * 0.62;
      this._cam.el = 0.7;
      if (this._arenaCenter) this._cam.target.copy(this._arenaCenter);
      this._cam.target.z = 0.12;
      this._cam.offsetAz = 0;
    } else if (preset === 'top') {
      this._cam.radius = Math.max(4.6, r * 2.8);
      this._cam.az = -Math.PI / 2;
      this._cam.el = 1.45;
      if (this._arenaCenter) this._cam.target.copy(this._arenaCenter);
      this._cam.target.z = 0.05;
      this._cam.offsetAz = 0;
    } else if (preset === 'followA' || preset === 'followB') {
      this._cam.radius = 2.35;
      this._cam.el = 0.34;
      this._cam.offsetAz = 0;
      const dog = this.dogs[this._followIdx];
      if (dog) {
        this._cam.target.set(dog.pos[0], dog.pos[1], 0.32);
        this._cam.az = (dog.heading || 0) + Math.PI;
      }
    }
  }

  _applyCamera() {
    const cam = this._camera;
    if (!cam) return;
    const c = this._cam;
    const pos = new THREE.Vector3(
      c.target.x + c.radius * Math.cos(c.el) * Math.cos(c.az),
      c.target.y + c.radius * Math.cos(c.el) * Math.sin(c.az),
      c.target.z + c.radius * Math.sin(c.el)
    );
    cam.position.copy(pos);
    cam.lookAt(c.target);
    cam.updateMatrixWorld();
  }

  _updateCamera(dt) {
    const c = this._cam;
    if (this._preset === 'followA' || this._preset === 'followB') {
      const idx = this._followIdx;
      const dog = this.dogs[idx];
      if (dog) {
        const goal = new THREE.Vector3(dog.pos[0], dog.pos[1], 0.32);
        const k = Math.min(1, dt * 6);
        c.target.lerp(goal, k);
        const desiredAz = (dog.heading || 0) + Math.PI + c.offsetAz;
        let da = desiredAz - c.az;
        while (da > Math.PI) da -= Math.PI * 2;
        while (da < -Math.PI) da += Math.PI * 2;
        c.az += da * Math.min(1, dt * 3.5);
      }
    }
    this._applyCamera();
  }

  /* ------------------------------------------------------------------ */
  /* 交互                                                                */
  /* ------------------------------------------------------------------ */

  _bindEvents() {
    const canvas = this.canvas;
    canvas.style.touchAction = 'none';
    canvas.addEventListener('pointerdown', this._boundPointerDown);
    canvas.addEventListener('pointermove', this._boundPointerMove);
    canvas.addEventListener('pointerup', this._boundPointerUp);
    canvas.addEventListener('pointercancel', this._boundPointerUp);
    canvas.addEventListener('wheel', this._boundWheel, { passive: false });
    canvas.addEventListener('dblclick', this._boundDblClick);
    canvas.addEventListener('contextmenu', this._boundContextMenu);
    this._listeners.push(
      [canvas, 'pointerdown', this._boundPointerDown],
      [canvas, 'pointermove', this._boundPointerMove],
      [canvas, 'pointerup', this._boundPointerUp],
      [canvas, 'pointercancel', this._boundPointerUp],
      [canvas, 'wheel', this._boundWheel],
      [canvas, 'dblclick', this._boundDblClick],
      [canvas, 'contextmenu', this._boundContextMenu]
    );
    this._resizeObserver = new ResizeObserver(() => this._resize());
    this._resizeObserver.observe(canvas);
  }

  _onPointerDown(ev) {
    if (!this.ready) return;
    this._pointer = {
      id: ev.pointerId,
      x: ev.clientX,
      y: ev.clientY,
      mode: ev.button === 2 || ev.button === 1 || ev.shiftKey ? 'pan' : 'rotate',
    };
    this.canvas.setPointerCapture?.(ev.pointerId);
    this.canvas.classList.add('r3d-grabbing');
    if (ev.button === 2) ev.preventDefault();
  }

  _onPointerMove(ev) {
    if (!this._pointer || this._pointer.id !== ev.pointerId) return;
    const dx = ev.clientX - this._pointer.x;
    const dy = ev.clientY - this._pointer.y;
    this._pointer.x = ev.clientX;
    this._pointer.y = ev.clientY;
    if (this._pointer.mode === 'pan') {
      const scale = this._cam.radius * 0.0016;
      const right = new THREE.Vector3().setFromMatrixColumn(this._camera.matrix, 0);
      const up = new THREE.Vector3().setFromMatrixColumn(this._camera.matrix, 1);
      this._cam.target.addScaledVector(right, -dx * scale);
      this._cam.target.addScaledVector(up, dy * scale);
      if (this._preset.startsWith('follow')) this._preset = 'free';
      this._followIdx = -1;
    } else {
      if (this._preset.startsWith('follow')) {
        this._cam.offsetAz -= dx * 0.008;
      } else {
        this._preset = 'free';
        this._cam.az -= dx * 0.008;
      }
      this._cam.el = Math.max(0.08, Math.min(1.48, this._cam.el + dy * 0.006));
    }
  }

  _onPointerUp(ev) {
    if (!this._pointer || this._pointer.id !== ev.pointerId) return;
    this._pointer = null;
    this.canvas.classList.remove('r3d-grabbing');
    if (this.canvas.hasPointerCapture?.(ev.pointerId)) {
      this.canvas.releasePointerCapture(ev.pointerId);
    }
  }

  _onWheel(ev) {
    if (!this.ready) return;
    ev.preventDefault();
    const factor = Math.exp(Math.max(-0.6, Math.min(0.6, ev.deltaY * 0.0011)));
    this._cam.radius = Math.max(0.9, Math.min(30, this._cam.radius * factor));
  }

  /* ------------------------------------------------------------------ */
  /* 渲染循环                                                            */
  /* ------------------------------------------------------------------ */

  start() {
    if (this._raf || this._disposed) return;
    this._clock.start();
    const loop = () => {
      if (this._disposed) return;
      this._raf = requestAnimationFrame(loop);
      this._renderFrame();
    };
    this._raf = requestAnimationFrame(loop);
  }

  stop() {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
  }

  /** 允许/暂停动画（回放暂停、仿真暂停时传 false；仍持续渲染相机与标签）。 */
  setAnimating(animating) {
    this.animating = Boolean(animating);
  }

  _renderFrame() {
    if (!this.ready) return;
    const dt = Math.min(0.08, this._clock.getDelta() || 0.016);
    // 平面步态 / MuJoCo 关节平滑
    if (this.mode === 'live') {
      for (let i = 0; i < 2; i += 1) {
        const rig = this.rigs[i];
        const dog = this.dogs[i];
        if (rig && dog) {
          const paused = !this.animating;
          rig.update(dt, {
            pos: dog.pos,
            heading: dog.heading,
            velBody: paused ? [0, 0] : dog.velBody,
            yawRate: paused ? 0 : dog.yawRate,
            alive: dog.mobilityOk !== false,
            standHeight: this.assets ? this.assets.model.stand_height_m : undefined,
          });
        }
      }
    }
    this._updateEffects(dt);
    this._updateCamera(dt);
    this._threeRenderer.render(this._scene, this._camera);
    this._projectLabels();
    // FPS
    this._fpsFrames += 1;
    this._fpsTime += dt;
    if (this._fpsTime >= 0.75) {
      this.fps = Math.round(this._fpsFrames / this._fpsTime);
      this._fpsFrames = 0;
      this._fpsTime = 0;
      if (typeof this.options.onFps === 'function') this.options.onFps(this.fps);
    }
    // mujoco 姿态在快照到来时更新；这里对 30Hz 位置做轻量外推不需要（数据足够）
  }

  /** 渲染一帧（测试/截图前调用，确保画面已绘制）。 */
  renderOnce() {
    if (!this.ready) return false;
    this._updateCamera(0.016);
    this._threeRenderer.render(this._scene, this._camera);
    this._projectLabels();
    return true;
  }

  /* ------------------------------------------------------------------ */
  /* 尺寸 / 统计 / 销毁                                                   */
  /* ------------------------------------------------------------------ */

  resize() {
    this._resize();
  }

  _resize() {
    if (!this._threeRenderer || !this._camera) return;
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(2, Math.round(rect.width));
    const h = Math.max(2, Math.round(rect.height));
    if (w < 4 || h < 4) return;
    const dpr = this.quality === 'low'
      ? Math.min(1, window.devicePixelRatio || 1)
      : Math.min(2, window.devicePixelRatio || 1);
    this._threeRenderer.setPixelRatio(dpr);
    this._threeRenderer.setSize(w, h, false);
    this._camera.aspect = w / h;
    this._camera.updateProjectionMatrix();
  }

  getStats() {
    const info = this._threeRenderer ? this._threeRenderer.info.render : { calls: 0, triangles: 0 };
    return {
      fps: this.fps,
      quality: this.quality,
      renderer: this.rendererName,
      calls: info.calls,
      triangles: info.triangles,
      backend: this.getBackendLabel(),
    };
  }

  /** 运行状态快照（测试/调试用）。 */
  getState() {
    return {
      ready: this.ready,
      failed: this.failed,
      error: this.error,
      quality: this.quality,
      mode: this.mode,
      backend: this.getBackendLabel(),
      dogs: this.dogs.filter(Boolean).length,
      rigs: this.rigs.filter(Boolean).length,
      fps: this.fps,
      preset: this._preset,
    };
  }

  _teardownPartial() {
    this.stop();
    this._unbindEvents();
    if (this._labelHost && this._labelHost.parent) this._labelHost.remove();
    this._labelHost = null;
    this._labelEls = [];
    try {
      if (this._scene) {
        disposeObject3D(this._scene);
      }
      if (this._pmremRT) {
        this._pmremRT.dispose();
        this._pmremRT = null;
      }
      if (this._threeRenderer) {
        this._threeRenderer.dispose();
        this._threeRenderer = null;
      }
    } catch (err) {
      console.warn('[lite3-arena][3d] 清理失败：', err && err.message);
    }
    this.ready = false;
  }

  _unbindEvents() {
    try {
      if (this._resizeObserver) {
        this._resizeObserver.disconnect();
        this._resizeObserver = null;
      }
      for (const [target, type, handler] of this._listeners) {
        target.removeEventListener(type, handler);
      }
    } catch (err) {
      /* ignore */
    }
    this._listeners = [];
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this.ready = false;
    this.stop();
    this._unbindEvents();
    try {
      this._disposeRigs();
      if (this._arenaGroup && this._scene) this._scene.remove(this._arenaGroup);
      if (this._dogGroup && this._scene) this._scene.remove(this._dogGroup);
      if (this._scene) disposeObject3D(this._scene);
      if (this._pmremRT) {
        this._pmremRT.dispose();
        this._pmremRT = null;
      }
      if (this._labelHost && this._labelHost.parent) this._labelHost.remove();
      this._labelHost = null;
      this._labelEls = [];
      if (this._threeRenderer) {
        this._threeRenderer.dispose();
        this._threeRenderer.forceContextLoss?.();
        this._threeRenderer = null;
      }
    } catch (err) {
      console.warn('[lite3-arena][3d] dispose 异常：', err && err.message);
    }
    this._scene = null;
    this._camera = null;
    this._dogGroup = null;
    this._arenaGroup = null;
    this._markers = [];
    this._fovMeshes = [];
    this._trailLines = [];
    this._contactShadows = [];
    this.effects = [];
  }
}

export default { Renderer3D };

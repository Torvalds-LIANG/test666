/**
 * Canvas 俯视渲染器（对战 / 回放 / 场地编辑器共用）。
 *
 * 世界坐标：+x 向右、+y 向上；Canvas 屏幕坐标 y 向下，绘制时统一换算。
 * 支持 devicePixelRatio 高分屏；通过 ResizeObserver 自适应容器尺寸。
 */

import { bounds, centroid, offsetPolygonInward } from './geometry.js';

const TEAM_COLORS = [
  { main: '#38bdf8', soft: 'rgba(56,189,248,', dark: '#0c7aa6', name: 'A' },
  { main: '#fb923c', soft: 'rgba(251,146,60,', dark: '#a45212', name: 'B' },
];

const EVENT_COLORS = {
  contact: '#f87171',
  out: '#fb923c',
  both_out: '#fb923c',
  mobility_failure: '#f87171',
  near_edge: '#fbbf24',
  round_start: '#38bdf8',
  round_end: '#38bdf8',
  match_start: '#a78bfa',
  match_end: '#a78bfa',
  timeout: '#94a3b8',
  strategy_error: '#f87171',
};

/** '#rrggbb' + alpha → 'rgba(...)'；非法输入退回默认色。 */
function rgbaFromHex(hex, alpha) {
  const h = String(hex || '').replace('#', '');
  const value = parseInt(h.length === 3 ? h.split('').map((c) => c + c).join('') : h, 16);
  if (!Number.isFinite(value)) return `rgba(148,163,184,${alpha})`;
  return `rgba(${(value >> 16) & 255},${(value >> 8) & 255},${value & 255},${alpha})`;
}

export class ArenaRenderer {
  /**
   * @param {HTMLCanvasElement} canvas
   */
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.arena = null;
    this.agents = [];
    this.baseScale = 100;
    this.centerWorld = { x: 0, y: 0 };
    this.zoom = 1;
    this.pan = { x: 0, y: 0 };
    this.dpr = 1;
    this.cssW = 1;
    this.cssH = 1;
    this.animT = 0;
    this.options = {
      grid: true,
      danger: true,
      trails: true,
      fov: true,
      believed: false,
      capsules: false,
      events: true,
      spawns: false,
      labels: true,
      axes: true,
    };
    this._resizeObserver = null;
    this._onWindowResize = () => this.resize();
    this._lastFrame = null;
  }

  attach() {
    this.resize();
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    if (typeof ResizeObserver !== 'undefined') {
      this._resizeObserver = new ResizeObserver(() => this.resize());
      this._resizeObserver.observe(this.canvas);
    }
    window.removeEventListener('resize', this._onWindowResize);
    window.addEventListener('resize', this._onWindowResize);
  }

  detach() {
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    window.removeEventListener('resize', this._onWindowResize);
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const w = Math.max(2, Math.round(rect.width));
    const h = Math.max(2, Math.round(rect.height));
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const changed = w !== this.cssW || h !== this.cssH || dpr !== this.dpr;
    this.cssW = w;
    this.cssH = h;
    this.dpr = dpr;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    if (changed && this.arena) {
      this.fit();
      // 尺寸变化后重绘最后一帧（回放等按需渲染的视图不会自动重绘）
      if (this._lastFrame) this.render(this._lastFrame);
    }
  }

  setArena(arena) {
    this.arena = arena && Array.isArray(arena.polygon) && arena.polygon.length >= 3 ? arena : null;
    this.fit();
  }

  setAgents(agents) {
    this.agents = Array.isArray(agents) ? agents : [];
  }

  setOptions(patch) {
    Object.assign(this.options, patch || {});
  }

  get scale() {
    return (this.baseScale || 100) * this.zoom;
  }

  fit(padding = 56) {
    if (!this.arena) {
      this.centerWorld = { x: 0, y: 0 };
      this.baseScale = 100;
      return;
    }
    const [x0, y0, x1, y1] = bounds(this.arena.polygon);
    const bw = Math.max(0.3, x1 - x0);
    const bh = Math.max(0.3, y1 - y0);
    const w = Math.max(60, this.cssW - padding * 2);
    const h = Math.max(60, this.cssH - padding * 2);
    this.baseScale = Math.min(w / bw, h / bh);
    this.centerWorld = { x: (x0 + x1) / 2, y: (y0 + y1) / 2 };
    this.zoom = 1;
    this.pan = { x: 0, y: 0 };
  }

  resetView() {
    this.fit();
  }

  worldToScreen(x, y) {
    return [this.cssW / 2 + this.pan.x + (x - this.centerWorld.x) * this.scale,
      this.cssH / 2 + this.pan.y - (y - this.centerWorld.y) * this.scale];
  }

  screenToWorld(sx, sy) {
    return [(sx - this.cssW / 2 - this.pan.x) / this.scale + this.centerWorld.x,
      -(sy - this.cssH / 2 - this.pan.y) / this.scale + this.centerWorld.y];
  }

  zoomAt(sx, sy, factor) {
    const [wx, wy] = this.screenToWorld(sx, sy);
    this.zoom = Math.min(12, Math.max(0.3, this.zoom * factor));
    const [nx, ny] = this.worldToScreen(wx, wy);
    this.pan.x += sx - nx;
    this.pan.y += sy - ny;
  }

  panBy(dx, dy) {
    this.pan.x += dx;
    this.pan.y += dy;
  }

  /* ------------------------------------------------------------------ */
  /* 主渲染                                                              */
  /* ------------------------------------------------------------------ */

  /**
   * @param {object} frame
   * @param {number} frame.t 仿真时间（用于动画/轨迹淡出）
   * @param {Array} frame.dogs [{pos,heading,velBody,contact,mobilityOk}]
   */
  render(frame = {}) {
    const ctx = this.ctx;
    if (!ctx) return;
    this._lastFrame = frame;
    this.animT = Number.isFinite(frame.t) ? frame.t : performance.now() / 1000;
    ctx.save();
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.cssW, this.cssH);
    this.drawBackdrop();
    if (!this.arena) {
      ctx.restore();
      return;
    }
    if (this.options.grid) this.drawGrid();
    this.drawArenaFill();
    if (this.options.danger) this.drawDangerBand();
    this.drawBoundary();
    if (this.options.fov) this.drawFovs(frame.dogs || []);
    if (frame.trails && this.options.trails) this.drawTrails(frame.trails);
    if (this.options.spawns && frame.spawns) this.drawSpawns(frame.spawns);
    if (this.options.believed && frame.believed) this.drawBelieved(frame.dogs || [], frame.believed);
    if (this.options.events && frame.events) this.drawEventMarkers(frame.events);
    this.drawDogs(frame.dogs || [], frame);
    if (frame.editor) this.drawEditor(frame.editor);
    this.drawScaleBar();
    if (this.options.axes) this.drawCompass();
    ctx.restore();
  }

  drawBackdrop() {
    const ctx = this.ctx;
    const g = ctx.createRadialGradient(this.cssW * 0.5, this.cssH * 0.4, 40, this.cssW * 0.5, this.cssH * 0.5, Math.max(this.cssW, this.cssH) * 0.75);
    g.addColorStop(0, '#0b1420');
    g.addColorStop(1, '#060a10');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, this.cssW, this.cssH);
    // 细密点阵背景，增强工程感
    ctx.save();
    ctx.fillStyle = 'rgba(90,140,180,0.07)';
    for (let y = 12; y < this.cssH; y += 24) {
      for (let x = 12; x < this.cssW; x += 24) {
        ctx.fillRect(x, y, 1, 1);
      }
    }
    ctx.restore();
  }

  drawGrid() {
    const ctx = this.ctx;
    const step = 0.5;
    const [wx0, wy0] = this.screenToWorld(0, this.cssH);
    const [wx1, wy1] = this.screenToWorld(this.cssW, 0);
    ctx.save();
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(88,138,178,0.10)';
    ctx.beginPath();
    for (let x = Math.ceil(wx0 / step) * step; x <= wx1; x += step) {
      const [sx] = this.worldToScreen(x, 0);
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, this.cssH);
    }
    for (let y = Math.ceil(wy0 / step) * step; y <= wy1; y += step) {
      const [, sy] = this.worldToScreen(0, y);
      ctx.moveTo(0, sy);
      ctx.lineTo(this.cssW, sy);
    }
    ctx.stroke();
    // 坐标轴
    const [ox, oy] = this.worldToScreen(0, 0);
    ctx.strokeStyle = 'rgba(120,180,220,0.18)';
    ctx.beginPath();
    ctx.moveTo(ox, 0);
    ctx.lineTo(ox, this.cssH);
    ctx.moveTo(0, oy);
    ctx.lineTo(this.cssW, oy);
    ctx.stroke();
    ctx.restore();
  }

  tracePolygon(poly) {
    const ctx = this.ctx;
    ctx.beginPath();
    poly.forEach(([x, y], i) => {
      const [sx, sy] = this.worldToScreen(x, y);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    ctx.closePath();
  }

  traceRoundedPolygon(poly, radius = 0.06) {
    // 用二次贝塞尔把尖角略微圆滑，视觉更精致
    const ctx = this.ctx;
    const pts = poly.map(([x, y]) => this.worldToScreen(x, y));
    const rpx = Math.max(2, radius * this.scale);
    ctx.beginPath();
    const n = pts.length;
    for (let i = 0; i < n; i += 1) {
      const prev = pts[(i - 1 + n) % n];
      const cur = pts[i];
      const next = pts[(i + 1) % n];
      const d1 = Math.hypot(cur[0] - prev[0], cur[1] - prev[1]) || 1;
      const d2 = Math.hypot(next[0] - cur[0], next[1] - cur[1]) || 1;
      const r1 = Math.min(rpx, d1 / 2.5);
      const r2 = Math.min(rpx, d2 / 2.5);
      const p1 = [cur[0] + ((prev[0] - cur[0]) / d1) * r1, cur[1] + ((prev[1] - cur[1]) / d1) * r1];
      const p2 = [cur[0] + ((next[0] - cur[0]) / d2) * r2, cur[1] + ((next[1] - cur[1]) / d2) * r2];
      if (i === 0) ctx.moveTo(p1[0], p1[1]);
      else ctx.lineTo(p1[0], p1[1]);
      ctx.quadraticCurveTo(cur[0], cur[1], p2[0], p2[1]);
    }
    ctx.closePath();
  }

  drawArenaFill() {
    const ctx = this.ctx;
    const poly = this.arena.polygon;
    const [x0, y0, x1, y1] = bounds(poly);
    const [, topY] = this.worldToScreen(0, y1);
    const [, bottomY] = this.worldToScreen(0, y0);
    const grad = ctx.createLinearGradient(0, topY, 0, bottomY);
    grad.addColorStop(0, 'rgba(20,56,82,0.88)');
    grad.addColorStop(0.55, 'rgba(13,38,58,0.92)');
    grad.addColorStop(1, 'rgba(8,22,34,0.96)');
    ctx.save();
    this.traceRoundedPolygon(poly, 0.07);
    ctx.fillStyle = grad;
    ctx.shadowColor = 'rgba(56,189,248,0.28)';
    ctx.shadowBlur = 28;
    ctx.fill();
    ctx.restore();
    // 内部十字参考线
    const c = centroid(poly);
    const [cx, cy] = this.worldToScreen(c[0], c[1]);
    ctx.save();
    ctx.strokeStyle = 'rgba(120,190,230,0.10)';
    ctx.setLineDash([4, 6]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx - 18, cy);
    ctx.lineTo(cx + 18, cy);
    ctx.moveTo(cx, cy - 18);
    ctx.lineTo(cx, cy + 18);
    ctx.stroke();
    ctx.restore();
    void x0;
    void x1;
  }

  drawDangerBand() {
    const ctx = this.ctx;
    const poly = this.arena.polygon;
    const inner = offsetPolygonInward(poly, 0.3);
    const drawInnerPath = () => {
      ctx.beginPath();
      inner.forEach(([x, y], i) => {
        const [sx, sy] = this.worldToScreen(x, y);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
    };
    // 0.3m 危险带：外多边形 + 内偏移多边形做环形填充
    ctx.save();
    this.traceRoundedPolygon(poly, 0.05);
    drawInnerPath();
    ctx.fillStyle = 'rgba(251,146,60,0.10)';
    ctx.fill('evenodd');
    // 危险带内边界：虚线
    ctx.save();
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(251,191,36,0.42)';
    ctx.lineWidth = 1.2;
    drawInnerPath();
    ctx.stroke();
    ctx.restore();
    ctx.restore();
  }

  drawBoundary() {
    const ctx = this.ctx;
    ctx.save();
    ctx.lineJoin = 'round';
    this.traceRoundedPolygon(this.arena.polygon, 0.07);
    ctx.strokeStyle = 'rgba(125,211,252,0.95)';
    ctx.lineWidth = 2.2;
    ctx.shadowColor = 'rgba(56,189,248,0.55)';
    ctx.shadowBlur = 14;
    ctx.stroke();
    ctx.restore();
    // 顶点小圆点
    ctx.save();
    ctx.fillStyle = 'rgba(186,230,253,0.85)';
    for (const [x, y] of this.arena.polygon) {
      const [sx, sy] = this.worldToScreen(x, y);
      ctx.beginPath();
      ctx.arc(sx, sy, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  drawFovs(dogs) {
    const ctx = this.ctx;
    dogs.forEach((dog, i) => {
      const agent = this.agents[i] || {};
      const fov = Number(agent.fovDeg) || 150;
      const range = Number(agent.rangeM) || 6.0;
      if (fov >= 359.9) {
        // 全向感知：画淡圆
        const [sx, sy] = this.worldToScreen(dog.pos[0], dog.pos[1]);
        const r = range * this.scale;
        const grad = ctx.createRadialGradient(sx, sy, 0, sx, sy, r);
        grad.addColorStop(0, `rgba(${i === 0 ? '56,189,248' : '251,146,60'},0.10)`);
        grad.addColorStop(1, `rgba(${i === 0 ? '56,189,248' : '251,146,60'},0)`);
        ctx.save();
        this.traceRoundedPolygon(this.arena.polygon, 0.07);
        ctx.clip();
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(sx, sy, r, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
        return;
      }
      const half = (fov * Math.PI) / 360;
      const [sx, sy] = this.worldToScreen(dog.pos[0], dog.pos[1]);
      const r = range * this.scale;
      const base = -dog.heading;
      ctx.save();
      this.traceRoundedPolygon(this.arena.polygon, 0.07);
      ctx.clip();
      const grad = ctx.createRadialGradient(sx, sy, 0, sx, sy, r);
      const rgb = i === 0 ? '56,189,248' : '251,146,60';
      grad.addColorStop(0, `rgba(${rgb},0.115)`);
      grad.addColorStop(0.55, `rgba(${rgb},0.035)`);
      grad.addColorStop(1, `rgba(${rgb},0.005)`);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.arc(sx, sy, r, base - half, base + half);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
      // 视野边缘线
      ctx.strokeStyle = `rgba(${rgb},0.22)`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      const e1 = base - half;
      const e2 = base + half;
      ctx.lineTo(sx + Math.cos(e1) * r, sy + Math.sin(e1) * r);
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + Math.cos(e2) * r, sy + Math.sin(e2) * r);
      ctx.stroke();
      // 量程弧线
      ctx.strokeStyle = `rgba(${rgb},0.20)`;
      ctx.setLineDash([3, 5]);
      ctx.beginPath();
      ctx.arc(sx, sy, Math.min(r, Math.max(this.cssW, this.cssH) * 1.5), base - half, base + half);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    });
  }

  drawTrails(trails) {
    const ctx = this.ctx;
    const colors = ['56,189,248', '251,146,60'];
    trails.forEach((trail, i) => {
      if (!Array.isArray(trail) || trail.length < 2) return;
      const rgb = colors[i] || colors[0];
      const n = trail.length;
      const screen = trail.map(([x, y]) => this.worldToScreen(x, y));
      ctx.save();
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.lineWidth = Math.max(1.6, 0.042 * this.scale);
      // 三层连续描边实现“由淡到浓”的尾迹渐隐（单一路径避免分段造成串珠感）
      const layers = [
        [0, 0.13],
        [Math.floor(n * 0.55), 0.24],
        [Math.floor(n * 0.8), 0.42],
      ];
      for (const [start, alpha] of layers) {
        if (n - start < 2) continue;
        ctx.strokeStyle = `rgba(${rgb},${alpha})`;
        ctx.beginPath();
        for (let k = start; k < n; k += 1) {
          const [px, py] = screen[k];
          if (k === start) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.restore();
    });
  }

  drawSpawns(spawns) {
    const ctx = this.ctx;
    const colors = TEAM_COLORS;
    spawns.forEach((spawn, i) => {
      if (!Array.isArray(spawn)) return;
      const [sx, sy] = this.worldToScreen(spawn[0], spawn[1]);
      const color = colors[i] || colors[0];
      ctx.save();
      ctx.strokeStyle = color.main;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(10, 0.22 * this.scale), 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = color.main;
      ctx.font = '600 11px "Cascadia Code", Consolas, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(color.name, sx, sy - Math.max(14, 0.28 * this.scale));
      ctx.restore();
    });
  }

  drawBelieved(dogs, believed) {
    const ctx = this.ctx;
    dogs.forEach((dog, i) => {
      const b = believed[i];
      if (!Array.isArray(b) || b.length < 3) return;
      const color = TEAM_COLORS[i] || TEAM_COLORS[0];
      const [tx, ty] = this.worldToScreen(dog.pos[0], dog.pos[1]);
      const [bx, by] = this.worldToScreen(b[0], b[1]);
      ctx.save();
      // 真实 ↔ 认知 误差连线
      ctx.strokeStyle = `${color.soft}0.55)`;
      ctx.setLineDash([3, 4]);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(tx, ty);
      ctx.lineTo(bx, by);
      ctx.stroke();
      // 认知位置：虚线圈 + 朝向
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = `${color.soft}0.85)`;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(bx, by, Math.max(7, 0.075 * this.scale), 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx + Math.cos(-b[2]) * Math.max(12, 0.13 * this.scale), by + Math.sin(-b[2]) * Math.max(12, 0.13 * this.scale));
      ctx.stroke();
      ctx.fillStyle = `${color.soft}0.9)`;
      ctx.font = '500 10px "Microsoft YaHei", system-ui, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(`认知 ${color.name}`, bx, by - Math.max(12, 0.09 * this.scale));
      // 误差数值
      const err = Math.hypot(dog.pos[0] - b[0], dog.pos[1] - b[1]);
      if (this.scale > 55) {
        ctx.fillStyle = 'rgba(148,163,184,0.9)';
        ctx.font = '500 9px "Cascadia Code", Consolas, monospace';
        ctx.fillText(`Δ${err.toFixed(2)}m`, (tx + bx) / 2, (ty + by) / 2 - 4);
      }
      ctx.restore();
    });
  }

  drawEventMarkers(events) {
    const ctx = this.ctx;
    const now = this.animT;
    for (const ev of events) {
      const pos = ev.pos || (ev.data && ev.data.pos);
      if (!Array.isArray(pos) || pos.length < 2) continue;
      const age = now - Number(ev.t || 0);
      if (age > 8 && !['round_end', 'match_end', 'contact', 'out'].includes(ev.type)) continue;
      const [sx, sy] = this.worldToScreen(pos[0], pos[1]);
      const color = EVENT_COLORS[ev.type] || '#94a3b8';
      ctx.save();
      ctx.translate(sx, sy);
      ctx.fillStyle = color;
      ctx.strokeStyle = 'rgba(5,10,16,0.9)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(0, -7);
      ctx.lineTo(7, 0);
      ctx.lineTo(0, 7);
      ctx.lineTo(-7, 0);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      if (age < 2.4) {
        const pulse = 1 + age * 1.6;
        ctx.strokeStyle = rgbaFromHex(color, Math.max(0, 0.8 - age / 3));
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(0, 0, 8 * pulse, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }
  }

  roundRectPath(x, y, w, h, r) {
    const ctx = this.ctx;
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
  }

  drawDogs(dogs, frame) {
    dogs.forEach((dog, i) => this.drawDog(dog, i, frame));
  }

  drawDog(dog, index, frame) {
    const ctx = this.ctx;
    if (!dog || !dog.pos) return;
    const color = TEAM_COLORS[index] || TEAM_COLORS[0];
    const [sx, sy] = this.worldToScreen(dog.pos[0], dog.pos[1]);
    const scale = this.scale;
    const speed = Math.hypot(dog.velBody?.[0] || 0, dog.velBody?.[1] || 0);
    const bodyL = Math.max(16, 0.61 * scale);
    const bodyW = Math.max(10, 0.37 * scale);
    const contact = Boolean(dog.contact);
    const alive = dog.mobilityOk !== false;

    // 地面阴影/光晕
    ctx.save();
    const glow = ctx.createRadialGradient(sx, sy, 0, sx, sy, bodyL * 0.95);
    glow.addColorStop(0, `${color.soft}${contact ? 0.5 : 0.3})`);
    glow.addColorStop(1, `${color.soft}0)`);
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(sx, sy, bodyL * 0.95, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    ctx.save();
    ctx.translate(sx, sy);
    ctx.rotate(-dog.heading);

    // 四腿（俯视风格动画）
    const phase = this.animT * (5.5 + speed * 4.5) + index * 1.9;
    const stride = Math.min(1, speed / 1.1) * 0.075 * scale + 1.2;
    const legPositions = [
      [1, 1],
      [1, -1],
      [-1, 1],
      [-1, -1],
    ];
    ctx.strokeStyle = color.dark;
    ctx.lineCap = 'round';
    ctx.lineWidth = Math.max(2.4, 0.032 * scale);
    legPositions.forEach(([side, lateral], li) => {
      const swing = Math.sin(phase + li * (Math.PI / 2)) * stride;
      const hipX = side * bodyL * 0.3;
      const hipY = lateral * bodyW * 0.38;
      const kneeX = hipX + swing * 0.45;
      const kneeY = lateral * bodyW * 0.52;
      const footX = hipX + swing;
      const footY = lateral * bodyW * 0.78;
      ctx.beginPath();
      ctx.moveTo(hipX, hipY);
      ctx.lineTo(kneeX, kneeY);
      ctx.lineTo(footX, footY);
      ctx.stroke();
      ctx.fillStyle = color.main;
      ctx.beginPath();
      ctx.arc(footX, footY, Math.max(1.5, 0.018 * scale), 0, Math.PI * 2);
      ctx.fill();
    });

    // 机身（胶囊）
    ctx.save();
    const grad = ctx.createLinearGradient(0, -bodyW / 2, 0, bodyW / 2);
    grad.addColorStop(0, color.main);
    grad.addColorStop(0.5, color.dark);
    grad.addColorStop(1, color.main);
    this.roundRectPath(-bodyL / 2, -bodyW / 2, bodyL, bodyW, bodyW * 0.42);
    ctx.fillStyle = grad;
    ctx.shadowColor = color.main;
    ctx.shadowBlur = 14;
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = 'rgba(6,14,22,0.85)';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    // 机身中线 + 头部相机
    ctx.strokeStyle = 'rgba(6,14,22,0.5)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(-bodyL * 0.34, 0);
    ctx.lineTo(bodyL * 0.3, 0);
    ctx.stroke();
    ctx.fillStyle = 'rgba(6,14,22,0.85)';
    this.roundRectPath(bodyL * 0.24, -bodyW * 0.22, bodyL * 0.2, bodyW * 0.44, bodyW * 0.16);
    ctx.fill();
    ctx.fillStyle = contact ? '#fca5a5' : '#e2f4ff';
    ctx.beginPath();
    ctx.arc(bodyL * 0.37, 0, Math.max(1.6, 0.016 * scale), 0, Math.PI * 2);
    ctx.fill();
    // 方向箭头
    ctx.fillStyle = 'rgba(240,250,255,0.92)';
    ctx.beginPath();
    ctx.moveTo(bodyL * 0.62, 0);
    ctx.lineTo(bodyL * 0.46, -bodyW * 0.17);
    ctx.lineTo(bodyL * 0.46, bodyW * 0.17);
    ctx.closePath();
    ctx.fill();
    ctx.restore();

    // 碰撞胶囊轮廓（调试）
    if (this.options.capsules) {
      ctx.save();
      ctx.strokeStyle = `${color.soft}0.9)`;
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.4;
      const hl = Math.max(0, 0.5 * (0.61 - 0.37)) * scale;
      const r = 0.185 * scale;
      ctx.beginPath();
      ctx.arc(hl, 0, r, -Math.PI / 2, Math.PI / 2);
      ctx.lineTo(-hl, r);
      ctx.arc(-hl, 0, r, Math.PI / 2, (Math.PI * 3) / 2);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();
    }

    // 接触/失效提示
    if (contact) {
      ctx.save();
      ctx.strokeStyle = 'rgba(248,113,113,0.95)';
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(0, 0, bodyL * 0.72, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
    if (!alive) {
      ctx.save();
      ctx.strokeStyle = 'rgba(248,113,113,0.9)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(-bodyL * 0.4, -bodyL * 0.4);
      ctx.lineTo(bodyL * 0.4, bodyL * 0.4);
      ctx.moveTo(bodyL * 0.4, -bodyL * 0.4);
      ctx.lineTo(-bodyL * 0.4, bodyL * 0.4);
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();

    // 屏幕空间标签
    if (this.options.labels) {
      const names = frame?.labels || [];
      const label = names[index] || color.name;
      ctx.save();
      ctx.font = '600 11px "Microsoft YaHei", system-ui, sans-serif';
      ctx.textAlign = 'center';
      const text = `${label}`;
      const width = ctx.measureText(text).width + 14;
      const top = sy - bodyW / 2 - 22;
      this.roundRectPath(sx - width / 2, top, width, 17, 5);
      ctx.fillStyle = 'rgba(5,12,20,0.78)';
      ctx.fill();
      ctx.strokeStyle = `${color.soft}0.6)`;
      ctx.lineWidth = 1;
      ctx.stroke();
      ctx.fillStyle = color.main;
      ctx.fillText(text, sx, top + 12.5);
      // 速度
      const velText = `${speed.toFixed(2)} m/s`;
      ctx.font = '500 9px "Cascadia Code", Consolas, monospace';
      ctx.fillStyle = 'rgba(203,213,225,0.85)';
      ctx.fillText(velText, sx, top + 28);
      ctx.restore();
    }
  }

  drawEditor(editor) {
    const ctx = this.ctx;
    const verts = editor.vertices || [];
    if (!verts.length) return;
    // 编辑中的多边形
    ctx.save();
    if (verts.length >= 3) {
      ctx.beginPath();
      verts.forEach(([x, y], i) => {
        const [sx, sy] = this.worldToScreen(x, y);
        if (i === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.closePath();
      ctx.fillStyle = 'rgba(56,189,248,0.09)';
      ctx.fill();
    }
    ctx.beginPath();
    verts.forEach(([x, y], i) => {
      const [sx, sy] = this.worldToScreen(x, y);
      if (i === 0) ctx.moveTo(sx, sy);
      else ctx.lineTo(sx, sy);
    });
    if (verts.length >= 3) ctx.closePath();
    ctx.strokeStyle = editor.valid === false ? 'rgba(248,113,113,0.95)' : 'rgba(125,211,252,0.9)';
    ctx.lineWidth = 2;
    ctx.setLineDash(editor.valid === false ? [6, 5] : []);
    ctx.stroke();
    ctx.setLineDash([]);

    // 边中点新增提示
    if (!editor.dragging) {
      ctx.fillStyle = 'rgba(148,197,235,0.5)';
      for (let i = 0; i < verts.length; i += 1) {
        const a = verts[i];
        const b = verts[(i + 1) % verts.length];
        const [mx, my] = this.worldToScreen((a[0] + b[0]) / 2, (a[1] + b[1]) / 2);
        ctx.beginPath();
        ctx.arc(mx, my, 2.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    // 顶点手柄
    verts.forEach(([x, y], i) => {
      const [sx, sy] = this.worldToScreen(x, y);
      const selected = editor.selected === i;
      const hovered = editor.hover === i;
      ctx.beginPath();
      ctx.arc(sx, sy, selected || hovered ? 7.5 : 5.5, 0, Math.PI * 2);
      ctx.fillStyle = selected ? '#fbbf24' : hovered ? '#7dd3fc' : 'rgba(226,244,255,0.92)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(6,14,22,0.9)';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.fillStyle = 'rgba(203,225,240,0.95)';
      ctx.font = '600 10px "Cascadia Code", Consolas, monospace';
      ctx.textAlign = 'left';
      ctx.fillText(String(i + 1), sx + 9, sy - 8);
    });
    // 鼠标吸附位置十字
    if (editor.cursor) {
      const [cx, cy] = this.worldToScreen(editor.cursor[0], editor.cursor[1]);
      ctx.strokeStyle = 'rgba(251,191,36,0.8)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(cx - 7, cy);
      ctx.lineTo(cx + 7, cy);
      ctx.moveTo(cx, cy - 7);
      ctx.lineTo(cx, cy + 7);
      ctx.stroke();
    }
    ctx.restore();
  }

  drawScaleBar() {
    const ctx = this.ctx;
    const candidates = [0.25, 0.5, 1, 2, 5];
    let meters = candidates[0];
    for (const m of candidates) {
      if (m * this.scale >= 64) {
        meters = m;
        break;
      }
      meters = m;
    }
    const px = meters * this.scale;
    const x0 = 18;
    const y0 = this.cssH - 22;
    ctx.save();
    ctx.fillStyle = 'rgba(5,12,20,0.7)';
    this.roundRectPath(x0 - 8, y0 - 17, px + 70, 26, 5);
    ctx.fill();
    ctx.strokeStyle = 'rgba(148,197,235,0.55)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x0 + px, y0);
    ctx.moveTo(x0, y0 - 4);
    ctx.lineTo(x0, y0 + 4);
    ctx.moveTo(x0 + px, y0 - 4);
    ctx.lineTo(x0 + px, y0 + 4);
    ctx.stroke();
    ctx.fillStyle = 'rgba(203,225,240,0.92)';
    ctx.font = '500 11px "Cascadia Code", Consolas, monospace';
    ctx.textAlign = 'left';
    ctx.fillText(`${meters} m`, x0 + px + 8, y0 + 4);
    ctx.restore();
  }

  drawCompass() {
    const ctx = this.ctx;
    const x = this.cssW - 34;
    const y = 30;
    ctx.save();
    ctx.translate(x, y);
    ctx.strokeStyle = 'rgba(148,197,235,0.5)';
    ctx.fillStyle = 'rgba(203,225,240,0.75)';
    ctx.lineWidth = 1.2;
    ctx.font = '500 9px "Cascadia Code", Consolas, monospace';
    ctx.textAlign = 'center';
    // +x
    ctx.beginPath();
    ctx.moveTo(-14, 0);
    ctx.lineTo(14, 0);
    ctx.moveTo(14, 0);
    ctx.lineTo(10, -3);
    ctx.moveTo(14, 0);
    ctx.lineTo(10, 3);
    ctx.stroke();
    ctx.fillText('+x', 20, 12);
    // +y
    ctx.beginPath();
    ctx.moveTo(0, 14);
    ctx.lineTo(0, -14);
    ctx.moveTo(0, -14);
    ctx.lineTo(-3, -10);
    ctx.moveTo(0, -14);
    ctx.lineTo(3, -10);
    ctx.stroke();
    ctx.restore();
  }
}

export { TEAM_COLORS, EVENT_COLORS };

/**
 * 场地视图：预设库 + 自定义多边形编辑器（拖拽顶点、增删点、平移缩放、吸附、校验、保存）。
 */

import { $, $$, esc, fmtNum, toast, confirmDialog, icon } from '../ui.js';
import { state, saveLabConfig } from '../state.js';
import { api } from '../api.js';
import { ArenaRenderer } from '../renderer.js';
import {
  polygonArea, polygonPerimeter, polygonInradius, validatePolygon, ensureCCW,
  nearestEdge, snapValue, centroid, bounds,
} from '../geometry.js';
import { emptyState } from '../widgets.js';

const SNAP_STEPS = [0.1, 0.25, 0.5];

export class ArenaView {
  constructor(app) {
    this.app = app;
    this.id = 'arena';
    this.title = '场地';
    this.els = {};
    this.renderer = null;
    this.vertices = [];
    this.selected = -1;
    this.hover = -1;
    this.dragging = false;
    this.panning = false;
    this.panStart = null;
    this.snap = false;
    this.snapStep = 0.25;
    this.grid = true;
    this.history = [];
    this.currentArenaId = 'draft';
    this.name = '自定义场地 1';
    this.description = '';
    this.active = false;
    this.raf = null;
    this.lastPointer = null;
    this._onKeyDown = (ev) => this.handleKey(ev);
  }

  /* ================================================================== */

  mount(root) {
    const arenaList = state.meta?.arenas || [];
    root.innerHTML = `
      <div class="view view-arena">
        <section class="panel arena-editor-panel">
          <div class="panel-head">
            <h3>${icon('arena', 14)} 多边形场地编辑器</h3>
            <div class="toolbar">
              <button class="btn btn-sm" id="a-fit" title="适配视图">适配</button>
              <button class="btn btn-sm" id="a-add" title="在最后一条边添加顶点">${icon('plus', 12)} 顶点</button>
              <button class="btn btn-sm" id="a-del" title="删除选中的顶点">${icon('trash', 12)} 删除</button>
              <button class="btn btn-sm" id="a-undo" title="撤销">撤销</button>
              <button class="btn btn-sm btn-ghost" id="a-clear" title="清空为三角形">清空</button>
              <label class="chk"><input type="checkbox" id="a-grid" checked>网格</label>
              <label class="chk"><input type="checkbox" id="a-snap">吸附</label>
              <select class="input input-xs mono" id="a-snap-step" title="吸附步长">
                ${SNAP_STEPS.map((s) => `<option value="${s}" ${s === this.snapStep ? 'selected' : ''}>${s}m</option>`).join('')}
              </select>
            </div>
          </div>
          <div class="canvas-wrap" id="a-canvas-wrap">
            <canvas id="arena-editor-canvas"></canvas>
            <div class="canvas-overlay canvas-tl">
              <span class="canvas-chip">编辑模式</span>
              <span class="canvas-chip subtle" id="a-mode-hint">拖拽顶点</span>
            </div>
            <div class="canvas-overlay canvas-bl">
              <div class="editor-tip">拖拽顶点 · 双击边添加顶点 · 右键删除顶点 · 滚轮缩放 · 空白处拖拽平移</div>
            </div>
          </div>
          <div class="arena-stats" id="a-stats"></div>
        </section>
        <aside class="arena-side">
          <section class="panel">
            <div class="panel-head"><h3>${icon('save', 13)} 场地信息</h3><span id="a-valid" class="badge tone-ok">简单多边形</span></div>
            <div class="panel-body form-stack">
              <label class="field"><span>名称</span><input class="input" id="a-name" maxlength="40" value="${esc(this.name)}"></label>
              <label class="field"><span>描述（可选）</span><input class="input" id="a-desc" maxlength="120" value="${esc(this.description)}"></label>
              <div class="btn-row">
                <button class="btn btn-primary btn-sm" id="a-save">${icon('save', 13)} 保存到场库</button>
                <button class="btn btn-sm" id="a-start">${icon('bolt', 13)} 用此场地开战</button>
              </div>
              <div class="muted small" id="a-save-hint">保存后可在策略实验室与锦标赛中选择。</div>
            </div>
          </section>
          <section class="panel grow">
            <div class="panel-head"><h3>${icon('layers', 13)} 场地库</h3><span class="muted small" id="a-count"></span></div>
            <div class="panel-body scroll-y" id="a-library"></div>
          </section>
        </aside>
      </div>`;

    this.els = {
      root,
      canvas: $('#arena-editor-canvas', root),
      wrap: $('#a-canvas-wrap', root),
      stats: $('#a-stats', root),
      valid: $('#a-valid', root),
      name: $('#a-name', root),
      desc: $('#a-desc', root),
      saveHint: $('#a-save-hint', root),
      library: $('#a-library', root),
      count: $('#a-count', root),
      modeHint: $('#a-mode-hint', root),
    };

    this.renderer = new ArenaRenderer(this.els.canvas);
    this.renderer.options.labels = false;
    this.renderer.options.fov = false;
    this.renderer.options.trails = false;
    this.renderer.options.events = false;
    this.renderer.attach();
    this.renderer.setOptions({ grid: true, danger: true, believed: false, capsules: false, spawns: false });
    this.bindCanvas();
    this.bindControls();
    this.queue = null;
    this.lastPointer = null;

    // 初始加载：优先 lshape（演示画面更丰富），否则列表第一个
    const initial =
      arenaList.find((a) => a.id === 'lshape') ||
      arenaList.find((a) => a.id === state.lab?.arenaId) ||
      arenaList[0];
    if (initial) this.loadArena(initial);
    else this.setDraft([[ -2, -1.5 ], [ 2, -1.5 ], [ 2, 1.5 ], [ -2, 1.5 ]]);
    this.renderLibrary();
  }

  /* ================================================================== */

  activate() {
    this.active = true;
    this.renderer?.attach();
    window.addEventListener('keydown', this._onKeyDown);
    this.loop();
  }

  deactivate() {
    this.active = false;
    window.removeEventListener('keydown', this._onKeyDown);
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  loop() {
    if (this.raf) return;
    const tick = () => {
      if (!this.active) return;
      this.render();
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  render() {
    if (!this.renderer) return;
    const arena = { id: this.currentArenaId, name: this.name, polygon: this.vertices };
    this.renderer.arena = arena;
    this.renderer.options.grid = this.grid;
    this.renderer.options.danger = true;
    this.renderer.render({
      t: 0,
      dogs: [],
      editor: {
        vertices: this.vertices,
        selected: this.selected,
        hover: this.hover,
        valid: this.validation()?.ok !== false,
        dragging: this.dragging,
        cursor: this.lastPointer ? this.renderer.screenToWorld(this.lastPointer[0], this.lastPointer[1]) : null,
      },
    });
  }

  /* ================================================================== */

  bindControls() {
    const { els } = this;
    $('#a-fit', els.root)?.addEventListener('click', () => this.renderer.fit());
    $('#a-add', els.root)?.addEventListener('click', () => this.addVertex());
    $('#a-del', els.root)?.addEventListener('click', () => this.deleteSelected());
    $('#a-undo', els.root)?.addEventListener('click', () => this.undo());
    $('#a-clear', els.root)?.addEventListener('click', () => {
      this.pushHistory();
      this.vertices = [[-2, -1.5], [2, -1.5], [2, 1.5], [-2, 1.5]];
      this.selected = -1;
      this.currentArenaId = 'draft';
      this.afterVerticesChanged(true);
    });
    $('#a-grid', els.root)?.addEventListener('change', (ev) => {
      this.grid = ev.target.checked;
    });
    $('#a-snap', els.root)?.addEventListener('change', (ev) => {
      this.snap = ev.target.checked;
      if (this.els.modeHint) this.els.modeHint.textContent = this.snap ? `吸附 ${this.snapStep}m` : '自由拖拽';
    });
    $('#a-snap-step', els.root)?.addEventListener('change', (ev) => {
      this.snapStep = Number(ev.target.value) || 0.25;
      if (this.els.modeHint) this.els.modeHint.textContent = this.snap ? `吸附 ${this.snapStep}m` : '自由拖拽';
    });
    els.name?.addEventListener('input', () => {
      this.name = els.name.value.trim() || '未命名场地';
    });
    els.desc?.addEventListener('input', () => {
      this.description = els.desc.value;
    });
    $('#a-save', els.root)?.addEventListener('click', () => this.saveArena());
    $('#a-start', els.root)?.addEventListener('click', () => this.startBattle());
    els.library?.addEventListener('click', (ev) => {
      const btn = ev.target.closest('[data-arena-action]');
      const card = ev.target.closest('[data-arena-id]');
      if (!card) return;
      const arenaId = card.dataset.arenaId;
      const arena = (state.meta?.arenas || []).find((a) => a.id === arenaId);
      if (btn) {
        const action = btn.dataset.arenaAction;
        if (action === 'edit') this.loadArena(arena);
        else if (action === 'fight' && arena) this.fightArena(arena);
        else if (action === 'delete' && arena) this.deleteArena(arena);
        return;
      }
      if (arena) this.loadArena(arena);
    });
  }

  bindCanvas() {
    const canvas = this.els.canvas;
    if (!canvas) return;
    canvas.addEventListener('pointerdown', (ev) => this.onPointerDown(ev));
    canvas.addEventListener('pointermove', (ev) => this.onPointerMove(ev));
    canvas.addEventListener('pointerup', (ev) => this.onPointerUp(ev));
    canvas.addEventListener('pointerleave', () => {
      this.hover = -1;
      this.dragging = false;
      this.panning = false;
      this.lastPointer = null;
    });
    canvas.addEventListener('dblclick', (ev) => this.onDoubleClick(ev));
    canvas.addEventListener('contextmenu', (ev) => this.onContextMenu(ev));
    canvas.addEventListener(
      'wheel',
      (ev) => {
        ev.preventDefault();
        const rect = canvas.getBoundingClientRect();
        const factor = ev.deltaY < 0 ? 1.12 : 1 / 1.12;
        this.renderer.zoomAt(ev.clientX - rect.left, ev.clientY - rect.top, factor);
      },
      { passive: false }
    );
  }

  pointerPos(ev) {
    const rect = this.els.canvas.getBoundingClientRect();
    return [ev.clientX - rect.left, ev.clientY - rect.top];
  }

  hitVertex(sx, sy) {
    for (let i = 0; i < this.vertices.length; i += 1) {
      const [vx, vy] = this.renderer.worldToScreen(this.vertices[i][0], this.vertices[i][1]);
      if (Math.hypot(vx - sx, vy - sy) <= 11) return i;
    }
    return -1;
  }

  onPointerDown(ev) {
    if (ev.button !== 0) return;
    const [sx, sy] = this.pointerPos(ev);
    this.lastPointer = [sx, sy];
    const hit = this.hitVertex(sx, sy);
    if (hit >= 0) {
      this.pushHistory();
      this.selected = hit;
      this.dragging = true;
      this.els.canvas.setPointerCapture?.(ev.pointerId);
      this.els.canvas.classList.add('grabbing');
      return;
    }
    this.panning = true;
    this.panStart = { sx, sy, pan: { ...this.renderer.pan } };
    this.els.canvas.setPointerCapture?.(ev.pointerId);
    this.els.canvas.classList.add('grabbing');
  }

  onPointerMove(ev) {
    const [sx, sy] = this.pointerPos(ev);
    this.lastPointer = [sx, sy];
    if (this.dragging && this.selected >= 0) {
      let [wx, wy] = this.renderer.screenToWorld(sx, sy);
      if (this.snap) {
        wx = snapValue(wx, this.snapStep);
        wy = snapValue(wy, this.snapStep);
      }
      this.vertices[this.selected] = [Math.round(wx * 1000) / 1000, Math.round(wy * 1000) / 1000];
      this.afterVerticesChanged(false);
      return;
    }
    if (this.panning && this.panStart) {
      this.renderer.pan.x = this.panStart.pan.x + (sx - this.panStart.sx);
      this.renderer.pan.y = this.panStart.pan.y + (sy - this.panStart.sy);
      return;
    }
    this.hover = this.hitVertex(sx, sy);
    this.els.canvas.classList.toggle('pointing', this.hover >= 0);
  }

  onPointerUp(ev) {
    const wasDragging = this.dragging;
    this.dragging = false;
    this.panning = false;
    this.panStart = null;
    this.els.canvas.classList.remove('grabbing');
    if (this.els.canvas.hasPointerCapture?.(ev.pointerId)) {
      this.els.canvas.releasePointerCapture(ev.pointerId);
    }
    if (wasDragging) this.afterVerticesChanged(false);
  }

  onDoubleClick(ev) {
    const [sx, sy] = this.pointerPos(ev);
    const [wx, wy] = this.renderer.screenToWorld(sx, sy);
    const edge = nearestEdge(this.vertices, [wx, wy]);
    if (!edge) return;
    const [ex, ey] = this.renderer.worldToScreen(edge.point[0], edge.point[1]);
    if (Math.hypot(ex - sx, ey - sy) > 16) return;
    this.pushHistory();
    let [px, py] = edge.point;
    if (this.snap) {
      px = snapValue(px, this.snapStep);
      py = snapValue(py, this.snapStep);
    }
    this.vertices.splice(edge.index + 1, 0, [Math.round(px * 1000) / 1000, Math.round(py * 1000) / 1000]);
    this.selected = edge.index + 1;
    this.afterVerticesChanged(true);
    toast('已添加顶点');
  }

  onContextMenu(ev) {
    ev.preventDefault();
    const [sx, sy] = this.pointerPos(ev);
    const hit = this.hitVertex(sx, sy);
    if (hit >= 0) {
      this.selected = hit;
      this.deleteSelected();
    }
  }

  handleKey(ev) {
    if (!this.active) return;
    if (ev.target && ev.target.closest && ev.target.closest('input, select, textarea')) return;
    if (ev.key === 'Delete' || ev.key === 'Backspace') {
      ev.preventDefault();
      this.deleteSelected();
    } else if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
      ev.preventDefault();
      this.undo();
    } else if (ev.key === 'Escape') {
      this.selected = -1;
    }
  }

  /* ================================================================== */

  validation() {
    const res = validatePolygon(this.vertices);
    if (res.ok && this.vertices.length > 2) {
      const area = polygonArea(this.vertices);
      if (area < 0.2) return { ok: false, code: 'small', message: '场地面积过小（< 0.2 m²）' };
    }
    return res;
  }

  afterVerticesChanged(refit = false) {
    if (refit && this.vertices.length) {
      this.renderer.arena = { id: this.currentArenaId, name: this.name, polygon: this.vertices };
      this.renderer.fit();
    }
    this.updateStats();
    this.render();
  }

  updateStats() {
    const { els } = this;
    const validation = this.validation();
    const area = polygonArea(this.vertices);
    const perimeter = polygonPerimeter(this.vertices);
    const inradius = polygonInradius(this.vertices);
    const [x0, y0, x1, y1] = bounds(this.vertices);
    els.stats.innerHTML = `
      <div class="stat"><span class="stat-label">顶点数</span><span class="stat-value mono">${this.vertices.length}</span></div>
      <div class="stat"><span class="stat-label">面积</span><span class="stat-value mono">${fmtNum(area, 2)} m²</span></div>
      <div class="stat"><span class="stat-label">周长</span><span class="stat-value mono">${fmtNum(perimeter, 2)} m</span></div>
      <div class="stat"><span class="stat-label">最小内切半径</span><span class="stat-value mono">${fmtNum(inradius, 3)} m</span></div>
      <div class="stat"><span class="stat-label">包围盒</span><span class="stat-value mono">${fmtNum(x1 - x0, 2)} × ${fmtNum(y1 - y0, 2)} m</span></div>
      <div class="stat"><span class="stat-label">质心</span><span class="stat-value mono">(${fmtNum(centroid(this.vertices)[0], 2)}, ${fmtNum(centroid(this.vertices)[1], 2)})</span></div>`;
    els.valid.textContent = validation.ok ? '简单多边形 ✓' : validation.message;
    els.valid.className = `badge ${validation.ok ? 'tone-ok' : 'tone-danger'}`;
    const saveBtn = $('#a-save', els.root);
    if (saveBtn) {
      saveBtn.disabled = !validation.ok;
      saveBtn.title = validation.ok ? '' : validation.message;
    }
    const startBtn = $('#a-start', els.root);
    if (startBtn) startBtn.disabled = !validation.ok;
    if (els.saveHint && !validation.ok) {
      els.saveHint.textContent = `无法保存：${validation.message}`;
      els.saveHint.className = 'small warn-text';
    } else if (els.saveHint) {
      els.saveHint.textContent = '保存后可在策略实验室与锦标赛中选择。';
      els.saveHint.className = 'muted small';
    }
  }

  addVertex() {
    this.pushHistory();
    if (this.vertices.length >= 3) {
      const a = this.vertices[this.vertices.length - 1];
      const b = this.vertices[0];
      const nx = (a[0] + b[0]) / 2 + (b[1] - a[1]) * 0.25;
      const ny = (a[1] + b[1]) / 2 - (b[0] - a[0]) * 0.25;
      this.vertices.push([Math.round(nx * 100) / 100, Math.round(ny * 100) / 100]);
      this.selected = this.vertices.length - 1;
    } else {
      const n = this.vertices.length;
      this.vertices.push([n === 0 ? 0 : 1.5, n === 1 ? 1.2 : -1.2]);
      this.selected = this.vertices.length - 1;
    }
    this.afterVerticesChanged(true);
  }

  deleteSelected() {
    if (this.selected < 0) {
      toast('请先点击选中一个顶点', 'warn');
      return;
    }
    if (this.vertices.length <= 3) {
      toast('场地至少需要 3 个顶点', 'warn');
      return;
    }
    this.pushHistory();
    this.vertices.splice(this.selected, 1);
    this.selected = -1;
    this.afterVerticesChanged(true);
  }

  pushHistory() {
    this.history.push(JSON.stringify(this.vertices));
    if (this.history.length > 60) this.history.shift();
  }

  undo() {
    if (!this.history.length) {
      toast('没有可撤销的操作', 'info');
      return;
    }
    const prev = this.history.pop();
    try {
      const parsed = JSON.parse(prev);
      if (Array.isArray(parsed) && parsed.length >= 3) {
        this.vertices = parsed;
        this.selected = -1;
        this.afterVerticesChanged(true);
      }
    } catch (err) {
      console.warn('[lite3-arena] 撤销失败', err);
    }
  }

  setDraft(vertices, name = this.name) {
    this.vertices = ensureCCW(vertices).map((p) => [Math.round(p[0] * 1000) / 1000, Math.round(p[1] * 1000) / 1000]);
    this.currentArenaId = 'draft';
    this.name = name || '自定义场地';
    if (this.els.name) this.els.name.value = this.name;
    this.selected = -1;
    this.history = [];
    if (!this.renderer.arena) this.renderer.setArena({ id: 'draft', name: this.name, polygon: this.vertices });
    else this.renderer.arena = { id: 'draft', name: this.name, polygon: this.vertices };
    this.renderer.fit();
    this.updateStats();
    this.renderLibrary();
  }

  loadArena(arena) {
    if (!arena) return;
    this.vertices = ensureCCW(arena.polygon).map((p) => [p[0], p[1]]);
    this.currentArenaId = arena.id;
    this.name = arena.name;
    this.description = arena.description || '';
    this.selected = -1;
    this.history = [];
    if (this.els.name) this.els.name.value = arena.name;
    if (this.els.desc) this.els.desc.value = this.description;
    this.renderer.setArena(arena);
    this.updateStats();
    this.renderLibrary();
    this.render();
  }

  renderLibrary() {
    const { els } = this;
    if (!els.library) return;
    const arenas = state.meta?.arenas || [];
    els.count.textContent = `${arenas.length} 个`;
    if (!arenas.length) {
      els.library.innerHTML = emptyState('arena', '还没有场地', '可先使用编辑器绘制并保存。');
      return;
    }
    const presets = arenas.filter((a) => !String(a.id).startsWith('user_'));
    const users = arenas.filter((a) => String(a.id).startsWith('user_'));
    const card = (a) => {
      const active = a.id === this.currentArenaId;
      const area = polygonArea(a.polygon);
      const isUser = String(a.id).startsWith('user_');
      return `<div class="arena-card ${active ? 'active' : ''}" data-arena-id="${esc(a.id)}">
        <div class="arena-card-head">
          <span class="arena-card-name">${esc(a.name)}</span>
          ${isUser ? '<span class="tag">自定义</span>' : '<span class="tag tag-preset">预设</span>'}
        </div>
        <div class="arena-card-meta">
          <span>${a.polygon?.length || 0} 顶点</span><span>·</span>
          <span>${fmtNum(area, 2)} m²</span><span>·</span>
          <span>${esc(a.id)}</span>
        </div>
        ${a.description ? `<div class="arena-card-desc">${esc(a.description)}</div>` : ''}
        <div class="arena-card-actions">
          <button class="btn btn-xs" data-arena-action="edit">编辑</button>
          <button class="btn btn-xs" data-arena-action="fight">开战</button>
          ${isUser ? '<button class="btn btn-xs btn-ghost danger-text" data-arena-action="delete">删除</button>' : ''}
        </div>
      </div>`;
    };
    els.library.innerHTML = `
      ${users.length ? `<div class="library-group-title">用户自定义（${users.length}）</div>${users.map(card).join('')}` : ''}
      <div class="library-group-title">预设场地（${presets.length}）</div>
      ${presets.map(card).join('')}`;
  }

  async saveArena() {
    const validation = this.validation();
    if (!validation.ok) {
      toast(`无法保存：${validation.message}`, 'error');
      return;
    }
    const name = (this.els.name?.value || '').trim();
    if (!name) {
      toast('请填写场地名称', 'warn');
      this.els.name?.focus();
      return;
    }
    try {
      const saved = await api.saveArena({
        name,
        polygon: this.vertices.map((p) => [p[0], p[1]]),
        description: this.els.desc?.value || '',
        tags: ['user', 'custom'],
      });
      const list = state.meta.arenas || [];
      const idx = list.findIndex((a) => a.id === saved.id);
      if (idx >= 0) list[idx] = saved;
      else list.push(saved);
      this.currentArenaId = saved.id;
      this.name = saved.name;
      if (state.lab) {
        state.lab.arenaId = saved.id;
        state.lab.arenaDraft = null;
        saveLabConfig(state.lab);
      }
      this.renderLibrary();
      toast(`场地「${saved.name}」已保存（${saved.id}）`, 'success');
      if (this.els.saveHint) this.els.saveHint.textContent = `已保存：${saved.id}`;
    } catch (err) {
      toast(`保存失败：${err.message}`, 'error');
    }
  }

  async deleteArena(arena) {
    const ok = await confirmDialog('删除场地', `确定删除自定义场地「${arena.name}」吗？此操作不可撤销。`, '删除');
    if (!ok) return;
    try {
      await api.deleteArena(arena.id);
      state.meta.arenas = (state.meta.arenas || []).filter((a) => a.id !== arena.id);
      if (state.lab?.arenaId === arena.id && state.meta.arenas[0]) {
        state.lab.arenaId = state.meta.arenas[0].id;
        saveLabConfig(state.lab);
      }
      if (this.currentArenaId === arena.id && state.meta.arenas[0]) this.loadArena(state.meta.arenas[0]);
      this.renderLibrary();
      toast('场地已删除', 'success');
    } catch (err) {
      toast(`删除失败：${err.message}`, 'error');
    }
  }

  fightArena(arena) {
    if (!state.lab) return;
    state.lab.arenaId = arena.id;
    state.lab.arenaDraft = null;
    saveLabConfig(state.lab);
    state.pendingStart = true;
    this.app.go('match');
    toast(`使用场地「${arena.name}」开战`, 'success');
  }

  startBattle() {
    const validation = this.validation();
    if (!validation.ok) {
      toast(`场地无效：${validation.message}`, 'error');
      return;
    }
    if (!state.lab) return;
    const isSaved = (state.meta.arenas || []).some((a) => a.id === this.currentArenaId);
    if (isSaved) {
      state.lab.arenaId = this.currentArenaId;
      state.lab.arenaDraft = null;
    } else {
      state.lab.arenaDraft = {
        id: 'draft_custom',
        name: this.els.name?.value?.trim() || this.name || '自定义场地',
        polygon: this.vertices.map((p) => [p[0], p[1]]),
        description: this.els.desc?.value || '',
        tags: ['draft', 'custom'],
      };
    }
    saveLabConfig(state.lab);
    state.pendingStart = true;
    this.app.go('match');
    toast('已加载该场地，对局即将开始', 'success');
  }
}

export default ArenaView;

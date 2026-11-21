/**
 * 对战视图：实时 Canvas 观战 + 比分 HUD + 控制条 + 事件流 + 实时指标。
 */

import {
  $, $$, esc, fmtNum, fmtTime, icon, toast,
} from '../ui.js';
import {
  state, buildSessionBody, sessionDisplayInfo, saveLabConfig,
  strategyById, arenaById, backendInfo,
  readViewMode, saveViewMode, wantsAutostart, dogsHaveJoints,
} from '../state.js';
import { api, openStream } from '../api.js';
import { ArenaRenderer } from '../renderer.js';
import { Renderer3D } from '../renderer3d.js';
import { signedClearance } from '../geometry.js';
import {
  strategyOptions, arenaOptions, dogMetricsTable, roundsTable, resultHeadline, emptyState,
} from '../widgets.js';

const STATUS_TEXT = {
  ready: '就绪',
  running: '运行中',
  paused: '已暂停',
  round_end: '回合结束',
  match_end: '比赛结束',
};

const LAYER_OPTIONS = [
  ['grid', '网格'],
  ['danger', '危险带'],
  ['trails', '轨迹'],
  ['fov', 'FOV 视野'],
  ['believed', '认知位置'],
  ['capsules', '碰撞胶囊'],
  ['events', '事件标记'],
  ['spawns', '出生点'],
];

const LAYER_2D_ONLY = new Set(['grid', 'danger', 'believed', 'capsules', 'spawns']);

const LAYER_DEFAULTS = {
  grid: true,
  danger: true,
  trails: true,
  fov: true,
  believed: true,
  capsules: false,
  events: true,
  spawns: false,
};

const HUMAN_KEYS = {
  KeyW: { vx: 1 }, ArrowUp: { vx: 1 },
  KeyS: { vx: -1 }, ArrowDown: { vx: -1 },
  KeyA: { vy: 1 }, KeyD: { vy: -1 },
  KeyQ: { wz: 1 }, KeyE: { wz: -1 },
  ArrowLeft: { wz: 1 }, ArrowRight: { wz: -1 },
};

export class MatchView {
  constructor(app) {
    this.app = app;
    this.id = 'match';
    this.title = '对战';
    this.sessionId = null;
    this.sessionConfig = null;
    this.displayInfo = null;
    this.snapshot = null;
    this.result = null;
    this.events = [];
    this.trails = [[], []];
    this.stream = null;
    this.connState = 'idle';
    this.renderer = null;
    this.els = {};
    this.active = false;
    this.raf = null;
    this.fps = 0;
    this._lastFrameTs = 0;
    this._frameCount = 0;
    this._fpsTs = 0;
    this.pressed = new Set();
    this.inputTimer = null;
    this.lastInput = { vx: 0, vy: 0, wz: 0 };
    this.viewMode = '2d';
    this.renderer3d = null;
    this._init3dPromise = null;
    this._3dError = '';
    this._autoStartTried = false;
    this._onKeyDown = (ev) => this.handleKey(ev, true);
    this._onKeyUp = (ev) => this.handleKey(ev, false);
  }

  /* ================================================================== */
  /* DOM                                                                 */
  /* ================================================================== */

  mount(root) {
    const meta = state.meta || {};
    const lab = state.lab;
    const arenas = meta.arenas || [];
    const strategies = (meta.strategies || []).filter(() => true);
    const backends = backendInfo();
    root.innerHTML = `
      <div class="view view-match">
        <div class="match-left">
          <section class="panel match-canvas-panel">
            <div class="scoreboard" id="scoreboard">
              <div class="team-card team-a" id="team-card-a">
                <div class="team-tag">A</div>
                <div class="team-meta">
                  <span class="team-name" id="m-name-a">A 队 · 蓝</span>
                  <span class="team-strategy" id="m-strategy-a">—</span>
                </div>
                <div class="team-score mono" id="m-score-a">0</div>
              </div>
              <div class="match-center">
                <div class="round-line">
                  <span class="status-badge" id="m-status">就绪</span>
                  <span class="round-text">回合 <b id="m-round" class="mono">1</b><span class="muted">/</span><span id="m-rounds" class="mono">3</span></span>
                  <span class="round-timer-label">剩余</span>
                  <span class="match-timer mono" id="m-timer">00:00.0</span>
                </div>
                <div class="match-sub">
                  <span>仿真 t = <b id="m-sim-t" class="mono">0.0</b>s</span>
                  <span class="dot-sep">·</span>
                  <span id="m-backend-label">planar</span>
                  <span class="dot-sep">·</span>
                  <span id="m-conn" class="conn conn-idle">未连接</span>
                </div>
              </div>
              <div class="team-card team-b" id="team-card-b">
                <div class="team-tag">B</div>
                <div class="team-meta">
                  <span class="team-name" id="m-name-b">B 队 · 橙</span>
                  <span class="team-strategy" id="m-strategy-b">—</span>
                </div>
                <div class="team-score mono" id="m-score-b">0</div>
              </div>
            </div>
            <div class="canvas-wrap" id="match-canvas-wrap">
              <canvas id="match-canvas"></canvas>
              <canvas id="match-canvas-3d" class="canvas-3d hidden" aria-label="3D 视角"></canvas>
              <div class="r3d-overlay hidden" id="match-3d-overlay"></div>
              <div class="r3d-toolbar hidden" id="match-3d-toolbar">
                <div class="segmented" id="match-3d-camera">
                  <button class="seg-btn active" data-cam="overview" title="全景视角">全景</button>
                  <button class="seg-btn" data-cam="top" title="俯视视角">俯视</button>
                  <button class="seg-btn" data-cam="followA" title="跟随 A 队">跟随 A</button>
                  <button class="seg-btn" data-cam="followB" title="跟随 B 队">跟随 B</button>
                </div>
                <span class="r3d-chip hw" id="match-3d-stats"><span class="r3d-dot"></span><span id="match-3d-stats-text">3D</span></span>
              </div>
              <div class="r3d-loading hidden" id="match-3d-loading"><span class="spinner"></span>正在加载官方 Lite3 3D 模型…</div>
              <div class="r3d-error hidden" id="match-3d-error"></div>
              <div class="canvas-overlay canvas-tl">
                <div class="canvas-info" id="m-canvas-info">
                  <span class="canvas-chip" id="m-canvas-arena">—</span>
                  <span class="canvas-chip subtle" id="m-canvas-round">R1</span>
                </div>
              </div>
              <div class="canvas-overlay canvas-tr" id="m-layer-panel">
                <div class="layer-panel">
                  <div class="layer-title">${icon('layers', 12)} 图层</div>
                  <div class="layer-grid">
                    ${LAYER_OPTIONS.map(
                      ([key, label]) => `<label class="chk ${LAYER_2D_ONLY.has(key) ? 'layer-2d-only' : ''}"><input type="checkbox" data-layer="${key}" ${key === 'believed' ? 'checked' : ''}>${label}</label>`
                    ).join('')}
                  </div>
                </div>
              </div>
              <div class="canvas-empty hidden" id="match-empty"></div>
            </div>
            <div class="match-controls">
              <div class="control-row">
                <span class="control-label">新建会话</span>
                <select class="input input-sm" id="m-arena" title="场地">${arenaOptions(arenas, lab.arenaId)}</select>
                <span class="control-label">A</span>
                <select class="input input-sm" id="m-a" title="A 队策略">${strategyOptions(strategies, lab.agents[0].strategyId)}</select>
                <span class="control-label">B</span>
                <select class="input input-sm" id="m-b" title="B 队策略">${strategyOptions(strategies, lab.agents[1].strategyId)}</select>
                <span class="control-label">种子</span>
                <input class="input input-sm mono seed-input" id="m-seed" type="number" value="${esc(lab.seed)}">
                <span class="control-label">后端</span>
                <select class="input input-sm" id="m-backend" title="物理后端">
                  <option value="planar" ${lab.backend === 'planar' ? 'selected' : ''}>planar 平面</option>
                  <option value="mujoco" title="MuJoCo 内置步态是平台演示实现（非原厂步态），仅用于 3D/物理观感；策略评估请用 planar" ${lab.backend === 'mujoco' ? 'selected' : ''} ${backends.mujoco ? '' : 'disabled'}>mujoco 演示步态${backends.mujoco ? '' : '（不可用）'}</option>
                </select>
                <button class="btn btn-sm" id="m-create" title="使用左侧配置新建会话">${icon('reset', 13)} 新建</button>
                <button class="btn btn-sm btn-primary" id="m-start">${icon('play', 13)} 开始</button>
              </div>
              <div class="control-row">
                <div class="transport">
                  <button class="btn btn-sm btn-icon" id="m-pause" title="暂停 (Space)">${icon('pause', 14)}</button>
                  <button class="btn btn-sm btn-icon" id="m-step" title="单步">${icon('step', 14)}</button>
                  <button class="btn btn-sm btn-icon" id="m-reset" title="重置">${icon('reset', 14)}</button>
                </div>
                <span class="control-label">倍速</span>
                <select class="input input-sm mono" id="m-speed">
                  ${[0.25, 0.5, 1, 2, 4, 8].map((v) => `<option value="${v}" ${Number(lab.speed) === v ? 'selected' : ''}>${v.toFixed(2).replace(/0$/, '')}×</option>`).join('')}
                </select>
                <span class="control-hint" id="m-human-hint"></span>
                <span class="grow"></span>
                <div class="segmented view-mode-toggle" id="m-viewmode" title="切换 2D 俯视 / 3D 视角">
                  <button class="seg-btn" data-viewmode="2d">2D 俯视</button>
                  <button class="seg-btn" data-viewmode="3d">3D 视角</button>
                </div>
                <button class="btn btn-sm btn-ghost" id="m-fullscreen" title="全屏画布">全屏</button>
              </div>
            </div>
          </section>
        </div>
        <aside class="match-side">
          <section class="panel">
            <div class="panel-head">
              <h3>${icon('pulse', 13)} 实时指标</h3>
              <span class="muted mono small" id="m-metric-t">t=0.0s</span>
            </div>
            <div class="panel-body" id="m-live-metrics">
              <div class="empty small">等待会话数据…</div>
            </div>
          </section>
          <section class="panel event-panel">
            <div class="panel-head">
              <h3>${icon('flag', 13)} 事件流</h3>
              <span class="badge tone-info" id="m-event-count">0</span>
            </div>
            <div class="panel-body event-list" id="m-event-list">
              <div class="empty small">暂无事件</div>
            </div>
          </section>
          <section class="panel grow">
            <div class="panel-head"><h3>${icon('cpu', 13)} 会话信息</h3></div>
            <div class="panel-body" id="m-session-info">
              <div class="empty small">尚未创建会话</div>
            </div>
          </section>
        </aside>
      </div>`;

    this.els = {
      root,
      canvas: $('#match-canvas', root),
      canvas3d: $('#match-canvas-3d', root),
      overlay3d: $('#match-3d-overlay', root),
      toolbar3d: $('#match-3d-toolbar', root),
      cameraBar: $('#match-3d-camera', root),
      stats3d: $('#match-3d-stats', root),
      stats3dText: $('#match-3d-stats-text', root),
      loading3d: $('#match-3d-loading', root),
      error3d: $('#match-3d-error', root),
      layerPanel: $('#m-layer-panel', root),
      empty: $('#match-empty', root),
      status: $('#m-status', root),
      round: $('#m-round', root),
      rounds: $('#m-rounds', root),
      timer: $('#m-timer', root),
      simT: $('#m-sim-t', root),
      backendLabel: $('#m-backend-label', root),
      conn: $('#m-conn', root),
      nameA: $('#m-name-a', root),
      nameB: $('#m-name-b', root),
      strategyA: $('#m-strategy-a', root),
      strategyB: $('#m-strategy-b', root),
      scoreA: $('#m-score-a', root),
      scoreB: $('#m-score-b', root),
      teamA: $('#team-card-a', root),
      teamB: $('#team-card-b', root),
      liveMetrics: $('#m-live-metrics', root),
      metricT: $('#m-metric-t', root),
      eventList: $('#m-event-list', root),
      eventCount: $('#m-event-count', root),
      sessionInfo: $('#m-session-info', root),
      canvasInfo: $('#m-canvas-info', root),
      canvasArena: $('#m-canvas-arena', root),
      canvasRound: $('#m-canvas-round', root),
      humanHint: $('#m-human-hint', root),
      btnStart: $('#m-start', root),
      btnPause: $('#m-pause', root),
      btnStep: $('#m-step', root),
      btnReset: $('#m-reset', root),
      selArena: $('#m-arena', root),
      selA: $('#m-a', root),
      selB: $('#m-b', root),
      seed: $('#m-seed', root),
      backend: $('#m-backend', root),
      speed: $('#m-speed', root),
    };

    this.renderer = new ArenaRenderer(this.els.canvas);
    this.renderer.attach();
    this.layers = { ...(this.layers || LAYER_DEFAULTS) };
    this.renderer.setOptions(this.layers);
    $$('[data-layer]', root).forEach((input) => {
      input.checked = Boolean(this.layers[input.dataset.layer]);
      input.addEventListener('change', () => {
        this.layers[input.dataset.layer] = input.checked;
        this.renderer.setOptions(this.layers);
        this.renderer3d?.setLayerOptions?.({
          fov: this.layers.fov,
          trails: this.layers.trails,
          events: this.layers.events,
        });
        this.render();
      });
    });

    this.wire(root);
    this.viewMode = readViewMode();
    this.wire3dControls(root);
    this.syncViewModeButtons();
    this.updateControls();
    this.renderEmptyOrSession();

    if (this.sessionConfig) {
      this.renderer.setArena(this.sessionConfig.arena);
      this.renderer.setAgents(this.displayInfo?.agents || []);
      this.syncSessionUi();
      this.render();
    }

    // 从策略实验室/场地视图跳转过来时按新配置重建会话；否则 mock 模式自动演示
    if (state.pendingStart) {
      state.pendingStart = false;
      setTimeout(() => this.createSession({ autoStart: true, silent: true }), 120);
    } else if (!this.sessionId && state.mode === 'mock') {
      setTimeout(() => {
        if (!this.active || this.sessionId) return;
        this.createSession({ autoStart: true, silent: true });
      }, 250);
    } else if (!this.sessionId && state.mode === 'real' && wantsAutostart() && !this._autoStartTried) {
      // 真实后端 + ?autostart=1：headless 截图/分享链接用，只自动创建一次
      this._autoStartTried = true;
      setTimeout(() => {
        if (!this.active || this.sessionId) return;
        this.createSession({ autoStart: true, silent: true });
      }, 400);
    }
    this.applyViewMode(this.viewMode, { persist: false, silent: true });
  }


  wire(root) {
    const { els } = this;
    els.btnStart?.addEventListener('click', () => this.onStart());
    els.btnPause?.addEventListener('click', () => this.control('pause'));
    els.btnStep?.addEventListener('click', () => this.control('step'));
    els.btnReset?.addEventListener('click', () => this.control('reset'));
    $('#m-create', root)?.addEventListener('click', () => this.createSession({ autoStart: false }));
    els.speed?.addEventListener('change', async () => {
      const speed = Number(els.speed.value) || 1;
      state.lab.speed = speed;
      saveLabConfig(state.lab);
      if (this.sessionId) {
        try {
          await api.control(this.sessionId, 'speed', speed);
        } catch (err) {
          toast(`设置倍速失败：${err.message}`, 'warn');
        }
      }
    });
    els.selArena?.addEventListener('change', () => {
      state.lab.arenaId = els.selArena.value;
      saveLabConfig(state.lab);
    });
    els.selA?.addEventListener('change', () => {
      this.applyStrategyChoice(0, els.selA.value);
    });
    els.selB?.addEventListener('change', () => {
      this.applyStrategyChoice(1, els.selB.value);
    });
    els.seed?.addEventListener('change', () => {
      state.lab.seed = Number(els.seed.value) || 0;
      saveLabConfig(state.lab);
    });
    els.backend?.addEventListener('change', () => {
      state.lab.backend = els.backend.value;
      saveLabConfig(state.lab);
    });
    $('#m-fullscreen', root)?.addEventListener('click', () => {
      const wrap = $('#match-canvas-wrap', root);
      if (!wrap) return;
      if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
      else wrap.requestFullscreen?.().catch(() => toast('当前浏览器不支持全屏', 'warn'));
    });
    this.els.empty?.addEventListener('click', (ev) => {
      if (ev.target.closest('#match-empty-start')) this.onStart();
    });
  }

  applyStrategyChoice(index, strategyId) {
    const agent = state.lab.agents[index];
    agent.strategyId = strategyId;
    const meta = strategyById(strategyId);
    agent.params = {};
    for (const p of meta?.params || []) agent.params[p.key] = p.default;
    saveLabConfig(state.lab);
    this.refreshStrategyLabels();
  }

  refreshStrategyLabels() {
    const info = sessionDisplayInfo({
      agents: state.lab.agents.map((agent) => ({
        strategy: { id: agent.strategyId },
        sensor: { id: agent.sensor },
        display_name: agent.displayName,
      })),
    });
    this.updateTeamLabels(info);
  }

  /* ================================================================== */
  /* 生命周期                                                            */
  /* ================================================================== */

  activate() {
    this.active = true;
    this.renderer?.attach();
    window.addEventListener('keydown', this._onKeyDown);
    window.addEventListener('keyup', this._onKeyUp);
    this.startLoop();
    this.startInputTimer();
    if (this.els.canvas) this.renderer?.resize();
    if (this.viewMode === '3d') this.ensure3d();
  }

  deactivate() {
    this.active = false;
    window.removeEventListener('keydown', this._onKeyDown);
    window.removeEventListener('keyup', this._onKeyUp);
    this.stopLoop();
    this.stopInputTimer();
    this.dispose3d();
  }

  startLoop() {
    if (this.raf) return;
    this._fpsTs = performance.now();
    this._frameCount = 0;
    const tick = (ts) => {
      if (!this.active) return;
      this.render();
      this._frameCount += 1;
      if (ts - this._fpsTs > 600) {
        this.fps = Math.round((this._frameCount * 1000) / (ts - this._fpsTs));
        this._frameCount = 0;
        this._fpsTs = ts;
        this.app.setFooter({ fps: this.fps });
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  stopLoop() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  startInputTimer() {
    this.stopInputTimer();
    this.inputTimer = setInterval(() => {
      if (!this.isHumanSession() || !this.sessionId) return;
      const input = this.computeHumanInput();
      const changed =
        Math.abs(input.vx - this.lastInput.vx) > 1e-3 ||
        Math.abs(input.vy - this.lastInput.vy) > 1e-3 ||
        Math.abs(input.wz - this.lastInput.wz) > 1e-3;
      if (!changed) return;
      this.lastInput = input;
      api.humanInput(this.sessionId, input).catch((err) => {
        console.warn('[lite3-arena] 真人输入发送失败', err.message);
      });
    }, 100);
  }

  stopInputTimer() {
    if (this.inputTimer) clearInterval(this.inputTimer);
    this.inputTimer = null;
  }

  isHumanSession() {
    return Boolean(this.displayInfo?.agents?.some((a) => a.human));
  }

  computeHumanInput() {
    let vx = 0;
    let vy = 0;
    let wz = 0;
    for (const code of this.pressed) {
      const dir = HUMAN_KEYS[code];
      if (!dir) continue;
      vx += dir.vx || 0;
      vy += dir.vy || 0;
      wz += dir.wz || 0;
    }
    const maxSpeed = 0.8;
    const maxTurn = 1.6;
    return {
      vx: Math.max(-0.6, Math.min(1, vx)) * maxSpeed,
      vy: Math.max(-1, Math.min(1, vy)) * maxSpeed * 0.6,
      wz: Math.max(-1, Math.min(1, wz)) * maxTurn,
    };
  }

  handleKey(ev, down) {
    if (!this.active) return;
    if (ev.target && ev.target.closest && ev.target.closest('input, select, textarea, [contenteditable="true"]')) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const code = ev.code;
    if (HUMAN_KEYS[code]) {
      if (down) this.pressed.add(code);
      else this.pressed.delete(code);
      if (this.isHumanSession()) {
        ev.preventDefault();
        this.updateHumanHint();
      }
      return;
    }
    if (!down) return;
    if (code === 'Space') {
      ev.preventDefault();
      if (this.snapshot?.status === 'running') this.control('pause');
      else this.onStart();
    } else if (code === 'KeyR' && !ev.shiftKey) {
      this.control('reset');
    } else if (code === 'KeyN') {
      this.createSession({ autoStart: false });
    }
  }

  updateHumanHint() {
    if (!this.els.humanHint) return;
    if (!this.isHumanSession()) {
      this.els.humanHint.textContent = '';
      this.els.humanHint.className = 'control-hint';
      return;
    }
    const active = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].filter((k) =>
      this.pressed.has(k)
    );
    this.els.humanHint.className = 'control-hint human-active';
    this.els.humanHint.innerHTML = `${icon('keyboard', 12)} 真人控制：W/S 前后 · A/D 横移 · Q/E 转向 ${
      active.length ? `<span class="key-live">${active.length} 键按下</span>` : ''
    }`;
  }

  /* ================================================================== */
  /* 会话管理                                                            */
  /* ================================================================== */

  async onStart() {
    const status = this.snapshot?.status;
    if (!this.sessionId) {
      await this.createSession({ autoStart: true });
      return;
    }
    if (status === 'paused') {
      await this.control('resume');
      return;
    }
    if (status === 'match_end') {
      await this.control('reset');
      await this.control('start');
      return;
    }
    await this.control('start');
  }

  async createSession({ autoStart = false, silent = false } = {}) {
    if (this._creating) return;
    this._creating = true;
    this.setConnState('connecting', '创建会话…');
    try {
      // 将视图内选择同步到实验配置
      const lab = state.lab;
      if (this.els.selArena) lab.arenaId = this.els.selArena.value;
      if (this.els.selA) lab.agents[0].strategyId = this.els.selA.value;
      if (this.els.selB) lab.agents[1].strategyId = this.els.selB.value;
      if (this.els.seed) lab.seed = Number(this.els.seed.value) || 0;
      if (this.els.backend) lab.backend = this.els.backend.value;
      if (this.els.speed) lab.speed = Number(this.els.speed.value) || 1;
      saveLabConfig(lab);
      const body = buildSessionBody(lab);
      const created = await api.createSession(body);
      this.closeStream();
      this.sessionId = created.session_id;
      this.sessionConfig = created.config || null;
      this.snapshot = null;
      this.result = null;
      this.events = [];
      this.trails = [[], []];
      this.pressed.clear();
      this.lastInput = { vx: 0, vy: 0, wz: 0 };
      this.displayInfo = sessionDisplayInfo(this.sessionConfig || {});
      const arena = this.sessionConfig?.arena || arenaById(lab.arenaId);
      if (arena && this.renderer) {
        this.renderer.setArena(arena);
        this.renderer.setAgents(
          (this.displayInfo.agents || []).map((a) => ({
            fovDeg: a.fovDeg,
            rangeM: a.rangeM,
          }))
        );
      }
      this._sync3dSession();
      this.updateTeamLabels(this.displayInfo);
      this.els.empty?.classList.add('hidden');
      this.renderMetricsPlaceholder();
      this.renderSessionInfo();
      this.renderEvents();
      this.render();
      this.openStreamForSession();
      if (autoStart) {
        try {
          await api.control(this.sessionId, 'start');
        } catch (err) {
          toast(`开始对局失败：${err.message}`, 'error');
        }
      }
      this.updateControls();
      this.updateHumanHint();
      if (!silent) toast(autoStart ? '会话已创建，对局开始' : '会话已创建，点击「开始」运行', 'success');
      this.app.setStatus(`会话 ${this.sessionId} · ${arenaById(lab.arenaId)?.name || ''}`);
    } catch (err) {
      console.warn('[lite3-arena] 创建会话失败', err);
      toast(`创建会话失败：${err.message}`, 'error');
      this.setConnState('error', '创建失败');
    } finally {
      this._creating = false;
      this.updateControls();
    }
  }

  openStreamForSession() {
    if (!this.sessionId) return;
    this.setConnState('connecting', '连接中');
    this.stream = openStream(this.sessionId, {
      onHello: (data) => {
        if (data?.config) {
          this.sessionConfig = data.config;
          this.displayInfo = sessionDisplayInfo(data.config);
          this.updateTeamLabels(this.displayInfo);
          if (this.renderer) {
            this.renderer.setArena(data.config.arena);
            this.renderer.setAgents((this.displayInfo.agents || []).map((a) => ({ fovDeg: a.fovDeg, rangeM: a.rangeM })));
          }
          this._sync3dSession();
        }
      },
      onSnapshot: (snap) => this.onSnapshot(snap),
      onRoundEnd: (data) => {
        const reason = data?.reason || '';
        if (reason) toast(`回合结束：${reason}`, data?.outcome === 'collision' ? 'warn' : 'info', 4200);
      },
      onMatchEnd: () => {
        this.refreshResult();
      },
      onStatus: (status) => {
        if (status === 'open') this.setConnState('open', '已连接');
        else if (status === 'connecting') this.setConnState('connecting', '连接中');
        else if (status === 'reconnecting') this.setConnState('reconnecting', '重连中');
      },
      onError: (data) => {
        toast(`对局错误：${data?.message || '未知错误'}`, 'error');
      },
      onResync: (st) => {
        if (st?.snapshot) this.onSnapshot(st.snapshot);
      },
    });
  }

  closeStream() {
    if (this.stream) {
      this.stream.close();
      this.stream = null;
    }
  }

  setConnState(stateName, label) {
    this.connState = stateName;
    if (!this.els.conn) return;
    this.els.conn.className = `conn conn-${stateName}`;
    this.els.conn.textContent = label;
    this.app.setFooter({ session: this.sessionId ? `会话 ${this.sessionId}` : '无会话' });
  }

  async control(action, value) {
    if (!this.sessionId) {
      toast('请先创建会话', 'warn');
      return;
    }
    try {
      await api.control(this.sessionId, action, value);
      if (action === 'reset') {
        this.trails = [[], []];
        this.events = [];
        this.result = null;
        this.renderEvents();
      }
    } catch (err) {
      toast(`控制失败：${err.message}`, 'error');
    }
  }

  refreshResult() {
    if (!this.sessionId) return;
    api
      .getResult(this.sessionId)
      .then((result) => {
        this.result = result;
        this.renderSessionInfo();
        this.updateHud();
      })
      .catch((err) => console.warn('[lite3-arena] 获取结果失败', err.message));
  }

  /* ================================================================== */
  /* 流数据                                                              */
  /* ================================================================== */

  onSnapshot(snap) {
    if (!snap) return;
    this.snapshot = snap;
    if (snap.result) this.result = snap.result;
    // 轨迹
    snap.dogs.forEach((dog, i) => {
      const trail = this.trails[i] || (this.trails[i] = []);
      const last = trail[trail.length - 1];
      if (!last || Math.hypot(dog.pos[0] - last[0], dog.pos[1] - last[1]) > 0.012) {
        trail.push([dog.pos[0], dog.pos[1]]);
        if (trail.length > 460) trail.shift();
      }
    });
    if (snap.events.length) {
      const fresh = snap.events.map((ev) => ({ ...ev })).reverse();
      this.events = [...fresh, ...this.events].slice(0, 200);
      this.renderEvents();
    }
    this.updateHud();
    this.updateMetrics();
    this.updateControls();
    if (this.viewMode === '3d' && this.renderer3d && this.renderer3d.ready) {
      this.renderer3d.update(snap);
      this.renderer3d.setAnimating(snap.status === 'running' || snap.status === 'round_end');
      this.update3dStats();
    }
  }

  /* ================================================================== */
  /* 渲染                                                                */
  /* ================================================================== */

  render() {
    if (!this.renderer || this.viewMode === '3d') return;
    const snap = this.snapshot;
    const dogs = snap?.dogs || this.lastDogs || [];
    if (snap?.dogs) this.lastDogs = snap.dogs;
    this.renderer.render({
      t: snap?.t ?? 0,
      dogs,
      believed: snap?.believed || null,
      trails: this.trails,
      events: this.events.slice(0, 40),
      spawns: this.sessionConfig?.arena?.spawns || this.sessionConfig?.spawn?.fixed || null,
      labels: [
        this.displayInfo?.agents?.[0]?.name || 'A 队',
        this.displayInfo?.agents?.[1]?.name || 'B 队',
      ],
    });
  }

  updateHud() {
    const { els } = this;
    if (!els.status || !this.snapshot) return;
    const snap = this.snapshot;
    const rules = this.sessionConfig?.rules || this.sessionConfig?.rules || {};
    const roundTotal = Number(rules.rounds) || 3;
    els.status.textContent = STATUS_TEXT[snap.status] || snap.status;
    els.status.className = `status-badge status-${snap.status}`;
    els.round.textContent = Math.min(snap.roundIndex + 1, roundTotal);
    els.rounds.textContent = roundTotal;
    els.timer.textContent = fmtTime(snap.roundTimeLeft, true);
    els.timer.className = `match-timer mono ${snap.roundTimeLeft < 10 ? 'danger' : ''}`;
    els.simT.textContent = fmtNum(snap.t, 1);
    els.scoreA.textContent = fmtNum(snap.scores[0], 0);
    els.scoreB.textContent = fmtNum(snap.scores[1], 0);
    els.backendLabel.textContent = this.sessionConfig?.backend || 'planar';
    els.canvasRound.textContent = `R${Math.min(snap.roundIndex + 1, roundTotal)} / ${roundTotal}`;
    const arenaName = this.sessionConfig?.arena?.name || '—';
    els.canvasArena.textContent = arenaName;
    els.teamA?.classList.toggle('leading', snap.scores[0] > snap.scores[1]);
    els.teamB?.classList.toggle('leading', snap.scores[1] > snap.scores[0]);
    els.metricT.textContent = `t=${fmtNum(snap.t, 1)}s`;
    // 状态灯
    const st = snap.dogs?.[0]?.mobilityOk === false ? 'warn' : 'ok';
    void st;
  }

  updateMetrics() {
    const { els } = this;
    if (!els.liveMetrics || !this.snapshot) return;
    const snap = this.snapshot;
    const arenaPoly = this.sessionConfig?.arena?.polygon || [];
    const dogs = snap.dogs || [];
    const rows = dogs.map((dog, i) => {
      const clearance = arenaPoly.length >= 3 ? signedClearance(dog.pos, arenaPoly) : NaN;
      const speed = Math.hypot(dog.velBody[0], dog.velBody[1]);
      const status = !dog.mobilityOk ? '移动失效' : dog.contact ? '接触' : '正常';
      return { dog, clearance, speed, status, tone: !dog.mobilityOk || dog.contact ? 'danger' : clearance < 0.3 ? 'warning' : 'ok' };
    });
    const dist = rows.length === 2 ? Math.hypot(rows[0].dog.pos[0] - rows[1].dog.pos[0], rows[0].dog.pos[1] - rows[1].dog.pos[1]) : NaN;
    const danger = dist < 0.55;
    const distPct = Number.isFinite(dist) ? Math.max(0, Math.min(100, (dist / 3) * 100)) : 0;
    els.liveMetrics.innerHTML = `
      <div class="live-metric-head">
        <span class="col-a">A 蓝方</span>
        <span class="metric-label"></span>
        <span class="col-b">B 橙方</span>
      </div>
      <div class="live-metric-row"><span class="mono">${fmtNum(rows[0]?.speed, 2)}</span><span class="metric-label">速度 m/s</span><span class="mono">${fmtNum(rows[1]?.speed, 2)}</span></div>
      <div class="live-metric-row"><span class="mono ${rows[0]?.clearance < 0.3 ? 'warn-text' : ''}">${fmtNum(rows[0]?.clearance, 2)}</span><span class="metric-label">离边界 m</span><span class="mono ${rows[1]?.clearance < 0.3 ? 'warn-text' : ''}">${fmtNum(rows[1]?.clearance, 2)}</span></div>
      <div class="live-metric-row"><span class="mono">${fmtNum(rows[0]?.dog?.yawRate, 2)}</span><span class="metric-label">角速度 rad/s</span><span class="mono">${fmtNum(rows[1]?.dog?.yawRate, 2)}</span></div>
      <div class="live-metric-row"><span class="tone-text-${rows[0]?.tone}">${esc(rows[0]?.status || '—')}</span><span class="metric-label">状态</span><span class="tone-text-${rows[1]?.tone}">${esc(rows[1]?.status || '—')}</span></div>
      <div class="distance-block">
        <div class="distance-head"><span>双方距离</span><span class="mono">${fmtNum(dist, 2)} m</span>${danger ? '<span class="badge tone-danger">贴身</span>' : '<span class="badge tone-ok">安全</span>'}</div>
        <div class="distance-meter"><div class="distance-fill ${danger ? 'danger' : ''}" style="width:${distPct}%"></div><span class="collision-line" style="left:${(0.37 / 3) * 100}%"></span></div>
        <div class="distance-hint muted">碰撞阈值 0.37m · 危险带 0.30m</div>
      </div>
      ${
        snap.status === 'match_end'
          ? `<div class="match-end-banner">${icon('trophy', 13)} 比赛结束 · 比分 ${fmtNum(snap.scores[0], 0)} : ${fmtNum(snap.scores[1], 0)}</div>`
          : ''
      }`;
  }

  renderMetricsPlaceholder() {
    if (this.els.liveMetrics) this.els.liveMetrics.innerHTML = '<div class="empty small">等待会话数据…</div>';
  }

  renderEvents() {
    const { els } = this;
    if (!els.eventList) return;
    els.eventCount.textContent = String(this.events.length);
    if (!this.events.length) {
      els.eventList.innerHTML = '<div class="empty small">暂无事件</div>';
      return;
    }
    els.eventList.innerHTML = this.events
      .slice(0, 120)
      .map(
        (ev) => `<div class="event-item">
          <span class="event-time mono">${fmtNum(ev.t, 2)}s</span>
          <span class="event-tag tone-${eventTone(ev.type)}">${esc(eventTag(ev.type))}</span>
          <span class="event-text">${esc(ev.text)}</span>
        </div>`
      )
      .join('');
  }

  renderEmptyOrSession() {
    const { els } = this;
    if (!els.empty) return;
    if (this.sessionId) {
      els.empty.classList.add('hidden');
      return;
    }
    els.empty.classList.remove('hidden');
    els.empty.innerHTML = emptyState(
      'bolt',
      '暂无实时对局',
      '选择场地与 A/B 策略后点击「开始」，或先在策略实验室调参。Mock 模式下会自动创建示例对局。',
      '<button class="btn btn-primary btn-sm" id="match-empty-start">创建并开始对局</button>'
    );
    $('#match-empty-start', els.empty)?.addEventListener('click', () => this.onStart());
    if (state.mode === 'mock') {
      const note = document.createElement('div');
      note.className = 'mock-note';
      note.textContent = 'Mock 演示模式：正在创建示例对局…';
      els.empty.querySelector('.empty-actions')?.appendChild(note);
    }
  }

  renderSessionInfo() {
    const { els } = this;
    if (!els.sessionInfo) return;
    if (!this.sessionId) {
      els.sessionInfo.innerHTML = '<div class="empty small">尚未创建会话</div>';
      return;
    }
    const cfg = this.sessionConfig || {};
    const rules = cfg.rules || {};
    const info = this.displayInfo || sessionDisplayInfo(cfg);
    const human = info.agents?.some((a) => a.human);
    const resultBlock =
      this.result && this.result.rounds
        ? `<div class="session-result"><div class="subhead">对局结果</div>${resultHeadline(this.result, [
            info.agents?.[0]?.name || 'A 队',
            info.agents?.[1]?.name || 'B 队',
          ])}${roundsTable(this.result.rounds)}${dogMetricsTable(this.result)}</div>`
        : '';
    els.sessionInfo.innerHTML = `
      <dl class="kv-list">
        <div><dt>会话 ID</dt><dd class="mono ellipsis" title="${esc(this.sessionId)}">${esc(this.sessionId)}</dd></div>
        <div><dt>场地</dt><dd>${esc(cfg.arena?.name || '—')}</dd></div>
        <div><dt>种子</dt><dd class="mono">${esc(cfg.seed ?? '—')}</dd></div>
        <div><dt>后端</dt><dd class="mono">${esc(cfg.backend || 'planar')}</dd></div>
        <div><dt>回合</dt><dd class="mono">${esc(rules.rounds ?? 3)} × ${esc(rules.round_seconds ?? 45)}s</dd></div>
        <div><dt>出界判定</dt><dd>${esc(boundaryModeText(rules.boundary_mode))}</dd></div>
        <div><dt>碰撞规则</dt><dd>${esc(rules.contact_mode === 'push' ? '推挤模式' : '碰撞判负')}</dd></div>
        <div><dt>真人控制</dt><dd>${human ? '<span class="badge tone-accent">已启用</span>' : '否'}</dd></div>
      </dl>
      ${human ? `<div class="human-help">${icon('keyboard', 13)} <span>真人操作：<b>W/S</b> 前后、<b>A/D</b> 横移、<b>Q/E</b> 或 <b>←/→</b> 转向</span></div>` : ''}
      ${resultBlock}`;
  }

  updateTeamLabels(info) {
    if (!info || !this.els.nameA) return;
    const agents = info.agents || [];
    this.els.nameA.textContent = agents[0]?.name || 'A 队';
    this.els.nameB.textContent = agents[1]?.name || 'B 队';
    this.els.strategyA.textContent = agents[0]?.strategyName || '—';
    this.els.strategyB.textContent = agents[1]?.strategyName || '—';
  }

  syncSessionUi() {
    const cfg = this.sessionConfig || {};
    const info = this.displayInfo || sessionDisplayInfo(cfg);
    this.updateTeamLabels(info);
    if (this.els.selArena && cfg.arena?.id) this.els.selArena.value = cfg.arena.id;
    if (this.els.speed) this.els.speed.value = String(this.sessionConfig?.speed || state.lab.speed || 1);
    this.renderEmptyOrSession();
    this.renderSessionInfo();
    this.renderEvents();
    this.updateHumanHint();
    if (this.snapshot) {
      this.updateHud();
      this.updateMetrics();
    }
    this.updateControls();
  }

  /* ================================================================== */
  /* 3D 视角                                                             */
  /* ================================================================== */

  wire3dControls(root) {
    $$('[data-viewmode]', root).forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.viewmode === '3d' ? '3d' : '2d';
        if (mode !== this.viewMode) this.applyViewMode(mode, { persist: true });
      });
    });
    $$('#match-3d-camera [data-cam]', root).forEach((btn) => {
      btn.addEventListener('click', () => {
        const preset = btn.dataset.cam || 'overview';
        this.renderer3d?.setCameraPreset(preset);
        $$('#match-3d-camera [data-cam]', root).forEach((b) => b.classList.toggle('active', b === btn));
      });
    });
  }

  syncViewModeButtons() {
    $$('[data-viewmode]', this.els.root).forEach((b) => {
      b.classList.toggle('active', b.dataset.viewmode === this.viewMode);
    });
  }

  applyViewMode(mode, opts = {}) {
    const next = mode === '3d' ? '3d' : '2d';
    this.viewMode = next;
    if (opts.persist !== false) saveViewMode(next);
    const els = this.els;
    const is3d = next === '3d';
    els.canvas?.classList.toggle('hidden', is3d);
    els.canvas3d?.classList.toggle('hidden', !is3d);
    els.overlay3d?.classList.toggle('hidden', !is3d);
    els.toolbar3d?.classList.toggle('hidden', !is3d);
    els.layerPanel?.classList.toggle('mode-3d', is3d);
    this.syncViewModeButtons();
    if (is3d) {
      this.ensure3d();
    } else {
      this.dispose3d();
      requestAnimationFrame(() => {
        try {
          this.renderer?.attach();
          this.renderer?.resize();
          this.render();
        } catch (err) {
          console.warn('[lite3-arena] 恢复 2D 渲染失败', err);
        }
      });
    }
    if (!opts.silent) {
      toast(is3d ? '已切换到 3D 视角（左键旋转 / 滚轮缩放 / 右键平移）' : '已切换到 2D 俯视', 'info', 2200);
    }
  }

  /** 每次初始化 3D 前换一块全新的 canvas，避免 WebGL 上下文被 forceContextLoss 后无法复用。 */
  _refresh3dCanvas() {
    const old = this.els.canvas3d;
    if (!old) return old;
    const fresh = old.cloneNode(false);
    fresh.id = old.id;
    fresh.className = old.className;
    fresh.setAttribute('aria-label', old.getAttribute('aria-label') || '3D 视角');
    old.replaceWith(fresh);
    this.els.canvas3d = fresh;
    return fresh;
  }

  async ensure3d() {
    if (this.renderer3d && this.renderer3d.ready) {
      this.renderer3d.resize();
      this.renderer3d.renderOnce();
      return this.renderer3d;
    }
    if (this._init3dPromise) return this._init3dPromise;
    this.set3dLoading(true);
    this.show3dError('');
    this._init3dPromise = (async () => {
      if (this.els.overlay3d) this.els.overlay3d.innerHTML = '';
      const canvas3d = this._refresh3dCanvas();
      const r = new Renderer3D(canvas3d, this.els.overlay3d, {
        onError: (msg) => {
          this._3dError = msg;
        },
        onFps: (fps) => {
          this.fps = fps;
          this.update3dStats(fps);
          this.app.setFooter({ fps });
        },
      });
      const cfg = this.sessionConfig || {};
      const info = this.displayInfo || sessionDisplayInfo(cfg || {});
      const agents = (info.agents || []).map((a, i) => ({
        name: a.name || (i === 0 ? 'A 队' : 'B 队'),
        fovDeg: a.fovDeg,
        rangeM: a.rangeM,
      }));
      const arena =
        (cfg && cfg.arena) ||
        (state.lab && arenaById(state.lab.arenaId)) ||
        (state.meta && state.meta.arenas && state.meta.arenas[0]) ||
        null;
      r.setConfig(cfg);
      r.setArena(arena, agents);
      const res = await r.init();
      this.set3dLoading(false);
      if (!res.ok) {
        const msg = res.error || '3D 初始化失败';
        this._3dError = msg;
        this.show3dError(msg);
        toast(`3D 视角不可用：${msg}`, 'warn', 5200);
        this.applyViewMode('2d', { persist: false, silent: true });
        return null;
      }
      this.renderer3d = r;
      const layers = this.layers || LAYER_DEFAULTS;
      r.setLayerOptions({ fov: layers.fov, trails: layers.trails, events: layers.events });
      if (this.snapshot) {
        r.update(this.snapshot);
        r.setAnimating(this.snapshot.status === 'running' || this.snapshot.status === 'round_end');
      }
      r.renderOnce();
      this.update3dStats();
      return r;
    })();
    try {
      return await this._init3dPromise;
    } finally {
      this._init3dPromise = null;
    }
  }

  _sync3dSession() {
    if (this.viewMode !== '3d') return;
    if (!this.renderer3d) {
      this.ensure3d();
      return;
    }
    const cfg = this.sessionConfig || {};
    const info = this.displayInfo || sessionDisplayInfo(cfg || {});
    const agents = (info.agents || []).map((a, i) => ({
      name: a.name || (i === 0 ? 'A 队' : 'B 队'),
      fovDeg: a.fovDeg,
      rangeM: a.rangeM,
    }));
    this.renderer3d.setConfig(cfg);
    if (cfg.arena) this.renderer3d.setArena(cfg.arena, agents);
    if (this.snapshot) this.renderer3d.update(this.snapshot);
    this.update3dStats();
  }

  dispose3d() {
    if (this.renderer3d) {
      try {
        this.renderer3d.dispose();
      } catch (err) {
        console.warn('[lite3-arena] 释放 3D 资源失败', err);
      }
      this.renderer3d = null;
    }
    // 彻底清空覆盖层（狗名标签/操作提示），避免多次切换后 DOM 残留
    if (this.els.overlay3d) this.els.overlay3d.innerHTML = '';
    this.set3dLoading(false);
    this.show3dError('');
  }

  set3dLoading(show) {
    this.els.loading3d?.classList.toggle('hidden', !show);
  }

  show3dError(message) {
    const el = this.els.error3d;
    if (!el) return;
    if (message) {
      el.textContent = message;
      el.classList.remove('hidden');
    } else {
      el.textContent = '';
      el.classList.add('hidden');
    }
  }

  update3dStats(fpsOverride) {
    const els = this.els;
    if (!els.stats3dText) return;
    const r = this.renderer3d;
    if (!r) {
      els.stats3dText.textContent = '3D';
      return;
    }
    const st = r.getStats ? r.getStats() : { quality: 'high', fps: 0, backend: '运动学演示' };
    const qualityText = st.quality === 'low' ? '软件渲染' : '硬件加速';
    const joints = dogsHaveJoints(this.snapshot && this.snapshot.dogs);
    const backend = joints ? 'MuJoCo 物理关节（演示步态）' : (st.backend || '运动学演示');
    const fps = fpsOverride || st.fps || 0;
    const tris = st.triangles ? ` · ${(st.triangles / 1000).toFixed(0)}k 三角形/帧` : '';
    els.stats3dText.textContent = `3D · ${qualityText} · ${backend} · ${fps} FPS${tris}`;
    els.stats3d?.classList.toggle('hw', st.quality !== 'low');
    els.stats3d?.classList.toggle('sw', st.quality === 'low');
    els.stats3d?.classList.toggle('mujoco', backend.startsWith('MuJoCo'));
    els.stats3d?.classList.toggle('planar', !backend.startsWith('MuJoCo'));
  }

  updateControls() {
    const { els } = this;
    if (!els.btnStart) return;
    const status = this.snapshot?.status;
    const has = Boolean(this.sessionId);
    const labelText =
      !has ? '开始' : status === 'paused' ? '继续' : status === 'match_end' ? '再来一局' : status === 'running' || status === 'round_end' ? '运行中' : '开始';
    els.btnStart.innerHTML = `${icon(status === 'paused' ? 'play' : status === 'match_end' ? 'reset' : 'play', 13)} ${labelText}`;
    els.btnStart.disabled = status === 'running' || status === 'round_end';
    els.btnPause.disabled = !(status === 'running' || status === 'round_end');
    els.btnStep.disabled = !(has && (status === 'paused' || status === 'ready' || !status));
    els.btnReset.disabled = !has;
    if (els.empty && has) els.empty.classList.add('hidden');
    if (els.status) els.status.textContent = has ? STATUS_TEXT[status] || status || '就绪' : '就绪';
    const hint = this.isHumanSession() ? '键盘 1' : '';
    if (!this.isHumanSession() && els.humanHint) els.humanHint.textContent = '';
    void hint;
  }
}

function eventTag(type) {
  const map = {
    round_start: '回合',
    round_end: '回合',
    match_start: '比赛',
    match_end: '比赛',
    contact: '碰撞',
    out: '出界',
    both_out: '出界',
    mobility_failure: '失效',
    near_edge: '危险',
    timeout: '超时',
    strategy_error: '异常',
    round_reset: '重置',
  };
  return map[type] || '事件';
}

function eventTone(type) {
  if (['contact', 'mobility_failure', 'strategy_error'].includes(type)) return 'danger';
  if (['out', 'both_out', 'near_edge', 'timeout'].includes(type)) return 'warning';
  if (['match_start', 'match_end'].includes(type)) return 'accent';
  return 'info';
}

function boundaryModeText(mode) {
  return { center: '中心点出界', body: '身体压线出界', margin: '安全线判罚' }[mode] || mode || '身体压线出界';
}

export default MatchView;

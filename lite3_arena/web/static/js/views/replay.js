/**
 * 回放视图：加载会话/回放列表/本地 JSON，时间轴、逐帧、倍速、事件跳转，
 * 复用 ArenaRenderer 渲染，显示判定原因与导出。
 */

import {
  $, $$, esc, fmtNum, fmtTime, toast, icon, downloadText,
} from '../ui.js';
import { state, readViewMode, saveViewMode } from '../state.js';
import { api, isMock, normReplay, extractRounds } from '../api.js';
import { ArenaRenderer } from '../renderer.js';
import { Renderer3D } from '../renderer3d.js';
import { signedClearance } from '../geometry.js';
import {
  resultHeadline, roundsTable, dogMetricsTable, outcomeTone, emptyState as emptyStateWidget,
} from '../widgets.js';

const SPEEDS = [0.25, 0.5, 1, 2, 4, 8];

export class ReplayView {
  constructor(app) {
    this.app = app;
    this.id = 'replay';
    this.title = '回放';
    this.els = {};
    this.replay = null;
    this.raw = null;
    this.frameIndex = 0;
    this.playing = false;
    this.speed = 1;
    this.renderer = null;
    this.active = false;
    this.raf = null;
    this.lastTs = 0;
    this.sourceKey = 'session';
    this.sessionIdForExport = null;
    this.sourceList = [];
    this.localStats = null;
    this._frameAcc = 0;
    this.autoDemoStarted = false;
    this.viewMode = '2d';
    this.renderer3d = null;
    this._init3dPromise = null;
    this._3dError = '';
  }

  /* ================================================================== */

  mount(root) {
    const replays = state.meta?.replays || [];
    this.sourceList = replays;
    root.innerHTML = `
      <div class="view view-replay">
        <div class="replay-left">
          <section class="panel replay-canvas-panel">
            <div class="panel-head">
              <h3>${icon('replay', 14)} 回放查看器</h3>
              <div class="replay-source">
                <select class="input input-sm" id="r-source"></select>
                <button class="btn btn-sm" id="r-load">加载</button>
                <button class="btn btn-sm btn-ghost" id="r-upload">${icon('upload', 12)} 本地上传</button>
                <input type="file" id="r-file" class="hidden" accept=".json,application/json">
              </div>
              <div class="segmented view-mode-toggle" id="r-viewmode" title="切换 2D 俯视 / 3D 视角">
                <button class="seg-btn" data-viewmode="2d">2D 俯视</button>
                <button class="seg-btn" data-viewmode="3d">3D 视角</button>
              </div>
            </div>
            <div class="canvas-wrap replay-canvas-wrap">
              <canvas id="replay-canvas"></canvas>
              <canvas id="replay-canvas-3d" class="canvas-3d hidden" aria-label="3D 回放视角"></canvas>
              <div class="r3d-overlay hidden" id="replay-3d-overlay"></div>
              <div class="r3d-toolbar hidden" id="replay-3d-toolbar">
                <div class="segmented" id="replay-3d-camera">
                  <button class="seg-btn active" data-cam="overview" title="全景视角">全景</button>
                  <button class="seg-btn" data-cam="top" title="俯视视角">俯视</button>
                  <button class="seg-btn" data-cam="followA" title="跟随 A 队">跟随 A</button>
                  <button class="seg-btn" data-cam="followB" title="跟随 B 队">跟随 B</button>
                </div>
                <span class="r3d-chip hw" id="replay-3d-stats"><span class="r3d-dot"></span><span id="replay-3d-stats-text">3D</span></span>
              </div>
              <div class="r3d-loading hidden" id="replay-3d-loading"><span class="spinner"></span>正在加载官方 Lite3 3D 模型…</div>
              <div class="r3d-error hidden" id="replay-3d-error"></div>
              <div class="canvas-overlay canvas-tl">
                <div class="replay-hud" id="r-hud"></div>
              </div>
              <div class="canvas-overlay canvas-tr">
                <div class="replay-score" id="r-canvas-score"></div>
              </div>
              <div class="replay-empty hidden" id="r-empty"></div>
            </div>
            <div class="replay-controls">
              <div class="transport">
                <button class="btn btn-sm btn-icon" id="r-prev-round" title="上一回合">${icon('replay', 14)}</button>
                <button class="btn btn-sm btn-icon" id="r-prev" title="上一帧 (←)">◀◀</button>
                <button class="btn btn-sm btn-primary btn-icon" id="r-play" title="播放/暂停 (Space)">${icon('play', 15)}</button>
                <button class="btn btn-sm btn-icon" id="r-next" title="下一帧 (→)">▶▶</button>
                <button class="btn btn-sm btn-icon" id="r-next-round" title="下一回合">${icon('replay', 14)}</button>
              </div>
              <input type="range" class="timeline" id="r-timeline" min="0" max="0" value="0" step="1">
              <span class="time-label mono" id="r-time">00:00.0 / 00:00.0</span>
              <select class="input input-sm mono" id="r-speed">
                ${SPEEDS.map((v) => `<option value="${v}" ${v === 1 ? 'selected' : ''}>${v}×</option>`).join('')}
              </select>
              <div class="export-buttons">
                <button class="btn btn-sm" id="r-export-gif" title="POST /api/session/<id>/export">${icon('download', 12)} GIF</button>
                <button class="btn btn-sm" id="r-export-html">HTML</button>
                <button class="btn btn-sm btn-ghost" id="r-export-json">JSON</button>
              </div>
            </div>
            <div class="event-jump-bar" id="r-events"></div>
          </section>
        </div>
        <aside class="replay-side">
          <section class="panel">
            <div class="panel-head"><h3>${icon('trophy', 13)} 对局结果</h3><span class="muted small mono" id="r-replay-id"></span></div>
            <div class="panel-body" id="r-result"><div class="empty small">尚未加载回放</div></div>
          </section>
          <section class="panel">
            <div class="panel-head"><h3>${icon('flag', 13)} 回合判定</h3></div>
            <div class="panel-body" id="r-rounds"><div class="empty small">—</div></div>
          </section>
          <section class="panel grow">
            <div class="panel-head"><h3>${icon('layers', 13)} 回放列表</h3><span class="muted small" id="r-list-count"></span></div>
            <div class="panel-body scroll-y" id="r-list"></div>
          </section>
        </aside>
      </div>`;

    this.els = {
      root,
      canvas: $('#replay-canvas', root),
      canvas3d: $('#replay-canvas-3d', root),
      overlay3d: $('#replay-3d-overlay', root),
      toolbar3d: $('#replay-3d-toolbar', root),
      cameraBar: $('#replay-3d-camera', root),
      stats3d: $('#replay-3d-stats', root),
      stats3dText: $('#replay-3d-stats-text', root),
      loading3d: $('#replay-3d-loading', root),
      error3d: $('#replay-3d-error', root),
      empty: $('#r-empty', root),
      hud: $('#r-hud', root),
      canvasScore: $('#r-canvas-score', root),
      timeline: $('#r-timeline', root),
      time: $('#r-time', root),
      play: $('#r-play', root),
      events: $('#r-events', root),
      result: $('#r-result', root),
      rounds: $('#r-rounds', root),
      list: $('#r-list', root),
      listCount: $('#r-list-count', root),
      replayId: $('#r-replay-id', root),
      source: $('#r-source', root),
    };

    this.renderer = new ArenaRenderer(this.els.canvas);
    this.renderer.options.labels = true;
    this.renderer.options.believed = true;
    this.renderer.options.fov = true;
    this.renderer.options.trails = true;
    this.renderer.attach();
    this.bind(root);
    this.viewMode = readViewMode();
    this.wire3dControls(root);
    this.syncViewModeButtons();
    this.renderSourceOptions();
    this.renderReplayList();
    this.renderEmptyState();

    if (state.pendingReplay?.replayId) {
      const id = state.pendingReplay.replayId;
      state.pendingReplay = null;
      this.loadReplayById(id);
    } else if (this.raw) {
      this.applyReplay(this.raw, this.sessionIdForExport);
    } else if (isMock() && !this.autoDemoStarted) {
      this.autoDemoStarted = true;
      setTimeout(() => {
        if (this.raw) return;
        const preferred = this.sourceList.find((r) => r.replay_id === 'demo_replay_003');
        const first = preferred || this.sourceList[0];
        this.loadReplayById(first?.replay_id || 'demo_replay_001');
      }, 250);
    }
    this.updateControls();
    if (this.viewMode === '3d') this.applyViewMode('3d', { persist: false, silent: true });
  }

  activate() {
    this.active = true;
    this.renderer?.attach();
    if (this.viewMode === '3d') this.ensure3d();
    window.addEventListener('keydown', this._onKeyDown || (this._onKeyDown = (ev) => this.onKey(ev)));
    this.startLoop();
  }

  deactivate() {
    this.active = false;
    window.removeEventListener('keydown', this._onKeyDown);
    this.stopLoop();
    this.dispose3d();
  }

  bind(root) {
    $('#r-load', root)?.addEventListener('click', () => this.loadFromSource());
    $('#r-upload', root)?.addEventListener('click', () => $('#r-file', root)?.click());
    $('#r-file', root)?.addEventListener('change', (ev) => this.importReplay(ev));
    $('#r-play', root)?.addEventListener('click', () => this.togglePlay());
    $('#r-prev', root)?.addEventListener('click', () => this.seek(this.frameIndex - 1));
    $('#r-next', root)?.addEventListener('click', () => this.seek(this.frameIndex + 1));
    $('#r-prev-round', root)?.addEventListener('click', () => this.jumpRound(-1));
    $('#r-next-round', root)?.addEventListener('click', () => this.jumpRound(1));
    $('#r-timeline', root)?.addEventListener('input', (ev) => this.seek(Number(ev.target.value)));
    $('#r-speed', root)?.addEventListener('change', (ev) => {
      this.speed = Number(ev.target.value) || 1;
    });
    $('#r-export-gif', root)?.addEventListener('click', () => this.export('gif'));
    $('#r-export-html', root)?.addEventListener('click', () => this.export('html'));
    $('#r-export-json', root)?.addEventListener('click', () => this.export('json'));
    $('#r-source', root)?.addEventListener('change', (ev) => {
      this.sourceKey = ev.target.value;
    });
  }

  onKey(ev) {
    if (!this.active) return;
    if (ev.target && ev.target.closest && ev.target.closest('input, select, textarea')) return;
    if (ev.code === 'Space') {
      ev.preventDefault();
      this.togglePlay();
    } else if (ev.code === 'ArrowLeft') {
      ev.preventDefault();
      this.seek(this.frameIndex - (ev.shiftKey ? 30 : 1));
    } else if (ev.code === 'ArrowRight') {
      ev.preventDefault();
      this.seek(this.frameIndex + (ev.shiftKey ? 30 : 1));
    }
  }

  /* ================================================================== */
  /* 来源                                                                */
  /* ================================================================== */

  renderSourceOptions() {
    const sel = this.els.source;
    if (!sel) return;
    const options = [];
    if (state.session?.id) options.push({ value: 'session', label: `当前会话回放（${state.session.id}）` });
    for (const r of this.sourceList) {
      options.push({ value: `replay:${r.replay_id}`, label: `回放 ${r.replay_id}${r.created_at ? ` · ${r.created_at.slice(0, 16).replace('T', ' ')}` : ''}` });
    }
    if (!options.length) options.push({ value: 'session', label: '当前会话回放' });
    sel.innerHTML = options.map((o) => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('');
    this.sourceKey = options[0].value;
  }

  async loadFromSource() {
    const value = this.els.source?.value || this.sourceKey;
    if (value === 'session') {
      if (!state.session?.id) {
        toast('当前没有对局会话，请先在「对战」视图创建会话', 'warn');
        return;
      }
      await this.loadSessionReplay(state.session.id);
    } else if (value.startsWith('replay:')) {
      await this.loadReplayById(value.slice('replay:'.length));
    }
  }

  async loadSessionReplay(sessionId) {
    this.els.empty?.classList.add('hidden');
    try {
      const raw = await api.getReplay(sessionId);
      this.applyReplay(raw, sessionId);
      toast('已加载当前会话回放', 'success');
    } catch (err) {
      toast(`加载回放失败：${err.message}`, 'error');
      if (!this.raw) this.renderEmptyState(`当前会话尚未结束：${err.message}`);
    }
  }

  async loadReplayById(replayId) {
    this.els.empty?.classList.add('hidden');
    try {
      const raw = await api.loadReplayById(replayId);
      this.applyReplay(raw, null, replayId);
      toast(`回放 ${replayId} 已加载`, 'success', 1800);
    } catch (err) {
      toast(`加载回放失败：${err.message}`, 'error');
      if (!this.raw) this.renderEmptyState(`无法加载回放 ${replayId}：${err.message}`);
    }
  }

  importReplay(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const data = JSON.parse(String(reader.result));
        const replay = normReplay(data);
        this.applyReplay(replay, null, replay.replayId || file.name);
        toast('本地回放已加载', 'success');
      } catch (err) {
        toast(`回放解析失败：${err.message}`, 'error');
      }
      ev.target.value = '';
    };
    reader.onerror = () => toast('文件读取失败', 'error');
    reader.readAsText(file, 'utf-8');
  }

  /* ================================================================== */
  /* 应用回放                                                            */
  /* ================================================================== */

  applyReplay(rawReplay, sessionId = null, replayId = '') {
    const replay = rawReplay?.__normalized ? rawReplay : normReplay(rawReplay);
    if (!replay.frames.length) {
      toast('该回放不包含任何帧数据', 'warn');
      return;
    }
    this.replay = replay;
    this.raw = replay.raw || rawReplay;
    this.sessionIdForExport = sessionId;
    this.frameIndex = 0;
    this.playing = false;
    this.stopLoop();
    const config = replay.config || {};
    const arena = config.arena || null;
    if (this.renderer) {
      if (arena) this.renderer.setArena(arena);
      const agents = config.agents || [];
      this.renderer.setAgents(
        agents.map((a) => ({
          fovDeg: typeof a.sensor === 'object' ? a.sensor?.fov_deg : undefined,
          rangeM: typeof a.sensor === 'object' ? a.sensor?.range_m : undefined,
        }))
      );
    }
    this.computeLocalStats();
    const idText = replay.replayId || replayId || '';
    if (this.els.replayId) this.els.replayId.textContent = idText;
    // 同步来源下拉框（若列表中已有该回放）
    if (this.els.source && idText) {
      const value = `replay:${idText}`;
      const hasOption = Array.from(this.els.source.options || []).some((opt) => opt.value === value);
      if (hasOption) {
        this.els.source.value = value;
        this.sourceKey = value;
      }
    }
    this.els.empty?.classList.add('hidden');
    this.renderResult();
    this.renderRounds();
    this.renderEvents();
    this.renderListActiveState();
    this.updateTimelineBounds();
    // 默认停在约 45% 位置，便于观察
    const startIndex = Math.floor(replay.frames.length * 0.45);
    this.seek(startIndex);
    this.render();
    if (this.viewMode === '3d') this.sync3dReplay();
    this.app.setStatus(`回放已加载 · ${replay.frames.length} 帧 · ${idText || '本地文件'}`);
  }

  computeLocalStats() {
    const replay = this.replay;
    const arenaPoly = replay?.config?.arena?.polygon || [];
    const stats = [
      { distance: 0, maxSpeed: 0, minClear: Infinity, idle: 0 },
      { distance: 0, maxSpeed: 0, minClear: Infinity, idle: 0 },
    ];
    let closest = Infinity;
    let prev = null;
    for (const frame of replay.frames) {
      frame.dogs.forEach((dog, i) => {
        const st = stats[i];
        if (!st) return;
        const speed = Math.hypot(dog.velBody?.[0] || 0, dog.velBody?.[1] || 0);
        st.maxSpeed = Math.max(st.maxSpeed, speed);
        if (speed < 0.05) st.idle += 1 / replay.fps;
        if (prev?.dogs?.[i]) {
          const p = prev.dogs[i];
          st.distance += Math.hypot(dog.pos[0] - p.pos[0], dog.pos[1] - p.pos[1]);
        }
        if (arenaPoly.length >= 3) {
          st.minClear = Math.min(st.minClear, signedClearance(dog.pos, arenaPoly));
        }
      });
      if (frame.dogs.length >= 2) {
        const d = Math.hypot(frame.dogs[0].pos[0] - frame.dogs[1].pos[0], frame.dogs[0].pos[1] - frame.dogs[1].pos[1]);
        if (d < closest) closest = d;
      }
      prev = frame;
    }
    this.localStats = {
      dogs: stats.map((s) => ({
        distance_traveled_m: s.distance,
        max_speed: s.maxSpeed,
        min_boundary_clearance_m: Number.isFinite(s.minClear) ? s.minClear : null,
        idle_time_s: s.idle,
      })),
      closestApproach: Number.isFinite(closest) ? closest : null,
    };
  }

  /* ================================================================== */
  /* 播放控制                                                            */
  /* ================================================================== */

  updateTimelineBounds() {
    const n = this.replay?.frames.length || 0;
    const tl = this.els.timeline;
    if (!tl) return;
    tl.max = String(Math.max(0, n - 1));
    tl.value = String(this.frameIndex);
  }

  seek(index) {
    if (!this.replay) return;
    const n = this.replay.frames.length;
    this.frameIndex = Math.max(0, Math.min(n - 1, Math.round(index)));
    const tl = this.els.timeline;
    if (tl) tl.value = String(this.frameIndex);
    this.render();
    this.updateTimeLabel();
    this.updateControls();
    if (this.viewMode === '3d' && this.renderer3d && this.renderer3d.ready && this.replay) {
      const frame = this.replay.frames[this.frameIndex];
      if (frame) {
        this.renderer3d.seekReplay(frame.t, true);
        this.update3dStats();
      }
    }
  }

  togglePlay() {
    if (!this.replay) return;
    if (this.playing) {
      this.playing = false;
      this.stopLoop();
    } else {
      if (this.frameIndex >= this.replay.frames.length - 1) this.frameIndex = 0;
      this.playing = true;
      this.lastTs = performance.now();
      this.startLoop();
    }
    this.renderer3d?.setAnimating(this.playing);
    this.updateControls();
  }

  startLoop() {
    if (this.raf || !this.active) return;
    const tick = (ts) => {
      if (!this.active || !this.playing || !this.replay) {
        this.raf = null;
        return;
      }
      const dt = Math.min(0.1, (ts - this.lastTs) / 1000);
      this.lastTs = ts;
      this._frameAcc += dt * this.replay.fps * this.speed;
      if (this._frameAcc >= 1) {
        const step = Math.floor(this._frameAcc);
        this._frameAcc -= step;
        let next = this.frameIndex + step;
        if (next >= this.replay.frames.length - 1) {
          next = this.replay.frames.length - 1;
          this.playing = false;
          this.renderer3d?.setAnimating(false);
          this.updateControls();
        }
        this.seek(next);
        if (!this.playing) return;
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  stopLoop() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  jumpRound(dir) {
    if (!this.replay) return;
    const frames = this.replay.frames;
    const currentRound = frames[this.frameIndex]?.roundIndex ?? 0;
    let target = null;
    if (dir > 0) {
      for (let i = this.frameIndex + 1; i < frames.length; i += 1) {
        if ((frames[i].roundIndex ?? 0) > currentRound) {
          target = i;
          break;
        }
      }
      if (target == null) target = frames.length - 1;
    } else {
      for (let i = this.frameIndex - 1; i >= 0; i -= 1) {
        if ((frames[i].roundIndex ?? 0) < currentRound) {
          target = i;
          break;
        }
      }
      if (target == null) target = 0;
    }
    this.seek(target);
  }

  jumpToEvent(frameIdx) {
    this.seek(frameIdx);
  }

  /* ================================================================== */
  /* 渲染                                                                */
  /* ================================================================== */

  render() {
    if (!this.renderer || !this.replay || this.viewMode === '3d') return;
    const frames = this.replay.frames;
    const idx = Math.max(0, Math.min(frames.length - 1, this.frameIndex));
    const frame = frames[idx];
    // 轨迹：最近 ~8 秒
    const trailLen = Math.round(this.replay.fps * 8);
    const trails = [[], []];
    for (let i = Math.max(0, idx - trailLen); i <= idx; i += 1) {
      frames[i].dogs.forEach((dog, di) => {
        if (trails[di]) trails[di].push([dog.pos[0], dog.pos[1]]);
      });
    }
    const events = [];
    for (let i = Math.max(0, idx - trailLen); i <= idx; i += 1) {
      for (const ev of frames[i].events || []) events.push(ev);
    }
    const config = this.replay.config || {};
    const agents = config.agents || [];
    this.renderer.render({
      t: frame.t,
      dogs: frame.dogs,
      believed: frame.believed,
      trails,
      events,
      labels: agents.map((a, i) => a.display_name || (i === 0 ? 'A 队' : 'B 队')),
    });
    this.updateHud(frame);
    this.updateTimeLabel();
  }

  updateHud(frame) {
    if (!this.els.hud || !this.replay) return;
    const config = this.replay.config || {};
    const rounds = config.rules?.rounds ?? '—';
    const rIndex = (frame.roundIndex ?? 0) + 1;
    this.els.hud.innerHTML = `
      <span class="canvas-chip">${esc(config.arena?.name || '场地')}</span>
      <span class="canvas-chip subtle">R${rIndex} / ${esc(rounds)}</span>
      <span class="canvas-chip subtle mono">t=${fmtNum(frame.t, 2)}s</span>
      ${this.playing ? '<span class="canvas-chip accent">播放中</span>' : '<span class="canvas-chip subtle">已暂停</span>'}`;
    const score = this.replay.result?.score || [0, 0];
    if (this.els.canvasScore) {
      this.els.canvasScore.innerHTML = `<span class="live-score a">${fmtNum(score[0], 0)}</span><span class="live-score-sep">:</span><span class="live-score b">${fmtNum(score[1], 0)}</span>`;
    }
  }

  updateTimeLabel() {
    if (!this.els.time || !this.replay) return;
    const frames = this.replay.frames;
    const total = frames[frames.length - 1]?.t ?? 0;
    const current = frames[this.frameIndex]?.t ?? 0;
    this.els.time.textContent = `${fmtTime(current, true)} / ${fmtTime(total, true)}`;
    const tl = this.els.timeline;
    if (tl) {
      const ratio = frames.length > 1 ? this.frameIndex / (frames.length - 1) : 0;
      tl.style.setProperty('--progress', `${(ratio * 100).toFixed(2)}%`);
    }
  }

  /* ================================================================== */
  /* 3D 回放                                                             */
  /* ================================================================== */

  wire3dControls(root) {
    $$('[data-viewmode]', root).forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.viewmode === '3d' ? '3d' : '2d';
        if (mode !== this.viewMode) this.applyViewMode(mode, { persist: true });
      });
    });
    $$('#replay-3d-camera [data-cam]', root).forEach((btn) => {
      btn.addEventListener('click', () => {
        this.renderer3d?.setCameraPreset(btn.dataset.cam || 'overview');
        $$('#replay-3d-camera [data-cam]', root).forEach((b) => b.classList.toggle('active', b === btn));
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
          console.warn('[lite3-arena] 恢复 2D 回放渲染失败', err);
        }
      });
    }
    if (!opts.silent) {
      toast(is3d ? '回放已切换到 3D 视角' : '回放已切换到 2D 俯视', 'info', 1800);
    }
  }

  /** 每次初始化 3D 前换一块全新的 canvas，避免 WebGL 上下文被 forceContextLoss 后无法复用。 */
  _refresh3dCanvas() {
    const old = this.els.canvas3d;
    if (!old) return old;
    const fresh = old.cloneNode(false);
    fresh.id = old.id;
    fresh.className = old.className;
    fresh.setAttribute('aria-label', old.getAttribute('aria-label') || '3D 回放视角');
    old.replaceWith(fresh);
    this.els.canvas3d = fresh;
    return fresh;
  }

  async ensure3d() {
    if (this.renderer3d && this.renderer3d.ready) {
      this.renderer3d.resize();
      this.sync3dReplay();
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
          this.update3dStats(fps);
          this.app.setFooter({ fps });
        },
      });
      const cfg = (this.replay && this.replay.config) || {};
      r.setConfig(cfg);
      r.setArena(
        cfg.arena || (state.meta && state.meta.arenas && state.meta.arenas[0]) || null,
        (cfg.agents || []).map((a, i) => ({
          name: a.display_name || (i === 0 ? 'A 队' : 'B 队'),
          fovDeg: a.sensor && typeof a.sensor === 'object' ? a.sensor.fov_deg : undefined,
          rangeM: a.sensor && typeof a.sensor === 'object' ? a.sensor.range_m : undefined,
        }))
      );
      const res = await r.init();
      this.set3dLoading(false);
      if (!res.ok) {
        const msg = res.error || '3D 初始化失败';
        this._3dError = msg;
        this.show3dError(msg);
        toast(`3D 回放不可用：${msg}`, 'warn', 5200);
        this.applyViewMode('2d', { persist: false, silent: true });
        return null;
      }
      this.renderer3d = r;
      this.sync3dReplay();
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

  sync3dReplay() {
    if (this.viewMode !== '3d' || !this.renderer3d || !this.renderer3d.ready || !this.replay) return;
    this.renderer3d.loadReplay(this.replay);
    const frame = this.replay.frames[this.frameIndex];
    if (frame) this.renderer3d.seekReplay(frame.t, true);
    this.renderer3d.setAnimating(this.playing);
    this.update3dStats();
  }

  dispose3d() {
    if (this.renderer3d) {
      try {
        this.renderer3d.dispose();
      } catch (err) {
        console.warn('[lite3-arena] 释放 3D 回放资源失败', err);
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
    const backend = st.backend || '运动学演示';
    const fps = fpsOverride || st.fps || 0;
    const tris = st.triangles ? ` · ${(st.triangles / 1000).toFixed(0)}k 三角形/帧` : '';
    els.stats3dText.textContent = `3D · ${qualityText} · ${backend} · ${fps} FPS${tris}`;
    els.stats3d?.classList.toggle('hw', st.quality !== 'low');
    els.stats3d?.classList.toggle('sw', st.quality === 'low');
    els.stats3d?.classList.toggle('mujoco', backend.startsWith('MuJoCo'));
    els.stats3d?.classList.toggle('planar', !backend.startsWith('MuJoCo'));
  }

  updateControls() {
    const playBtn = this.els.play;
    if (playBtn) {
      playBtn.innerHTML = this.playing ? icon('pause', 15) : icon('play', 15);
      playBtn.classList.toggle('playing', this.playing);
    }
    const gif = $('#r-export-gif', this.els.root);
    const html = $('#r-export-html', this.els.root);
    const canExport = Boolean(this.sessionIdForExport) && !isMock();
    [gif, html].forEach((btn) => {
      if (!btn) return;
      btn.disabled = !canExport;
      btn.title = canExport
        ? '导出当前会话回放'
        : isMock()
          ? 'Mock 模式下不生成真实文件'
          : '从会话录像导出（需会话 ID）';
    });
    if (this.els.timeline) this.els.timeline.value = String(this.frameIndex);
  }

  renderEmptyState(message = '') {
    if (!this.els.empty) return;
    this.els.empty.classList.remove('hidden');
    this.els.empty.innerHTML = emptyStateWidget(
      'replay',
      '尚未加载回放',
      message || '从右上角选择回放并点击「加载」；对战视图结束后可直接加载当前会话回放，或上传本地 replay.json。'
    );
  }

  /* ================================================================== */
  /* 右侧信息                                                            */
  /* ================================================================== */

  renderResult() {
    const container = this.els.result;
    if (!container) return;
    const replay = this.replay;
    if (!replay) {
      container.innerHTML = '<div class="empty small">尚未加载回放</div>';
      return;
    }
    const config = replay.config || {};
    const names = (config.agents || []).map((a, i) => a.display_name || (i === 0 ? 'A 队' : 'B 队'));
    const result = replay.result || {};
    const score = result.score || [0, 0];
    const rounds = extractRounds(result);
    const headline = resultHeadline(result, names);
    const statsPlayers = result.stats?.dogs || result.stats?.per_dog || null;
    const metricsHtml = statsPlayers ? dogMetricsTable(result) : this.localMetricsTable();
    container.innerHTML = `
      ${headline}
      <div class="replay-meta">
        <div><span class="muted">场地</span><b>${esc(config.arena?.name || '—')}</b></div>
        <div><span class="muted">种子</span><b class="mono">${esc(config.seed ?? '—')}</b></div>
        <div><span class="muted">后端</span><b class="mono">${esc(config.backend || 'planar')}</b></div>
        <div><span class="muted">回合</span><b class="mono">${rounds.length || config.rules?.rounds || '—'}</b></div>
        <div><span class="muted">帧数</span><b class="mono">${replay.frames.length} @ ${fmtNum(replay.fps, 0)}fps</b></div>
        <div><span class="muted">比分</span><b class="mono">${fmtNum(score[0], 0)} : ${fmtNum(score[1], 0)}</b></div>
      </div>
      <div class="subhead">每狗指标</div>
      ${metricsHtml}`;
  }

  localMetricsTable() {
    const stats = this.localStats;
    const names = (this.replay?.config?.agents || []).map((a, i) => a.display_name || (i === 0 ? 'A 队' : 'B 队'));
    if (!stats) return '<div class="empty small">无统计数据</div>';
    const rows = [
      ['移动距离', (d) => `${fmtNum(d.distance_traveled_m, 2)} m`],
      ['最高速度', (d) => `${fmtNum(d.max_speed, 2)} m/s`],
      ['最小离界', (d) => (d.min_boundary_clearance_m == null ? '—' : `${fmtNum(d.min_boundary_clearance_m, 3)} m`)],
      ['空转时长', (d) => `${fmtNum(d.idle_time_s, 2)} s`],
    ];
    return `<table class="data-table compact metrics-table">
      <thead><tr><th>指标</th><th class="col-a">${esc(names[0])}</th><th class="col-b">${esc(names[1])}</th></tr></thead>
      <tbody>
        ${rows
          .map(
            ([label, fn]) =>
              `<tr><td>${label}</td><td class="mono">${fn(stats.dogs[0])}</td><td class="mono">${fn(stats.dogs[1])}</td></tr>`
          )
          .join('')}
        ${stats.closestApproach != null ? `<tr><td>双方最近距离</td><td class="mono" colspan="2">${fmtNum(stats.closestApproach, 3)} m</td></tr>` : ''}
      </tbody></table>`;
  }

  renderRounds() {
    const container = this.els.rounds;
    if (!container) return;
    const result = this.replay?.result;
    const rounds = extractRounds(result);
    container.innerHTML = rounds.length
      ? roundsTable(rounds)
      : '<div class="empty small">该回放没有回合判定数据</div>';
  }

  renderEvents() {
    const container = this.els.events;
    if (!container) return;
    const frames = this.replay?.frames || [];
    const events = [];
    frames.forEach((frame, fi) => {
      for (const ev of frame.events || []) {
        events.push({ ...ev, frameIndex: fi });
      }
    });
    if (!events.length) {
      container.innerHTML = '<span class="muted small">该回放没有事件记录</span>';
      return;
    }
    container.innerHTML = `<span class="event-jump-label">${icon('flag', 12)} 事件跳转</span>${events
      .slice(0, 40)
      .map(
        (ev) =>
          `<button class="event-jump tone-${outcomeTone(ev.type)}" data-event-frame="${ev.frameIndex}" title="${esc(ev.text)}（t=${fmtNum(ev.t, 2)}s）">
            <span class="mono">${fmtNum(ev.t, 1)}s</span>${esc(ev.text.length > 16 ? `${ev.text.slice(0, 16)}…` : ev.text)}
          </button>`
      )
      .join('')}`;
    container.querySelectorAll('[data-event-frame]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.playing = false;
        this.stopLoop();
        this.jumpToEvent(Number(btn.dataset.eventFrame));
        this.updateControls();
      });
    });
  }

  renderReplayList() {
    const container = this.els.list;
    if (!container) return;
    const list = this.sourceList;
    if (this.els.listCount) this.els.listCount.textContent = `${list.length} 条`;
    if (!list.length) {
      container.innerHTML = '<div class="empty small">暂无已保存回放（后端 /api/meta → replays 为空）</div>';
      return;
    }
    container.innerHTML = list
      .map(
        (r) => `<div class="replay-list-item" data-replay-list="${esc(r.replay_id)}">
          <div class="replay-list-main">
            <span class="mono replay-list-id">${esc(r.replay_id)}</span>
            <span class="muted small">${esc((r.created_at || '').slice(0, 16).replace('T', ' '))}</span>
          </div>
          <button class="btn btn-xs" data-load-replay="${esc(r.replay_id)}">载入</button>
        </div>`
      )
      .join('');
    container.querySelectorAll('[data-load-replay]').forEach((btn) => {
      btn.addEventListener('click', () => this.loadReplayById(btn.dataset.loadReplay));
    });
    this.renderListActiveState();
  }

  renderListActiveState() {
    const current = this.replay?.replayId;
    $$('[data-replay-list]', this.els.root).forEach((item) => {
      item.classList.toggle('active', item.dataset.replayList === current);
    });
  }

  /* ================================================================== */
  /* 导出                                                                */
  /* ================================================================== */

  async export(kind) {
    if (!this.replay) {
      toast('请先加载回放', 'warn');
      return;
    }
    if (kind === 'json' || !this.sessionIdForExport || isMock()) {
      if (kind === 'json') {
        const raw = this.raw || this.replay.raw;
        if (!raw) {
          toast('没有可下载的原始回放数据', 'warn');
          return;
        }
        downloadText(`${this.replay.replayId || 'replay'}.json`, JSON.stringify(raw, null, 2));
        toast('回放 JSON 已下载', 'success');
        return;
      }
      if (isMock()) {
        toast('Mock 模式：导出接口返回演示地址，未生成真实文件', 'info', 3600);
        return;
      }
      toast('该回放没有关联会话，无法导出 GIF/HTML；可下载 JSON 后离线查看', 'warn');
      return;
    }
    try {
      const res = await api.exportSession(this.sessionIdForExport, kind);
      const url = res?.url;
      if (url) {
        window.open(url, '_blank');
        toast(`已生成导出文件：${url}`, 'success');
      } else {
        toast('导出完成，但未返回下载地址', 'warn');
      }
    } catch (err) {
      toast(`导出失败：${err.message}`, 'error');
    }
  }
}

export default ReplayView;

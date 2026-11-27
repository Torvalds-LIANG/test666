/**
 * 应用入口：后端探测、全局导航、hash 路由、页脚状态、视图生命周期。
 */

import { $, $$, esc, icon, toast, fmtClock } from './js/ui.js';
import {
  state, loadLabConfig, loadTournamentConfig,
} from './js/state.js';
import { initBackend } from './js/api.js';
import { MatchView } from './js/views/match.js';
import { ArenaView } from './js/views/arena.js';
import { LabView } from './js/views/lab.js';
import { TournamentView } from './js/views/tournament.js';
import { TrainingView } from './js/views/training.js';
import { ReplayView } from './js/views/replay.js';
import { BugfindView } from './js/views/bugfind.js';

const NAV_ITEMS = [
  { id: 'match', label: '对战', icon: 'bolt' },
  { id: 'arena', label: '场地', icon: 'arena' },
  { id: 'lab', label: '策略实验室', icon: 'flask' },
  { id: 'tournament', label: '锦标赛', icon: 'trophy' },
  { id: 'training', label: '训练赛', icon: 'target' },
  { id: 'replay', label: '回放', icon: 'replay' },
  { id: 'bugfind', label: '缺陷搜索', icon: 'bug' },
];

class App {
  constructor() {
    this.views = {};
    this.current = null;
    this.footer = { fps: 0, session: '无会话' };
    this.navEl = null;
    this.mainEl = null;
  }

  /* ================================================================== */

  async boot() {
    this.buildNav();
    this.mainEl = $('#app-main');
    this.setFooter({ mode: '初始化中…' });
    this.setStatus('正在探测后端…');

    const meta = await initBackend();
    state.version = meta?.version || '—';
    state.lab = loadLabConfig(meta);
    state.tournament = loadTournamentConfig(meta);

    this.updateModeChrome(meta);
    this.views = {
      match: new MatchView(this),
      arena: new ArenaView(this),
      lab: new LabView(this),
      tournament: new TournamentView(this),
      training: new TrainingView(this),
      replay: new ReplayView(this),
      bugfind: new BugfindView(this),
    };

    window.addEventListener('hashchange', () => this.route());
    this.route();
    this.tickClock();
    setInterval(() => this.tickClock(), 1000);

    if (state.mode === 'mock') {
      const reason = state.modeReason && !state.modeReason.includes('mock=1') ? `（原因：${state.modeReason}）` : '';
      setTimeout(() => {
        toast(`未检测到真实后端，已进入 Mock 演示模式${reason}。所有视图使用内置演示数据。`, 'warn', 5200);
      }, 600);
    }
  }

  buildNav() {
    const nav = $('#main-nav');
    if (!nav) return;
    nav.innerHTML = NAV_ITEMS.map(
      (item) =>
        `<a class="nav-item" href="#${item.id}" data-nav="${item.id}">${icon(item.icon, 15)}<span>${esc(item.label)}</span></a>`
    ).join('');
    this.navEl = nav;
  }

  updateModeChrome(meta) {
    const pill = $('#backend-pill');
    const label = $('#backend-label');
    const version = $('#app-version');
    if (version) version.textContent = `v${meta?.version || '—'}`;
    document.title = `Lite3 对抗策略仿真平台 · v${meta?.version || '—'}`;
    if (pill && label) {
      if (state.mode === 'real') {
        pill.className = 'backend-pill backend-real';
        label.textContent = '后端已连接';
        pill.title = `真实后端：${location.origin}`;
      } else {
        pill.className = 'backend-pill backend-mock';
        label.textContent = 'Mock 演示模式';
        pill.title = state.modeReason || '未检测到后端，使用内置演示数据';
      }
    }
    this.setFooter({ mode: state.mode === 'real' ? '实时后端' : 'Mock 演示模式' });
    document.body.classList.toggle('mode-mock', state.mode === 'mock');
  }

  /* ================================================================== */

  go(routeId) {
    if (!routeId) return;
    const hash = `#${routeId}`;
    if (location.hash === hash) {
      this.route();
      return;
    }
    location.hash = hash;
  }

  route() {
    const raw = (location.hash || '#match').replace(/^#/, '').split('?')[0];
    const id = this.views[raw] ? raw : 'match';
    this.show(id);
  }

  show(id) {
    if (this.current && typeof this.current.deactivate === 'function') {
      try {
        this.current.deactivate();
      } catch (err) {
        console.warn('[lite3-arena] 视图退出异常', err);
      }
    }
    const view = this.views[id];
    if (!view) return;
    const main = this.mainEl;
    main.innerHTML = '';
    state.lastRoute = id;
    try {
      view.mount(main);
      if (typeof view.activate === 'function') view.activate();
    } catch (err) {
      console.warn('[lite3-arena] 视图挂载失败', id, err);
      main.innerHTML = `<div class="view"><div class="error-box">视图加载失败：${esc(err.message)}</div></div>`;
    }
    this.current = view;
    $$('#main-nav [data-nav]').forEach((a) => {
      a.classList.toggle('active', a.dataset.nav === id);
    });
    this.setFooter({ view: view.title || id });
    this.setStatus(`${view.title || id} 视图就绪`);
  }

  reloadView() {
    if (this.current) this.show(this.current.id);
  }

  /* ================================================================== */

  setFooter(patch) {
    Object.assign(this.footer, patch || {});
    const f = this.footer;
    const modeEl = $('#status-mode');
    if (modeEl) modeEl.textContent = f.mode || '—';
    const fpsEl = $('#status-fps');
    if (fpsEl) fpsEl.textContent = f.fps ? `${f.fps} FPS` : '-- FPS';
    const resEl = $('#status-res');
    if (resEl) resEl.textContent = `${window.innerWidth}×${window.innerHeight} @${(window.devicePixelRatio || 1).toFixed(1)}x`;
    const sessEl = $('#status-session');
    if (sessEl) sessEl.textContent = f.session || '无会话';
  }

  setStatus(message) {
    const el = $('#status-message');
    if (el) el.textContent = message;
  }

  tickClock() {
    const el = $('#status-clock');
    if (el) el.textContent = fmtClock();
    this.setFooter({});
  }
}

/* ------------------------------------------------------------------ */

const app = new App();
window.__LITE3_APP__ = app;

app.boot().catch((err) => {
  console.warn('[lite3-arena] 启动失败', err);
  const main = document.getElementById('app-main');
  if (main) {
    main.innerHTML = `<div class="view"><div class="error-box">应用启动失败：${esc(err.message)}。请检查浏览器控制台或后端服务。</div></div>`;
  }
});

// 捕获未处理异常，避免控制台报错闪现导致体验中断（仅记录 warning）
window.addEventListener('error', (ev) => {
  if (ev?.message) console.warn('[lite3-arena] 未捕获错误：', ev.message);
});
window.addEventListener('unhandledrejection', (ev) => {
  console.warn('[lite3-arena] 未处理的 Promise 拒绝：', ev?.reason?.message || ev?.reason);
});

export default app;

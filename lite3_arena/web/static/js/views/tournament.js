/**
 * 锦标赛视图：多策略选择（含参数）、实验参数、进度轮询、
 * Elo 排行、胜率热力矩阵、结局分布、指标对比、对局明细与报告下载。
 */

import {
  $, $$, esc, fmtNum, fmtPct, toast, modal, icon, downloadText, confirmDialog,
} from '../ui.js';
import {
  state, saveTournamentConfig, strategyById, presetList, strategyName, presetProfile,
  knownStrategyParams,
} from '../state.js';
import { api, isMock } from '../api.js';
import { mockTournamentCsv, mockTournamentReportHtml } from '../mock.js';
import {
  renderParams, emptyState, loadingRow, outcomeLabel, outcomeTone, resultScore,
} from '../widgets.js';

const OUTCOME_SEGMENTS = [
  { key: 'opp_out', label: '逼出对手', tone: 'success' },
  { key: 'win_out', label: '逼出对手', tone: 'success' },
  { key: 'self_out', label: '被逼出界', tone: 'danger' },
  { key: 'lose_out', label: '被逼出界', tone: 'danger' },
  { key: 'collision', label: '碰撞', tone: 'collision' },
  { key: 'timeout_draw', label: '超时平局', tone: 'muted' },
  { key: 'timeout', label: '超时', tone: 'muted' },
  { key: 'both_out', label: '双方出界', tone: 'warning' },
  { key: 'fell', label: '移动失效', tone: 'danger' },
  { key: 'a_fell', label: '移动失效', tone: 'danger' },
  { key: 'b_fell', label: '移动失效', tone: 'danger' },
  { key: 'a_out', label: 'A 出界', tone: 'warning' },
  { key: 'b_out', label: 'B 出界', tone: 'warning' },
  { key: 'loss', label: '输掉比赛', tone: 'danger' },
  { key: 'draw', label: '平局', tone: 'muted' },
  { key: 'timeout_judge_a', label: '超时判 A', tone: 'info' },
  { key: 'timeout_judge_b', label: '超时判 B', tone: 'info' },
  { key: 'error', label: '运行错误', tone: 'danger' },
];

const OUTCOME_LEGEND_KEYS = ['opp_out', 'win_out', 'self_out', 'lose_out', 'collision', 'timeout_draw', 'timeout', 'both_out'];

export class TournamentView {
  constructor(app) {
    this.app = app;
    this.id = 'tournament';
    this.title = '锦标赛';
    this.els = {};
    this.task = null;
    this.pollTimer = null;
    this.sort = { key: 'elo', dir: -1 };
    this.expanded = new Set();
    this.autoDemoStarted = false;
    this.startTs = 0;
  }

  /* ================================================================== */

  mount(root) {
    const meta = state.meta || {};
    const setups = state.tournament;
    // 与训练赛/缺陷搜索保持一致：真人遥控接口不能进入离线批量任务
    const strategies = (meta.strategies || []).filter((s) => s.id !== 'human');
    const arenas = meta.arenas || [];
    const sensors = presetList('sensors');
    const rulesList = presetList('rules');

    root.innerHTML = `
      <div class="view view-tournament">
        <aside class="tour-side scroll-y">
          <section class="panel">
            <div class="panel-head">
              <h3>${icon('trophy', 13)} 参赛策略</h3>
              <span class="muted small" id="t-count">${setups.strategyIds.length} 个</span>
            </div>
            <div class="panel-body strategy-picker" id="t-strategy-picker"></div>
          </section>
          <section class="panel">
            <div class="panel-head"><h3>${icon('target', 13)} 实验参数</h3></div>
            <div class="panel-body form-stack">
              <div class="form-grid two">
                <label class="field"><span>每对种子数</span><input class="input mono" id="t-seeds" type="number" min="1" max="1000" value="${esc(setups.seedsPerPair)}" title="每对策略的独立种子数（1~1000）"></label>
                <label class="field"><span>并行度</span><input class="input mono" id="t-workers" type="number" min="0" max="64" value="${esc(setups.maxWorkers)}" title="0 = 自动（CPU 核数-1）"></label>
                <label class="field"><span>感知难度</span><select class="input" id="t-sensor">${sensorOptions(sensors, setups.sensor)}</select></label>
                <label class="field"><span>规则预设</span><select class="input" id="t-rules">${ruleOptions(rulesList, setups.rules)}</select></label>
                <label class="field"><span>回合数（覆盖）</span><input class="input mono" id="t-rules-rounds" type="number" min="1" max="20" value="${esc(this.ruleFieldValue('rounds'))}" title="覆盖规则预设的回合数"></label>
                <label class="field"><span>单回合时长 s（超时）</span><input class="input mono" id="t-rules-seconds" type="number" min="1" max="600" step="1" value="${esc(this.ruleFieldValue('round_seconds'))}" title="覆盖规则预设的单回合时长（秒）"></label>
                <label class="field"><span>种子基数</span><input class="input mono" id="t-seedbase" type="number" value="${esc(setups.seedBase)}"></label>
                <label class="field field-inline"><span>保存回放</span><label class="switch"><input type="checkbox" id="t-save-replays" ${setups.saveReplays ? 'checked' : ''}><span class="switch-track"></span></label></label>
              </div>
              <div class="field field-inline" style="gap:10px">
                <span>每个场地分别打</span>
                <label class="switch"><input type="checkbox" id="t-arena-mode" ${setups.arenaMode === 'per_arena' ? 'checked' : ''}><span class="switch-track"></span></label>
              </div>
              <div class="muted small" style="margin:-3px 0 1px;line-height:1.45">勾选后：总场次 = 策略对 × 每对种子 × 场地数（每对在每个场地各种子数场）；不勾选：场地轮换，总场次不变。</div>
              <div class="field"><span>场地池（不选则用默认场地池）</span>
                <div class="chip-list" id="t-arenas">
                  ${arenas.map((a) => `<label class="chip ${setups.arenaIds.includes(a.id) ? 'active' : ''}"><input type="checkbox" value="${esc(a.id)}" ${setups.arenaIds.includes(a.id) ? 'checked' : ''}>${esc(a.name)}</label>`).join('')}
                </div>
              </div>
              <p class="muted small" id="t-estimate">对局总数 = 策略对数量 × 每对种子数。Mock 模式会立即生成演示结果。</p>
              <div class="btn-row">
                <button class="btn btn-primary" id="t-start">${icon('play', 13)} 开始锦标赛</button>
                <button class="btn btn-ghost" id="t-cancel" disabled>取消</button>
              </div>
              <div class="field" style="margin-top:4px">
                <span>历史结果（服务重启后可载入）</span>
                <select class="input" id="t-history"><option value="">加载中…</option></select>
              </div>
            </div>
          </section>
        </aside>
        <section class="tour-main scroll-y">
          <section class="panel progress-panel" id="t-progress-panel"></section>
          <div id="t-results"></div>
        </section>
      </div>`;

    this.els = {
      root,
      picker: $('#t-strategy-picker', root),
      count: $('#t-count', root),
      progress: $('#t-progress-panel', root),
      results: $('#t-results', root),
      start: $('#t-start', root),
      cancel: $('#t-cancel', root),
      history: $('#t-history', root),
    };

    this.renderPicker(strategies);
    this.bind(root);
    this.syncRuleFields(root);
    this.refreshEstimate(root);
    this.renderProgress();
    if (this.task?.result) this.renderResults();
    else if (this.task) this.renderProgress();
    this.loadHistory();
    try {
      const autoTask = new URLSearchParams(location.search).get('task');
      if (autoTask) this.loadHistorical(autoTask);
    } catch (err) {
      console.warn('[lite3-arena] task 参数解析失败', err);
    }

    if (state.mode === 'mock' && !this.task && !this.autoDemoStarted) {
      this.autoDemoStarted = true;
      setTimeout(() => {
        if (this.task) return;
        this.startTournament({ demoFast: true, silent: true });
      }, 400);
    }
  }

  activate() {
    this._active = true;
  }

  deactivate() {
    this._active = false;
  }

  async loadHistory() {
    const select = this.els.history;
    if (!select) return;
    try {
      const data = await api.tournamentHistory(20);
      const tasks = data.tasks || [];
      select.innerHTML = '<option value="">最近完成的锦标赛…</option>' + tasks
        .map((t) => {
          const rounds = t.rounds ? ` · ${t.rounds} 回合` : '';
          return `<option value="${esc(t.task_id)}">${esc(t.task_id)} · ${esc(t.done)} 场 · ${esc(t.strategy_count)} 策略${esc(rounds)}</option>`;
        })
        .join('');
    } catch (err) {
      select.innerHTML = '<option value="">历史列表不可用</option>';
      console.warn('[lite3-arena] 读取历史锦标赛失败', err);
    }
  }

  async loadHistorical(taskId) {
    try {
      toast(`正在载入历史结果 ${taskId}…`, 'info', 1800);
      const st = await api.tournamentStatus(taskId);
      this.task = {
        id: taskId,
        status: st.status,
        progress: st.progress,
        result: st.result,
        reportUrl: st.report_url,
        error: st.error,
      };
      this.renderProgress();
      if (this.task.result) this.renderResults();
      if (st.status === 'done') toast(`已载入 ${taskId}（${st.progress?.done || 0} 场）`, 'success');
    } catch (err) {
      toast(`载入历史结果失败：${err.message}`, 'error');
    }
  }

  bind(root) {
    $('#t-start', root)?.addEventListener('click', () => this.startTournament({}));
    $('#t-cancel', root)?.addEventListener('click', () => this.cancelTournament());
    $('#t-history', root)?.addEventListener('change', (ev) => {
      if (ev.target.value) this.loadHistorical(ev.target.value);
    });
    $('#t-seeds', root)?.addEventListener('change', (ev) => {
      state.tournament.seedsPerPair = Math.max(1, Math.min(1000, Number(ev.target.value) || 1));
      saveTournamentConfig(state.tournament);
      this.refreshEstimate(root);
    });
    $('#t-workers', root)?.addEventListener('change', (ev) => {
      state.tournament.maxWorkers = Math.max(0, Number(ev.target.value) || 0);
      saveTournamentConfig(state.tournament);
    });
    $('#t-sensor', root)?.addEventListener('change', (ev) => {
      state.tournament.sensor = ev.target.value;
      saveTournamentConfig(state.tournament);
    });
    $('#t-rules', root)?.addEventListener('change', (ev) => {
      state.tournament.rules = ev.target.value;
      state.tournament.rulesRounds = null;
      state.tournament.rulesRoundSeconds = null;
      saveTournamentConfig(state.tournament);
      this.syncRuleFields(root);
      this.refreshEstimate(root);
    });
    $('#t-rules-rounds', root)?.addEventListener('change', (ev) => {
      state.tournament.rulesRounds = Math.max(1, Math.min(20, Math.round(Number(ev.target.value) || 1)));
      ev.target.value = state.tournament.rulesRounds;
      saveTournamentConfig(state.tournament);
      this.refreshEstimate(root);
    });
    $('#t-rules-seconds', root)?.addEventListener('change', (ev) => {
      state.tournament.rulesRoundSeconds = Math.max(1, Math.min(600, Number(ev.target.value) || 1));
      ev.target.value = state.tournament.rulesRoundSeconds;
      saveTournamentConfig(state.tournament);
      this.refreshEstimate(root);
    });
    $('#t-arena-mode', root)?.addEventListener('change', (ev) => {
      state.tournament.arenaMode = ev.target.checked ? 'per_arena' : 'rotate';
      saveTournamentConfig(state.tournament);
      this.refreshEstimate(root);
    });
    $('#t-seedbase', root)?.addEventListener('change', (ev) => {
      state.tournament.seedBase = Number(ev.target.value) || 0;
      saveTournamentConfig(state.tournament);
    });
    $('#t-save-replays', root)?.addEventListener('change', (ev) => {
      state.tournament.saveReplays = ev.target.checked;
      saveTournamentConfig(state.tournament);
    });
    $('#t-arenas', root)?.addEventListener('change', () => {
      const checked = $$('#t-arenas input:checked', root).map((i) => i.value);
      state.tournament.arenaIds = checked;
      $$('#t-arenas .chip', root).forEach((chip) => {
        chip.classList.toggle('active', chip.querySelector('input')?.checked);
      });
      saveTournamentConfig(state.tournament);
      this.refreshEstimate(root);
    });
  }

  /* ================================================================== */
  /* 策略选择                                                            */
  /* ================================================================== */

  renderPicker(strategies) {
    const setups = state.tournament;
    const picker = this.els.picker;
    if (!picker) return;
    picker.innerHTML = strategies
      .map((s) => {
        const checked = setups.strategyIds.includes(s.id);
        const expanded = this.expanded.has(s.id);
        const params = setups.params[s.id] || {};
        return `<div class="strategy-pick ${checked ? 'selected' : ''}" data-strategy-id="${esc(s.id)}">
          <div class="strategy-pick-main">
            <label class="chk"><input type="checkbox" data-pick="${esc(s.id)}" ${checked ? 'checked' : ''}></label>
            <div class="strategy-pick-info">
              <span class="cat-badge cat-${esc(s.category || 'unrated')}">${esc(s.category_label || '未评级')}</span>
              <span class="strategy-pick-name">${esc(s.name)}</span>
              ${s.alias ? `<span class="strategy-pick-alias">${esc(s.alias)}</span>` : ''}
              <span class="strategy-pick-id mono">${esc(s.id)}</span>
            </div>
            <button class="btn btn-xs btn-ghost strategy-expand" data-expand="${esc(s.id)}" title="展开参数">${expanded ? '▾' : '▸'}</button>
          </div>
          <div class="strategy-pick-params ${expanded ? '' : 'hidden'}" data-params="${esc(s.id)}"></div>
          <div class="strategy-pick-desc">${esc(s.description || '')}</div>
        </div>`;
      })
      .join('');

    picker.querySelectorAll('[data-expand]').forEach((btn) => {
      btn.addEventListener('click', (ev) => {
        ev.stopPropagation();
        const id = btn.dataset.expand;
        if (this.expanded.has(id)) this.expanded.delete(id);
        else this.expanded.add(id);
        this.renderPicker(strategies);
      });
    });
    picker.querySelectorAll('[data-pick]').forEach((input) => {
      input.addEventListener('change', () => {
        const id = input.dataset.pick;
        const ids = new Set(state.tournament.strategyIds);
        if (input.checked) {
          ids.add(id);
          if (!state.tournament.params[id]) state.tournament.params[id] = defaultsOf(id);
        } else {
          ids.delete(id);
        }
        state.tournament.strategyIds = Array.from(ids);
        saveTournamentConfig(state.tournament);
        this.renderPicker(strategies);
        this.refreshEstimate();
        if (this.els.count) this.els.count.textContent = `${state.tournament.strategyIds.length} 个`;
      });
    });
    // 参数字段
    for (const s of strategies) {
      if (!this.expanded.has(s.id)) continue;
      const box = picker.querySelector(`[data-params="${CSS.escape(s.id)}"]`);
      if (!box) continue;
      const values = knownStrategyParams(s.id, state.tournament.params[s.id]);
      state.tournament.params[s.id] = values;
      renderParams(box, s.params || [], values, (key, value) => {
        state.tournament.params[s.id][key] = value;
        saveTournamentConfig(state.tournament);
      });
    }
    if (this.els.count) this.els.count.textContent = `${state.tournament.strategyIds.length} 个`;
  }

  /* ================================================================== */
  /* 启动 / 轮询                                                         */
  /* ================================================================== */

  buildTournamentBody({ demoFast = false } = {}) {
    const setup = state.tournament;
    const meta = state.meta || {};
    const strategies = setup.strategyIds
      .map((id) => {
        const s = strategyById(id);
        if (!s || s.id === 'human') return null;
        const params = knownStrategyParams(id, setup.params[id]);
        return { id, params, display_name: s.name };
      })
      .filter(Boolean);
    const rules = this.rulesWithOverrides();
    const spawn = resolvePresetObject('spawns', null);
    const body = {
      strategies,
      seeds_per_pair: Number(setup.seedsPerPair) || 1,
      arena_ids: setup.arenaIds || [],
      rules,
      sensor: setup.sensor || 'realistic',
      spawn,
      max_workers: Number(setup.maxWorkers) || 0,
      save_replays: Boolean(setup.saveReplays),
      seed_base: Number(setup.seedBase) || 1000,
    };
    body.arena_mode = setup.arenaMode === 'per_arena' ? 'per_arena' : 'rotate';
    if (isMock() && demoFast) body.demoFast = true;
    void meta;
    return body;
  }

  rulesPresetData() {
    const list = presetList('rules');
    const found = list.find((p) => p && (p.id === state.tournament.rules)) || list[0] || null;
    return presetProfile(found) || { rounds: 3, round_seconds: 45, inter_round_seconds: 1 };
  }

  ruleFieldValue(kind) {
    const preset = this.rulesPresetData();
    if (kind === 'rounds') {
      return state.tournament.rulesRounds ?? preset.rounds ?? 3;
    }
    return state.tournament.rulesRoundSeconds ?? preset.round_seconds ?? 45;
  }

  syncRuleFields(root) {
    const roundsEl = $('#t-rules-rounds', root);
    const secondsEl = $('#t-rules-seconds', root);
    if (roundsEl) roundsEl.value = this.ruleFieldValue('rounds');
    if (secondsEl) secondsEl.value = this.ruleFieldValue('round_seconds');
  }

  rulesWithOverrides() {
    const preset = this.rulesPresetData();
    const rules = (preset && typeof preset === 'object') ? { ...preset } : {
      contact_mode: 'fault', boundary_mode: 'body', timeout_outcome: 'draw',
    };
    const rounds = Math.max(1, Math.min(20, Math.round(Number(this.ruleFieldValue('rounds')) || 1)));
    const seconds = Math.max(1, Math.min(600, Number(this.ruleFieldValue('round_seconds')) || 1));
    rules.rounds = rounds;
    rules.round_seconds = seconds;
    const inter = Number(rules.inter_round_seconds) || 0;
    rules.max_match_seconds = Math.max(
      Number(rules.max_match_seconds) || 0,
      rounds * (seconds + inter) + 10,
    );
    return rules;
  }

  refreshEstimate(root = this.els.root) {
    const el = $('#t-estimate', root);
    if (!el) return;
    const setup = state.tournament;
    const n = (setup.strategyIds || []).length;
    const pairs = n >= 2 ? (n * (n - 1)) / 2 : 0;
    const seeds = Number(setup.seedsPerPair) || 1;
    const allArenas = (state.meta?.arenas || []).length || 0;
    const arenaCount = setup.arenaMode === 'per_arena'
      ? ((setup.arenaIds && setup.arenaIds.length) || allArenas || 1)
      : 1;
    const total = Math.round(pairs * seeds * arenaCount);
    const parts = [`策略对 ${pairs}`, `每对种子 ${seeds}`];
    if (setup.arenaMode === 'per_arena') parts.push(`场地 ${arenaCount}`);
    const rounds = Number(this.ruleFieldValue('rounds')) || 1;
    const seconds = Number(this.ruleFieldValue('round_seconds')) || 1;
    const base = `预计 ${total} 场对局（${parts.join(' × ')}；规则 ${rounds} 回合×${seconds}s）`;
    let tail = '';
    if (total > 50000) {
      tail = '。⚠️ 场次很大：正式规则下通常要数小时，建议先减少种子或分场地/分种子批次运行（结果可分批导出）。';
    } else if (setup.arenaMode === 'per_arena') {
      tail = '。每对在每个选中场地各打「每对种子数」场。';
    } else {
      tail = '。场地池按场次轮换，不增加总场次。';
    }
    el.textContent = base + tail;
  }

  async startTournament({ demoFast = false, silent = false } = {}) {
    const setup = state.tournament;
    if (!setup.strategyIds || setup.strategyIds.length < 2) {
      toast('至少选择 2 个策略才能开始锦标赛', 'warn');
      return;
    }
    if (!silent) this.renderProgress({ running: true, starting: true });
    try {
      const res = await api.createTournament(this.buildTournamentBody({ demoFast }));
      this.task = {
        id: res.tournament_id,
        status: 'running',
        progress: { done: 0, total: 0 },
        result: null,
        reportUrl: api.tournamentReportUrl(res.tournament_id),
      };
      this.startTs = Date.now();
      this.renderProgress();
      this.schedulePoll();
      if (!silent) toast('锦标赛任务已提交，正在排队执行…', 'info');
    } catch (err) {
      console.warn('[lite3-arena] 创建锦标赛失败', err);
      toast(`创建锦标赛失败：${err.message}`, 'error');
      this.renderProgress({ error: err.message });
    }
  }

  schedulePoll() {
    clearTimeout(this.pollTimer);
    const tick = async () => {
      if (!this.task || !['running', 'queued'].includes(this.task.status)) return;
      try {
        const st = await api.tournamentStatus(this.task.id);
        this.task.status = st.status || 'running';
        this.task.progress = st.progress || this.task.progress;
        this.task.result = st.result || this.task.result;
        this.task.reportUrl = st.report_url || this.task.reportUrl;
        this.task.error = st.error || null;
        this.renderProgress();
        if (this.task.status === 'running') {
          this.pollTimer = setTimeout(tick, 700);
        } else if (this.task.status === 'done') {
          this.renderProgress();
          this.renderResults();
          toast(`锦标赛完成：${this.task.progress?.done || 0} 场对局`, 'success');
        } else if (this.task.status === 'cancelled') {
          this.renderProgress();
          toast('锦标赛已取消', 'warn');
        } else if (this.task.status === 'error') {
          this.renderProgress();
          toast(`锦标赛失败：${this.task.error || '未知错误'}`, 'error');
        }
      } catch (err) {
        console.warn('[lite3-arena] 锦标赛进度查询失败', err);
        this.task.error = err.message;
        this.pollTimer = setTimeout(tick, 2000);
      }
    };
    tick();
  }

  async cancelTournament() {
    if (!this.task) return;
    const ok = await confirmDialog('取消锦标赛', '确定取消当前锦标赛任务吗？已完成的对局结果将保留。', '取消任务');
    if (!ok) return;
    try {
      await api.cancelTournament(this.task.id);
      this.task.status = 'cancelled';
      this.renderProgress();
      toast('已请求取消锦标赛', 'info');
    } catch (err) {
      toast(`取消失败：${err.message}`, 'error');
    }
  }

  /* ================================================================== */
  /* 进度面板                                                            */
  /* ================================================================== */

  renderProgress(opts = {}) {
    const el = this.els.progress;
    if (!el) return;
    const task = this.task;
    if (!task) {
      el.innerHTML = `<div class="panel-head"><h3>任务进度</h3><span class="badge tone-muted">空闲</span></div>
        <div class="panel-body">
          ${emptyState('trophy', '尚未运行锦标赛', '在左侧勾选策略并设置参数，点击「开始锦标赛」。Mock 模式会自动运行一个演示锦标赛。')}
        </div>`;
      if (this.els.cancel) this.els.cancel.disabled = true;
      return;
    }
    const total = Number(task.progress?.total) || 0;
    const done = Number(task.progress?.done) || 0;
    const pct = total > 0 ? Math.min(100, (done / total) * 100) : 0;
    const running = ['running', 'queued'].includes(task.status);
    const elapsed = this.startTs ? (Date.now() - this.startTs) / 1000 : 0;
    const statusText =
      {
        running: total === 0 ? '初始化中…' : `运行中 ${done}/${total}`,
        done: `已完成 ${done}/${total} 场`,
        cancelled: '已取消',
        error: '执行失败',
      }[task.status] || task.status;
    const statusTone = task.status === 'done' ? 'success' : task.status === 'error' ? 'danger' : task.status === 'cancelled' ? 'muted' : 'accent';
    const result = task.result;
    const strategyCount = result?.config?.strategies?.length || state.tournament.strategyIds.length;
    const matchCount = result?.matches?.length || total;
    const duration = result?.elapsed_s != null ? `${fmtNum(result.elapsed_s, 1)}s` : running ? `${fmtNum(elapsed, 1)}s` : '—';
    el.innerHTML = `
      <div class="panel-head">
        <h3>任务进度</h3>
        <span class="badge tone-${statusTone}">${esc(statusText)}</span>
      </div>
      <div class="panel-body">
        <div class="progress-row">
          <div class="progress-bar"><div class="progress-fill ${task.status === 'error' ? 'error' : ''}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="mono progress-pct">${pct.toFixed(0)}%</span>
        </div>
        <div class="progress-meta">
          <span>${icon('cpu', 11)} 并行度 ${esc(state.tournament.maxWorkers || 0)}（0=自动）</span>
          <span>${icon('seed', 11)} 每对 ${esc(state.tournament.seedsPerPair)} 种子</span>
          <span>${icon('arena', 11)} 场地 ${esc((state.tournament.arenaIds || []).length || '默认池')}</span>
          <span>${icon('pulse', 11)} 感知 ${esc(state.tournament.sensor || 'realistic')}</span>
          <span>${icon('layers', 11)} 回放 ${state.tournament.saveReplays ? '保存' : '不保存'}</span>
        </div>
        ${result ? `<div class="download-row">
          <button class="btn btn-sm" data-download="report">${icon('download', 12)} 下载报告 HTML</button>
          <button class="btn btn-sm" data-download="json">${icon('download', 12)} result.json</button>
          <button class="btn btn-sm" data-download="csv">${icon('download', 12)} matches.csv</button>
        </div>` : ''}
        ${task.status === 'error' ? `<div class="error-box">${icon('warn', 14)} ${esc(task.error || '未知错误')}</div>` : ''}
        ${running ? loadingRow('对局批量执行中，结果将自动刷新…') : ''}
      </div>`;
    if (this.els.cancel) this.els.cancel.disabled = !running;
    el.querySelectorAll('[data-download]').forEach((btn) => {
      btn.addEventListener('click', () => this.download(btn.dataset.download));
    });
  }

  /* ================================================================== */
  /* 结果渲染                                                            */
  /* ================================================================== */

  renderResults() {
    const container = this.els.results;
    if (!container) return;
    const result = this.task?.result;
    if (!result) {
      container.innerHTML = '';
      return;
    }
    const ratings = ratingsArray(result);
    const order = [...ratings].sort((a, b) => Number(b.elo || 0) - Number(a.elo || 0)).map((r) => r.key);
    const matches = Array.isArray(result.matches) ? result.matches : [];
    const totalMatches = Number(result.matches_count ?? matches.length) || 0;
    const truncated = result.matches_truncated === true || matches.length < totalMatches;
    container.innerHTML = `
      <div class="stat-cards">
        <div class="stat-card"><span class="stat-label">参赛策略</span><span class="stat-value mono">${ratings.length}</span></div>
        <div class="stat-card"><span class="stat-label">对局总数</span><span class="stat-value mono">${totalMatches}</span></div>
        <div class="stat-card"><span class="stat-label">场地数</span><span class="stat-value mono">${(result.config?.arena_ids || []).length || '—'}</span></div>
        <div class="stat-card"><span class="stat-label">耗时</span><span class="stat-value mono">${fmtNum(result.elapsed_s, 1)}s</span></div>
        <div class="stat-card"><span class="stat-label">每对种子</span><span class="stat-value mono">${result.config?.seeds_per_pair ?? '—'}</span></div>
      </div>

      <section class="panel">
        <div class="panel-head"><h3>${icon('trophy', 14)} Elo 排行榜</h3><span class="muted small">点击表头排序</span></div>
        <div class="panel-body no-pad">${renderRatingsTable(ratings, this.sort)}</div>
      </section>

      <div class="result-grid">
        <section class="panel">
          <div class="panel-head"><h3>胜率矩阵</h3><span class="muted small">行 vs 列 · 点击查看对阵</span></div>
          <div class="panel-body matrix-wrap" id="t-matrix">${renderMatrix(result, order)}</div>
        </section>
        <section class="panel">
          <div class="panel-head"><h3>结局分布</h3><span class="muted small">每策略参与回合</span></div>
          <div class="panel-body" id="t-outcomes">${renderOutcomes(result, order)}</div>
        </section>
      </div>

      <section class="panel">
        <div class="panel-head"><h3>指标对比</h3><span class="muted small">胜率 / 平均得分</span></div>
        <div class="panel-body" id="t-metrics-chart">${renderMetricChart(result, order)}</div>
      </section>

      <section class="panel">
        <div class="panel-head"><h3>对局明细</h3><span class="muted small">共 ${totalMatches} 场${truncated ? ' · 大结果模式' : ''}</span></div>
        <div class="panel-body no-pad table-scroll" id="t-matches">${
          truncated
            ? `<div class="empty small">大结果共 ${totalMatches} 场，已省略逐场明细以避免浏览器内存不足。
               请打开 <a href="${esc(this.task.reportUrl || `/api/tournament/${encodeURIComponent(this.task.id)}/report`)}" target="_blank" rel="noopener">完整 HTML 报告</a>
               或下载 <a href="${esc(api.tournamentExportUrl(this.task.id, 'json'))}" target="_blank" rel="noopener">result.json</a> 查看全部对局。</div>`
            : renderMatchTable(matches, order)
        }</div>
      </section>`;

    // 排序表头
    container.querySelectorAll('[data-sort]').forEach((th) => {
      th.addEventListener('click', () => {
        const key = th.dataset.sort;
        if (this.sort.key === key) this.sort.dir *= -1;
        else this.sort = { key, dir: -1 };
        this.renderResults();
      });
    });
    // 矩阵点击
    container.querySelectorAll('[data-matrix-pair]').forEach((cell) => {
      cell.addEventListener('click', () => {
        const [a, b] = cell.dataset.matrixPair.split('|');
        this.showPairModal(a, b);
      });
    });
    // 对局明细中的回放按钮
    container.querySelectorAll('[data-replay-id]').forEach((btn) => {
      btn.addEventListener('click', () => this.openReplay(btn.dataset.replayId));
    });
  }

  openReplay(replayId) {
    state.pendingReplay = { replayId };
    this.app.go('replay');
    toast(`正在载入回放 ${replayId}…`, 'info', 2000);
  }

  showPairModal(keyA, keyB) {
    const result = this.task?.result;
    if (!result) return;
    const ratings = ratingsArray(result);
    const ra = ratings.find((r) => r.key === keyA);
    const rb = ratings.find((r) => r.key === keyB);
    const matches = (result.matches || []).filter((m) => {
      const sides = sideIds(m);
      const aKey = m.a_key || m.a_name || sides.a;
      const bKey = m.b_key || m.b_name || sides.b;
      return (
        (sides.a === keyA && sides.b === keyB) ||
        (sides.a === keyB && sides.b === keyA) ||
        (aKey === keyA && bKey === keyB) ||
        (aKey === keyB && bKey === keyA)
      );
    });
    const cell = result.matrix?.[keyA]?.[keyB] || {};
    const body = document.createElement('div');
    body.innerHTML = `
      <div class="pair-summary">
        <div class="pair-team"><b>${esc(ra?.name || keyA)}</b><span>Elo ${fmtNum(ra?.elo, 0)}</span>${
          ra && ra.description ? `<span class="pair-team-desc" title="${esc(ra.description)}">${esc(ra.description)}</span>` : ''
        }</div>
        <div class="pair-record mono">
          <span class="win-text">${cell.wins ?? 0}</span> 胜
          <span class="draw-text">${cell.draws ?? 0}</span> 平
          <span class="loss-text">${cell.losses ?? 0}</span> 负
        </div>
        <div class="pair-team right"><b>${esc(rb?.name || keyB)}</b><span>Elo ${fmtNum(rb?.elo, 0)}</span>${
          rb && rb.description ? `<span class="pair-team-desc" title="${esc(rb.description)}">${esc(rb.description)}</span>` : ''
        }</div>
      </div>
      <div class="pair-matches">${
        result.matches_truncated === true
          ? `<div class="empty small">大结果模式已省略逐场明细；上方为矩阵汇总，完整对局请打开 HTML 报告或下载 result.json。</div>`
          : matches.length
          ? `<table class="data-table compact"><thead><tr><th>场地</th><th>种子</th><th>比分</th><th>结局</th><th>回放</th></tr></thead><tbody>
              ${matches
                .slice(0, 40)
                .map(
                  (m) => `<tr>
                    <td>${esc(m.arena_name || m.arena || m.arena_id || '—')}</td>
                    <td class="mono">${esc(m.seed ?? '—')}</td>
                    <td class="mono">${fmtNum(resultScore(m)[0], 0)} : ${fmtNum(resultScore(m)[1], 0)}</td>
                    <td><span class="badge tone-${outcomeTone(matchOutcome(m))}">${esc(outcomeLabel(matchOutcome(m)))}</span></td>
                    <td>${m.replay_id ? `<button class="btn btn-xs" data-replay-id="${esc(m.replay_id)}">载入回放</button>` : '<span class="muted small">未保存</span>'}</td>
                  </tr>`
                )
                .join('')}
            </tbody></table>`
          : '<div class="empty small">暂无该对阵的对局记录</div>'
      }</div>`;
    body.querySelectorAll('[data-replay-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        ref.close();
        this.openReplay(btn.dataset.replayId);
      });
    });
    const ref = modal({
      title: `对阵详情 · ${ra?.name || keyA} vs ${rb?.name || keyB}`,
      body,
      width: 760,
    });
  }

  download(kind) {
    const task = this.task;
    const result = task?.result;
    if (!task || !result) {
      toast('暂无可下载的结果', 'warn');
      return;
    }
    if (!isMock()) {
      if (kind === 'report') window.open(task.reportUrl || api.tournamentReportUrl(task.id), '_blank');
      else window.open(api.tournamentExportUrl(task.id, kind), '_blank');
      return;
    }
    if (kind === 'report') {
      downloadText('tournament_report.html', mockTournamentReportHtml(result), 'text/html;charset=utf-8');
    } else if (kind === 'json') {
      downloadText('tournament_result.json', JSON.stringify(result, null, 2));
    } else {
      downloadText('matches.csv', mockTournamentCsv(result), 'text/csv;charset=utf-8');
    }
    toast('文件已生成并下载', 'success');
  }
}

/* ================================================================== */
/* 渲染辅助                                                            */
/* ================================================================== */

function defaultsOf(strategyId) {
  const s = strategyById(strategyId);
  const out = {};
  for (const p of s?.params || []) out[p.key] = p.default;
  return out;
}

/**
 * 兼容 Lead 新增的 result.ratings[key].description 字段：
 * 优先用结果里的描述，其次查 result.config.strategies，最后用策略元数据兜底。
 */
function ratingDescription(value, key, result) {
  if (value && typeof value.description === 'string' && value.description.trim()) {
    return value.description.trim();
  }
  const ids = new Set(
    [key, value && value.id, value && value.display_name, value && value.name].filter(Boolean)
  );
  const configStrategies = result && result.config && Array.isArray(result.config.strategies)
    ? result.config.strategies
    : [];
  const found = configStrategies.find(
    (s) => s && (ids.has(s.id) || ids.has(s.key) || ids.has(s.display_name) || ids.has(s.name))
  );
  if (found && typeof found.description === 'string' && found.description.trim()) {
    return found.description.trim();
  }
  const metaStrategies = state.meta && Array.isArray(state.meta.strategies) ? state.meta.strategies : [];
  const meta =
    metaStrategies.find((s) => s && (ids.has(s.id) || ids.has(s.name))) ||
    strategyById((value && (value.id || value.name)) || key);
  return (meta && meta.description) || '';
}

function ratingsArray(result) {
  const raw = result?.ratings;
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.map((r, i) => ({
      key: r.key || r.id || `s${i}`,
      ...r,
      id: r.id || r.key,
      description: ratingDescription(r, r.key || r.id || `s${i}`, result),
    }));
  }
  return Object.entries(raw).map(([key, value]) => ({
    key,
    ...(value || {}),
    id: value?.id || key,
    name: value?.display_name || value?.name || strategyName(key) || key,
    description: ratingDescription(value, key, result),
  }));
}

function winRateOf(r) {
  if (r.win_rate != null) return Number(r.win_rate);
  if (r.winrate != null) return Number(r.winrate);
  const matches = Number(r.matches) || 0;
  return matches > 0 ? (Number(r.wins) || 0) / matches : 0;
}

function avgScoreOf(r) {
  // 0~1 的每场期望得分：(胜 + 0.5×平) / 场次；优先后端新字段，旧结果从战绩现算。
  if (r.expected_score != null) return Number(r.expected_score);
  const matches = Number(r.matches) || 0;
  if (matches > 0) {
    return (Number(r.wins) || 0) / matches + 0.5 * (Number(r.draws) || 0) / matches;
  }
  if (r.avg_score != null) return Number(r.avg_score);
  if (r.avg_points != null) return Number(r.avg_points);
  return null;
}

function renderRatingsTable(ratings, sort) {
  if (!ratings.length) return '<div class="empty small">暂无排名数据</div>';
  const key = sort.key || 'elo';
  const dir = sort.dir || -1;
  const getter = {
    elo: (r) => Number(r.elo) || 0,
    wins: (r) => Number(r.wins) || 0,
    losses: (r) => Number(r.losses) || 0,
    matches: (r) => Number(r.matches) || 0,
    win_rate: (r) => winRateOf(r),
    avg_score: (r) => avgScoreOf(r) ?? -1,
    name: (r) => r.name || r.key,
  };
  const sorted = [...ratings].sort((a, b) => {
    const va = getter[key]?.(a) ?? 0;
    const vb = getter[key]?.(b) ?? 0;
    if (typeof va === 'string' || typeof vb === 'string') return String(va).localeCompare(String(vb), 'zh-CN') * dir;
    return (va - vb) * dir;
  });
  const rankBadge = (i) => (i === 0 ? '<span class="medal gold">1</span>' : i === 1 ? '<span class="medal silver">2</span>' : i === 2 ? '<span class="medal bronze">3</span>' : `<span class="rank">${i + 1}</span>`);
  const head = (k, label, extra = '') => `<th data-sort="${k}" class="sortable ${key === k ? 'sorted' : ''}">${label}${key === k ? (dir < 0 ? ' ▼' : ' ▲') : ''} ${extra}</th>`;
  return `<table class="data-table ratings-table">
    <thead><tr>
      <th class="rank-col">#</th>
      ${head('name', '策略')}
      ${head('elo', 'Elo')}
      ${head('matches', '场次')}
      ${head('wins', '胜')}
      ${head('losses', '负')}
      <th>平</th>
      ${head('win_rate', '胜率')}
      ${head('avg_score', '平均得分')}
      <th>徽章</th>
    </tr></thead>
    <tbody>${sorted
      .map((r, i) => {
        const name = r.name || strategyName(r.key) || r.key;
        const wr = winRateOf(r);
        const avg = avgScoreOf(r);
        const badge =
          i === 0 ? '<span class="badge tone-gold">冠军</span>' : i === 1 ? '<span class="badge tone-silver">亚军</span>' : i === 2 ? '<span class="badge tone-bronze">季军</span>' : '';
        return `<tr class="${i < 3 ? 'top-row' : ''}">
          <td class="rank-col">${rankBadge(i)}</td>
          <td class="strategy-cell"><b>${esc(name)}</b><span class="muted small mono">${esc(r.key)}</span>${
            r.description ? `<span class="strategy-desc-line" title="${esc(r.description)}">${esc(r.description)}</span>` : ''
          }</td>
          <td class="mono elo-cell">${fmtNum(r.elo, 1)}</td>
          <td class="mono">${fmtNum(r.matches, 0)}</td>
          <td class="mono win-text">${fmtNum(r.wins, 0)}</td>
          <td class="mono loss-text">${fmtNum(r.losses, 0)}</td>
          <td class="mono draw-text">${fmtNum(r.draws, 0)}</td>
          <td class="mono">${fmtPct(wr, 1)}</td>
          <td class="mono">${avg == null ? '—' : fmtNum(avg, 2)}</td>
          <td>${badge}</td>
        </tr>`;
      })
      .join('')}</tbody></table>`;
}

function renderMatrix(result, order) {
  if (!order.length) return '<div class="empty small">暂无矩阵数据</div>';
  const matrix = result.matrix || {};
  const names = {};
  for (const r of ratingsArray(result)) names[r.key] = r.name || r.key;
  const cellColor = (rate, n) => {
    if (!n) return 'rgba(100,116,139,0.10)';
    const strength = Math.min(1, Math.abs(rate - 0.5) * 2);
    if (rate >= 0.5) return `rgba(52,211,153,${0.12 + strength * 0.55})`;
    return `rgba(248,113,113,${0.12 + strength * 0.55})`;
  };
  return `<table class="matrix-table">
    <thead><tr><th class="corner">行 \\ 列</th>${order.map((k) => `<th title="${esc(names[k] || k)}">${esc(shortName(names[k] || k))}</th>`).join('')}</tr></thead>
    <tbody>${order
      .map((rowKey) => {
        return `<tr><th class="row-head" title="${esc(names[rowKey] || rowKey)}">${esc(shortName(names[rowKey] || rowKey))}</th>${order
          .map((colKey) => {
            if (rowKey === colKey) return '<td class="diag">—</td>';
            const cell = matrix[rowKey]?.[colKey] || {};
            const wins = Number(cell.wins) || 0;
            const losses = Number(cell.losses) || 0;
            const draws = Number(cell.draws) || 0;
            const total = wins + losses + draws;
            const rate = total ? wins / total : 0;
            const label = total ? `${(rate * 100).toFixed(0)}%` : '—';
            return `<td class="matrix-cell" style="background:${cellColor(rate, total)}" data-matrix-pair="${esc(rowKey)}|${esc(colKey)}" title="${esc(names[rowKey] || rowKey)} vs ${esc(names[colKey] || colKey)}：${wins} 胜 ${losses} 负 ${draws} 平">
              <span class="matrix-rate">${label}</span>
              ${total ? `<span class="matrix-record">${wins}-${losses}-${draws}</span>` : ''}
            </td>`;
          })
          .join('')}</tr>`;
      })
      .join('')}</tbody></table>`;
}

function strategyOutcomeCounts(info) {
  const raw = info.role_outcome_counts || info.outcome_counts || info.outcomes || {};
  return raw && typeof raw === 'object' ? raw : {};
}

function renderOutcomes(result, order) {
  const perStrategy = result.per_strategy || {};
  if (!order.length) return '<div class="empty small">暂无结局数据</div>';
  const names = {};
  for (const r of ratingsArray(result)) names[r.key] = r.name || r.key;
  // 图例：只显示实际出现过的结局
  const present = OUTCOME_SEGMENTS.filter((seg) =>
    order.some((key) => Number(strategyOutcomeCounts(perStrategy[key] || {})[seg.key]) > 0)
  );
  const legend = [];
  const seenLabels = new Set();
  for (const seg of present) {
    if (seenLabels.has(seg.label)) continue;
    seenLabels.add(seg.label);
    legend.push(seg);
  }
  return `<div class="outcome-legend">${legend
    .map((s) => `<span class="legend-item"><span class="legend-dot ${s.tone}"></span>${s.label}</span>`)
    .join('')}</div>
    ${order
      .map((key) => {
        const info = perStrategy[key] || {};
        const outcomes = strategyOutcomeCounts(info);
        const total = Object.values(outcomes).reduce((s, v) => s + (Number(v) || 0), 0);
        const segments = OUTCOME_SEGMENTS.map((s) => ({ ...s, value: Number(outcomes[s.key]) || 0 })).filter((s) => s.value > 0);
        const displayName = info.display_name || names[key] || key;
        if (!segments.length) {
          return `<div class="outcome-row"><span class="outcome-name" title="${esc(key)}">${esc(shortName(displayName))}</span><div class="outcome-bar"><div class="outcome-empty"></div></div><span class="muted small">—</span></div>`;
        }
        return `<div class="outcome-row">
          <span class="outcome-name" title="${esc(key)}">${esc(shortName(displayName))}</span>
          <div class="outcome-bar">
            ${segments
              .map(
                (s) =>
                  `<span class="outcome-seg ${s.tone}" style="width:${((s.value / Math.max(1, total)) * 100).toFixed(1)}%" title="${s.label}：${s.value}（${fmtPct(s.value / Math.max(1, total), 1)}）"></span>`
              )
              .join('')}
          </div>
          <span class="outcome-total mono">${total}</span>
        </div>`;
      })
      .join('')}`;
}

function renderMetricChart(result, order) {
  if (!order.length) return '<div class="empty small">暂无指标数据</div>';
  const ratings = ratingsArray(result);
  const names = {};
  for (const r of ratings) names[r.key] = r.name || r.key;
  const winRates = order.map((k) => winRateOf(ratings.find((r) => r.key === k) || {}));
  const avgs = order.map((k) => avgScoreOf(ratings.find((r) => r.key === k) || {}) || 0);
  const maxAvg = Math.max(0.5, ...avgs);
  return `<div class="bar-chart-wrap">
    <div class="bar-chart">
      ${order
        .map((key, i) => {
          const wr = Math.min(1, winRates[i]);
          const avg = avgs[i];
          return `<div class="bar-group" title="${esc(names[key] || key)}：胜率 ${fmtPct(wr, 1)}，平均得分 ${fmtNum(avg, 2)}">
            <div class="bar-pair">
              <div class="bar bar-win" style="height:${(wr * 100).toFixed(1)}%"><span>${(wr * 100).toFixed(0)}%</span></div>
              <div class="bar bar-score" style="height:${((avg / maxAvg) * 100).toFixed(1)}%"><span>${fmtNum(avg, 1)}</span></div>
            </div>
            <div class="bar-label">${esc(shortName(names[key] || key))}</div>
          </div>`;
        })
        .join('')}
    </div>
    <div class="chart-legend">
      <span class="legend-item"><span class="legend-dot success"></span>胜率</span>
      <span class="legend-item"><span class="legend-dot accent"></span>平均得分（归一化）</span>
    </div>
  </div>`;
}

function renderMatchTable(matches, order) {
  if (!matches.length) return '<div class="empty small">暂无对局明细</div>';
  void order;
  return `<table class="data-table compact match-table">
    <thead><tr><th>#</th><th>A 策略</th><th>B 策略</th><th>场地</th><th>种子</th><th>比分</th><th>结局</th><th>耗时</th><th>回放</th></tr></thead>
    <tbody>${matches
      .slice(0, 600)
      .map((m, i) => {
        const sides = sideIds(m);
        const score = resultScore(m);
        const outcome = matchOutcome(m);
        const duration = m.duration ?? m.elapsed_s ?? m.elapsed_sim_s ?? null;
        return `<tr>
          <td class="mono muted">${i + 1}</td>
          <td>${esc(m.a_name || m.a || strategyName(sides.a) || sides.a || '—')}</td>
          <td>${esc(m.b_name || m.b || strategyName(sides.b) || sides.b || '—')}</td>
          <td>${esc(m.arena_name || m.arena || m.arena_id || '—')}</td>
          <td class="mono">${esc(m.seed ?? '—')}</td>
          <td class="mono">${fmtNum(score[0], 0)} : ${fmtNum(score[1], 0)}</td>
          <td><span class="badge tone-${outcomeTone(outcome)}">${esc(outcomeLabel(outcome))}</span></td>
          <td class="mono">${duration != null ? `${fmtNum(duration, 1)}s` : '—'}</td>
          <td>${m.replay_id ? `<button class="btn btn-xs" data-replay-id="${esc(m.replay_id)}">载入</button>` : '<span class="muted small">—</span>'}</td>
        </tr>`;
      })
      .join('')}</tbody></table>`;
}

function sideIds(m) {
  if (!m || typeof m !== 'object') return { a: null, b: null };
  return {
    a:
      m.a_id ??
      m.a ??
      m.agents?.[0]?.strategy?.id ??
      m.config?.agents?.[0]?.strategy?.id ??
      null,
    b:
      m.b_id ??
      m.b ??
      m.agents?.[1]?.strategy?.id ??
      m.config?.agents?.[1]?.strategy?.id ??
      null,
  };
}

/** 从 match 摘要/回合明细推断结局（真实后端 matches 里没有扁平 outcome 字段）。 */
function matchOutcome(m) {
  if (!m || typeof m !== 'object') return '';
  if (m.outcome) return m.outcome;
  if (m.error) return 'error';
  const rounds = Array.isArray(m.rounds) ? m.rounds : [];
  if (m.winner != null) {
    const decisive = [...rounds].reverse().find((r) => r && r.winner === m.winner);
    if (decisive && decisive.outcome) return decisive.outcome;
    const outRound = rounds.find((r) => ['a_out', 'b_out', 'a_fell', 'b_fell', 'both_out'].includes(r?.outcome));
    if (outRound) return outRound.outcome;
    return 'win';
  }
  const collision = rounds.find((r) => r && r.outcome === 'collision');
  if (collision) return 'collision';
  const timeout = rounds.find((r) => r && String(r.outcome || '').startsWith('timeout'));
  if (timeout) return timeout.outcome;
  return '';
}

function shortName(name) {
  const s = String(name || '');
  return s.length > 8 ? `${s.slice(0, 7)}…` : s;
}

function sensorOptions(sensors, selected) {
  return (sensors || [])
    .map((s) => `<option value="${esc(s.id)}" ${s.id === selected ? 'selected' : ''}>${esc(s.name || s.id)}</option>`)
    .join('');
}

function ruleOptions(list, selected) {
  return (list || [])
    .map((r) => `<option value="${esc(r.id)}" ${r.id === selected ? 'selected' : ''}>${esc(r.name || r.id)}</option>`)
    .join('');
}

function resolvePresetObject(kind, id) {
  const list = presetList(kind);
  const found = list.find((p) => p.id === id) || list[0] || null;
  return presetProfile(found) || id || undefined;
}

export default TournamentView;

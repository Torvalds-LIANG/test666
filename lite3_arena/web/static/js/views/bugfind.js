/**
 * 缺陷搜索结果视图（可选标签页）：选择受害者策略/对手池/种子数，
 * 提交 /api/bugfind，展示失败类型统计与最差场景，可载入回放。
 *
 * 兼容两种报告形状：
 * - 真实后端：failure_type_counts / worst_scenarios / worst_matches / replay_ids
 * - Mock：failure_types / worst_scenes
 */

import {
  $, $$, esc, fmtNum, fmtPct, toast, icon, confirmDialog,
} from '../ui.js';
import { state, strategyById } from '../state.js';
import { api } from '../api.js';
import { emptyState, loadingRow, outcomeTone, outcomeLabel } from '../widgets.js';

const FAILURE_LABELS = {
  collision: '碰撞回合（双方 0 分）',
  out: '被逼出界',
  self_out: '自己出界丢分',
  opp_out: '逼出对手',
  both_out: '双方同时出界',
  timeout_draw: '超时平局',
  timeout_loss: '超时判负',
  timeout: '超时',
  loss: '输掉比赛（对手得分更多）',
  win: '获胜',
  draw: '平局',
  fell: '摔倒/移动失效',
  error: '运行错误',
  none: '正常结束',
  a_out: 'A 出界',
  b_out: 'B 出界',
  a_fell: 'A 移动失效',
  b_fell: 'B 移动失效',
};

const FAILURE_TONES = {
  collision: 'danger',
  out: 'warning',
  self_out: 'danger',
  both_out: 'warning',
  timeout: 'muted',
  timeout_draw: 'muted',
  timeout_loss: 'danger',
  loss: 'danger',
  fell: 'danger',
  error: 'danger',
  none: 'success',
  win: 'success',
  draw: 'muted',
};

export class BugfindView {
  constructor(app) {
    this.app = app;
    this.id = 'bugfind';
    this.title = '缺陷搜索';
    this.els = {};
    this.task = null;
    this.pollTimer = null;
    this.selectedOpponents = new Set();
    this.autoDemoStarted = false;
  }

  /* ================================================================== */

  mount(root) {
    const meta = state.meta || {};
    const strategies = (meta.strategies || []).filter((s) => s.id !== 'human');
    const sensors = meta.presets?.sensors || [];
    const arenas = meta.arenas || [];
    if (!this.selectedOpponents.size) {
      strategies.slice(0, 3).forEach((s) => this.selectedOpponents.add(s.id));
    }
    const victimDefault = strategies.find((s) => s.id === 'hold_center')?.id || strategies[0]?.id || 'hold_center';
    root.innerHTML = `
      <div class="view view-bugfind">
        <aside class="bug-side scroll-y">
          <section class="panel">
            <div class="panel-head"><h3>${icon('bug', 14)} 缺陷搜索</h3></div>
            <div class="panel-body form-stack">
              <label class="field"><span>受害者策略</span>
                <select class="input" id="b-victim">
                  ${strategies.map((s) => `<option value="${esc(s.id)}" ${s.id === victimDefault ? 'selected' : ''}>${esc(s.name)}</option>`).join('')}
                </select>
              </label>
              <div class="field"><span>对手池（可多选）</span>
                <div class="chip-list" id="b-opponents">
                  ${strategies
                    .map(
                      (s) => `<label class="chip ${this.selectedOpponents.has(s.id) ? 'active' : ''}"><input type="checkbox" value="${esc(s.id)}" ${this.selectedOpponents.has(s.id) ? 'checked' : ''}>${esc(s.name)}</label>`
                    )
                    .join('')}
                </div>
              </div>
              <div class="form-grid two">
                <label class="field"><span>每对种子数</span><input class="input mono" id="b-seeds" type="number" min="1" max="60" value="12"></label>
                <span></span>
                <label class="field"><span>受害者感知难度</span><select class="input" id="b-victim-sensor">
                  ${sensors.map((s) => `<option value="${esc(s.id)}" ${s.id === 'harsh' ? 'selected' : ''}>${esc(s.name || s.id)}</option>`).join('')}
                </select></label>
                <label class="field"><span>对手感知难度</span><select class="input" id="b-opponent-sensor">
                  ${sensors.map((s) => `<option value="${esc(s.id)}" ${s.id === 'harsh' ? 'selected' : ''}>${esc(s.name || s.id)}</option>`).join('')}
                </select></label>
              </div>
              <div class="field"><span>场地池（不选则用默认池）</span>
                <div class="chip-list" id="b-arenas">
                  ${arenas.slice(0, 8).map((a, i) => `<label class="chip ${i < 3 ? 'active' : ''}"><input type="checkbox" value="${esc(a.id)}" ${i < 3 ? 'checked' : ''}>${esc(a.name)}</label>`).join('')}
                </div>
              </div>
              <div class="btn-row">
                <button class="btn btn-primary" id="b-run">${icon('bug', 13)} 开始搜索</button>
                <button class="btn btn-ghost" id="b-cancel" disabled>取消</button>
              </div>
              <p class="muted small">受害者和对手可分别选择感知难度，用于模拟“我方感知差/对手感知好”等不对称场景；搜索种子/场地/出生条件，找出最容易碰撞或出界的场景。</p>
            </div>
          </section>
        </aside>
        <section class="bug-main scroll-y">
          <section class="panel" id="b-progress"></section>
          <div id="b-report"></div>
        </section>
      </div>`;

    this.els = {
      root,
      progress: $('#b-progress', root),
      report: $('#b-report', root),
    };
    this.bind(root);
    this.renderReport();
    this.renderProgress();

    if (state.mode === 'mock' && !this.task && !this.autoDemoStarted) {
      this.autoDemoStarted = true;
      setTimeout(() => {
        if (!this.task) this.runSearch({ demoFast: true, silent: true });
      }, 350);
    }
  }

  bind(root) {
    $('#b-run', root)?.addEventListener('click', () => this.runSearch({}));
    $('#b-cancel', root)?.addEventListener('click', () => this.cancel());
    $('#b-opponents', root)?.addEventListener('change', () => {
      this.selectedOpponents = new Set($$('#b-opponents input:checked', root).map((i) => i.value));
      $$('#b-opponents .chip', root).forEach((c) => c.classList.toggle('active', c.querySelector('input')?.checked));
    });
    $('#b-arenas', root)?.addEventListener('change', () => {
      $$('#b-arenas .chip', root).forEach((c) => c.classList.toggle('active', c.querySelector('input')?.checked));
    });
  }

  activate() {}
  deactivate() {
    // 轮询继续，确保切换视图后任务不中断
  }

  /* ================================================================== */

  buildBody({ demoFast = false } = {}) {
    const victim = $('#b-victim', this.els.root)?.value;
    const opponents = $$('#b-opponents input:checked', this.els.root).map((i) => i.value);
    const seeds = Math.max(1, Math.min(60, Number($('#b-seeds', this.els.root)?.value) || 12));
    const victimSensor = $('#b-victim-sensor', this.els.root)?.value || 'harsh';
    const opponentSensor = $('#b-opponent-sensor', this.els.root)?.value || 'harsh';
    const arenaIds = $$('#b-arenas input:checked', this.els.root).map((i) => i.value);
    const body = {
      victim,
      opponents,
      seeds,
      victim_sensor: victimSensor,
      opponent_sensor: opponentSensor,
      arena_ids: arenaIds,
    };
    if (demoFast) body.demoFast = true;
    return body;
  }

  async runSearch({ demoFast = false, silent = false } = {}) {
    const body = this.buildBody({ demoFast });
    if (!body.victim) {
      toast('请选择受害者策略', 'warn');
      return;
    }
    if (!body.opponents.length) {
      toast('请至少选择一个对手策略', 'warn');
      return;
    }
    if (!silent) this.renderProgress({ running: true });
    try {
      const res = await api.createBugfind(body);
      this.task = {
        id: res.bugfind_id,
        status: 'running',
        progress: { done: 0, total: 0 },
        report: null,
        error: null,
      };
      this.renderProgress();
      this.schedulePoll();
      if (!silent) toast('缺陷搜索任务已提交', 'info');
    } catch (err) {
      toast(`创建缺陷搜索失败：${err.message}`, 'error');
      this.renderProgress({ error: err.message });
    }
  }

  schedulePoll() {
    clearTimeout(this.pollTimer);
    const tick = async () => {
      if (!this.task || !['running', 'queued'].includes(this.task.status)) return;
      try {
        const st = await api.bugfindStatus(this.task.id);
        this.task.status = st.status || 'running';
        this.task.progress = st.progress || this.task.progress;
        this.task.report = st.report || this.task.report;
        this.task.error = st.error || null;
        this.renderProgress();
        if (this.task.status === 'running') {
          this.pollTimer = setTimeout(tick, 700);
        } else if (this.task.status === 'done') {
          this.renderProgress();
          this.renderReport();
          toast('缺陷搜索完成', 'success');
        } else if (this.task.status === 'cancelled') {
          this.renderProgress();
        } else {
          toast(`缺陷搜索失败：${this.task.error || '未知错误'}`, 'error');
        }
      } catch (err) {
        console.warn('[lite3-arena] 缺陷搜索进度查询失败', err);
        this.pollTimer = setTimeout(tick, 2000);
      }
    };
    tick();
  }

  async cancel() {
    if (!this.task) return;
    const ok = await confirmDialog('取消缺陷搜索', '确定取消当前缺陷搜索任务吗？', '取消任务');
    if (!ok) return;
    // 契约尚无独立 cancel 接口：停止前端轮询并提示
    clearTimeout(this.pollTimer);
    this.task.status = 'cancelled';
    this.renderProgress();
    toast('已停止轮询（后端任务可能仍在运行）', 'warn');
  }

  /* ================================================================== */

  renderProgress(opts = {}) {
    const el = this.els.progress;
    if (!el) return;
    if (!this.task) {
      el.innerHTML = `<div class="panel-head"><h3>${icon('pulse', 13)} 搜索进度</h3><span class="badge tone-muted">空闲</span></div>
        <div class="panel-body">${emptyState('bug', '尚未运行缺陷搜索', '选择受害者与对手池后点击「开始搜索」；Mock 模式会自动生成演示报告。')}</div>`;
      const cancel = $('#b-cancel', this.els.root);
      if (cancel) cancel.disabled = true;
      return;
    }
    const total = Number(this.task.progress?.total) || 0;
    const done = Number(this.task.progress?.done) || 0;
    const pct = total ? Math.min(100, (done / total) * 100) : 0;
    const running = ['running', 'queued'].includes(this.task.status);
    el.innerHTML = `<div class="panel-head"><h3>${icon('pulse', 13)} 搜索进度</h3>
      <span class="badge tone-${this.task.status === 'done' ? 'success' : this.task.status === 'cancelled' ? 'muted' : 'accent'}">${
        { running: `搜索中 ${done}/${total}`, done: `已完成 ${done}/${total}`, cancelled: '已取消', error: '失败' }[this.task.status] || this.task.status
      }</span></div>
      <div class="panel-body">
        <div class="progress-row"><div class="progress-bar"><div class="progress-fill" style="width:${pct.toFixed(1)}%"></div></div><span class="mono progress-pct">${pct.toFixed(0)}%</span></div>
        ${running ? loadingRow('正在批量执行对局并统计失败场景…') : ''}
        ${this.task.error ? `<div class="error-box">${icon('warn', 14)} ${esc(this.task.error)}</div>` : ''}
        ${opts.error ? `<div class="error-box">${icon('warn', 14)} ${esc(opts.error)}</div>` : ''}
      </div>`;
    const cancel = $('#b-cancel', this.els.root);
    if (cancel) cancel.disabled = !running;
  }

  renderReport() {
    const container = this.els.report;
    if (!container) return;
    const report = this.task?.report;
    if (!report) {
      container.innerHTML = '';
      return;
    }
    const summary = summarizeReport(report);
    const types = failureCounts(report);
    const typeTotal = Object.values(types).reduce((s, v) => s + v, 0) || 1;
    const scenarios = scenarioRows(report);
    const matches = worstMatchRows(report);
    container.innerHTML = `
      <div class="stat-cards">
        <div class="stat-card"><span class="stat-label">受害者策略</span><span class="stat-value small-value">${esc(summary.victimName)}</span></div>
        <div class="stat-card"><span class="stat-label">对局总数</span><span class="stat-value mono">${summary.total || '—'}</span></div>
        <div class="stat-card"><span class="stat-label">未获胜场次</span><span class="stat-value mono danger-text">${summary.failureCount}</span></div>
        <div class="stat-card"><span class="stat-label">未获胜率</span><span class="stat-value mono">${fmtPct(summary.failureRate, 1)}</span></div>
        <div class="stat-card"><span class="stat-label">胜 / 平 / 负</span><span class="stat-value mono">${summary.wins} / ${summary.draws} / ${summary.losses}</span></div>
      </div>
      <div class="result-grid">
        <section class="panel">
          <div class="panel-head"><h3>${icon('chart', 13)} 问题事件统计</h3><span class="muted small">可叠加，分母 = 全部场次</span></div>
          <div class="panel-body">${renderFailureBars(types, typeTotal, summary.total)}</div>
        </section>
        <section class="panel">
          <div class="panel-head"><h3>${icon('target', 13)} 搜索配置</h3></div>
          <div class="panel-body">
            <dl class="kv-list">
              <div><dt>对手池</dt><dd>${esc(opponentNames(report))}</dd></div>
              <div><dt>感知难度</dt><dd class="mono">${esc(sensorNames(report))}</dd></div>
              <div><dt>种子数</dt><dd class="mono">${esc(report.config?.seeds ?? '—')}</dd></div>
              <div><dt>场景组合</dt><dd class="mono">${esc(report.config?.total_combos ?? scenarios.length ?? '—')}</dd></div>
              <div><dt>耗时</dt><dd class="mono">${report.elapsed_s != null ? `${fmtNum(report.elapsed_s, 1)}s` : '—'}</dd></div>
            </dl>
            ${report.summary_text ? `<div class="report-summary">${esc(report.summary_text).replace(/\n/g, '<br>')}</div>` : ''}
          </div>
        </section>
      </div>
      <section class="panel">
        <div class="panel-head"><h3>${icon('warn', 13)} 最差场景</h3><span class="muted small">按期望得分升序 / 未获胜率降序</span></div>
        <div class="panel-body no-pad table-scroll">${renderScenarioTable(scenarios)}</div>
      </section>
      <section class="panel">
        <div class="panel-head"><h3>${icon('flag', 13)} 最差对局</h3><span class="muted small">${matches.length} 场</span></div>
        <div class="panel-body no-pad table-scroll">${renderWorstMatchesTable(matches)}</div>
      </section>`;
    container.querySelectorAll('[data-replay-id]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.pendingReplay = { replayId: btn.dataset.replayId };
        this.app.go('replay');
      });
    });
  }
}

/* ------------------------------------------------------------------ */
/* 报告容错解析                                                        */
/* ------------------------------------------------------------------ */

function summarizeReport(report) {
  const victim = report.victim;
  let victimName = '—';
  if (typeof victim === 'string') victimName = strategyById(victim)?.name || victim;
  else if (victim) {
    victimName =
      strategyById(victim.id)?.name ||
      victim.display_name ||
      victim.name ||
      victim.id ||
      '—';
  }
  const total = Number(report.total_matches ?? report.total_planned ?? report.total) || 0;
  const clean = report.clean_matches;
  let failureCount = Number(report.failed_matches ?? report.failure_count ?? NaN);
  if (!Number.isFinite(failureCount)) failureCount = clean != null ? Math.max(0, total - clean) : 0;
  let failureRate = Number(report.failure_rate ?? report.not_won_rate ?? NaN);
  if (!Number.isFinite(failureRate)) failureRate = total ? failureCount / total : 0;
  const wins = Number(report.wins ?? 0);
  const losses = Number(report.losses ?? 0);
  const draws = Number(report.draws ?? 0);
  return { victimName, total, failureCount, failureRate, wins, losses, draws };
}

function failureCounts(report) {
  const raw =
    report.failure_type_counts ||
    report.failure_types ||
    report.by_type ||
    report.failure_stats ||
    report.stats?.failure_types ||
    {};
  const out = {};
  if (raw && typeof raw === 'object') {
    for (const [key, value] of Object.entries(raw)) {
      if (typeof value === 'number') out[key] = value;
      else if (value && typeof value === 'object' && typeof value.count === 'number') out[key] = value.count;
    }
  }
  if (!Object.keys(out).length) {
    for (const s of report.worst_scenes || []) {
      const key = s.outcome || 'unknown';
      out[key] = (out[key] || 0) + 1;
    }
  }
  return out;
}

function scenarioRows(report) {
  const arr = report.worst_scenarios || report.scenario_table;
  if (Array.isArray(arr) && arr.length) {
    return arr.map((s, i) => ({
      rank: s.rank ?? i + 1,
      label: s.scene_label || s.label || '—',
      matches: s.matches,
      expectedScore: s.expected_score,
      notWonRate: s.not_won_rate,
      issueCounts: s.issue_type_counts || {},
      replayIds: s.replay_ids || (s.replay_id ? [s.replay_id] : []),
    }));
  }
  // Mock 扁平形状
  const legacy = report.worst_scenes || [];
  return legacy.map((s, i) => ({
    rank: s.rank ?? i + 1,
    label: `对手=${s.opponent_name || s.opponent_id || '—'} / 场地=${s.arena_name || s.arena_id || '—'} / 结果=${s.outcome_text || s.outcome || '—'}`,
    matches: 1,
    expectedScore: s.severity != null ? Math.max(0, 1 - Number(s.severity)) : null,
    notWonRate: s.outcome && s.outcome !== 'none' ? 1 : 0,
    issueCounts: s.outcome ? { [s.outcome]: 1 } : {},
    replayIds: s.replay_id ? [s.replay_id] : [],
  }));
}

function worstMatchRows(report) {
  const arr = report.worst_matches || report.worst_scenes || [];
  return arr.map((m, i) => ({
    rank: m.rank ?? i + 1,
    seed: m.seed ?? '—',
    opponent: m.opponent_name || m.opponent_id || m.opponent || '—',
    arena: m.arena_name || m.arena_id || m.arena || '—',
    sensor: m.sensor_id || m.sensor || '—',
    result: m.result || m.outcome || '',
    score: Array.isArray(m.score) ? m.score : null,
    types: m.failure_types || m.issue_types || (m.outcome ? [m.outcome] : []),
    severity: m.severity,
    replayId: m.replay_id || m.replayId || null,
    label: m.scene_label || m.label || '',
  }));
}

function renderFailureBars(types, total, matchTotal) {
  const entries = Object.entries(types)
    .filter(([key, v]) => Number(v) > 0 && !['none', 'win', 'clean'].includes(key))
    .sort((a, b) => Number(b[1]) - Number(a[1]));
  if (!entries.length) return '<div class="empty small">没有失败数据</div>';
  return entries
    .map(([key, value]) => {
      const denom = matchTotal || total;
      const pct = (Number(value) / Math.max(1, denom)) * 100;
      return `<div class="failure-bar-row">
        <span class="failure-label">${esc(FAILURE_LABELS[key] || key)}</span>
        <div class="failure-bar"><div class="failure-fill ${FAILURE_TONES[key] || 'info'}" style="width:${Math.min(100, pct).toFixed(1)}%"></div></div>
        <span class="failure-value mono">${value}</span>
        <span class="failure-pct muted mono">${pct.toFixed(1)}%</span>
      </div>`;
    })
    .join('');
}

function renderScenarioTable(rows) {
  if (!rows.length) return '<div class="empty small">没有失败场景 🎉</div>';
  return `<table class="data-table compact">
    <thead><tr><th>#</th><th>场景</th><th>场次</th><th>期望得分</th><th>未获胜率</th><th>主要问题</th><th>回放</th></tr></thead>
    <tbody>${rows
      .map((s) => {
        const issues = Object.entries(s.issueCounts || {})
          .filter(([, v]) => Number(v) > 0)
          .slice(0, 3)
          .map(([k, v]) => `${FAILURE_LABELS[k] || k} ×${v}`)
          .join('、');
        return `<tr>
          <td class="mono">${s.rank}</td>
          <td class="reason-cell">${esc(s.label)}</td>
          <td class="mono">${esc(s.matches ?? '—')}</td>
          <td class="mono">${s.expectedScore == null ? '—' : fmtNum(s.expectedScore, 2)}</td>
          <td class="mono">${s.notWonRate == null ? '—' : fmtPct(s.notWonRate, 1)}</td>
          <td class="reason-cell">${esc(issues || '—')}</td>
          <td>${s.replayIds?.[0] ? `<button class="btn btn-xs" data-replay-id="${esc(s.replayIds[0])}">载入</button>` : '<span class="muted small">—</span>'}</td>
        </tr>`;
      })
      .join('')}</tbody></table>`;
}

function renderWorstMatchesTable(rows) {
  if (!rows.length) return '<div class="empty small">没有对局明细</div>';
  return `<table class="data-table compact">
    <thead><tr><th>#</th><th>种子</th><th>对手</th><th>场地</th><th>感知</th><th>比分</th><th>问题事件</th><th>严重度</th><th>回放</th></tr></thead>
    <tbody>${rows
      .slice(0, 24)
      .map((m) => {
        const types = (m.types || []).slice(0, 3).map((t) => FAILURE_LABELS[t] || t).join('、');
        const primary = (m.types || [])[0] || m.result || '';
        return `<tr>
          <td class="mono">${m.rank}</td>
          <td class="mono">${esc(m.seed)}</td>
          <td>${esc(m.opponent)}</td>
          <td>${esc(m.arena)}</td>
          <td class="mono">${esc(m.sensor)}</td>
          <td class="mono">${m.score ? `${fmtNum(m.score[0], 0)} : ${fmtNum(m.score[1], 0)}` : '—'}</td>
          <td class="reason-cell"><span class="badge tone-${FAILURE_TONES[primary] || outcomeTone(primary)}">${esc(types || outcomeLabel(m.result) || '—')}</span></td>
          <td class="mono">${m.severity == null ? '—' : fmtNum(m.severity, 1)}</td>
          <td>${m.replayId ? `<button class="btn btn-xs" data-replay-id="${esc(m.replayId)}">载入</button>` : '<span class="muted small">—</span>'}</td>
        </tr>`;
      })
      .join('')}</tbody></table>`;
}

function opponentNames(report) {
  const list = report.opponents || report.config?.opponents || [];
  if (!Array.isArray(list)) return '—';
  return (
    list
      .map((o) => (typeof o === 'string' ? strategyById(o)?.name || o : o.display_name || o.name || strategyById(o.id)?.name || o.id))
      .join('、') || '—'
  );
}

function sensorNames(report) {
  const cfg = report.config || {};
  const victim = cfg.victim_sensors || (report.victim_sensor ? [report.victim_sensor] : []);
  const opponent = cfg.opponent_sensors || (report.opponent_sensor ? [report.opponent_sensor] : []);
  if (victim.length || opponent.length) {
    const v = victim.join('/') || '—';
    const o = opponent.join('/') || '—';
    return v === o ? v : `受害者 ${v} / 对手 ${o}`;
  }
  if (Array.isArray(cfg.sensors)) return cfg.sensors.join(' / ');
  if (typeof cfg.sensors === 'string') return cfg.sensors;
  return report.sensor || '—';
}

export default BugfindView;

/**
 * 训练赛视图：选择训练者/被训练者，运行专项对局。
 *
 * 规则：每个被训练者都要和所有训练者、所有被训练者（含自己）打；
 * 训练者之间不打；自对弈只用于分析，不计入得分。
 */

import {
  $, $$, esc, fmtNum, fmtPct, toast, icon, downloadText, confirmDialog,
} from '../ui.js';
import { state, presetList, presetProfile, strategyName, strategyById } from '../state.js';
import { api, isMock } from '../api.js';
import { emptyState, loadingRow } from '../widgets.js';

export class TrainingView {
  constructor(app) {
    this.app = app;
    this.id = 'training';
    this.title = '训练赛';
    this.els = {};
    this.task = null;
    this.pollTimer = null;
    this.selectedTrainers = new Set();
    this.selectedTrainees = new Set();
    this.autoDemoStarted = false;
    this.rulesPreset = 'official_corrected';
    this.rulesRounds = null;
    this.rulesSeconds = null;
  }

  mount(root) {
    const meta = state.meta || {};
    const strategies = (meta.strategies || []).filter((s) => s.id !== 'human');
    const sensors = presetList('sensors');
    const rulesList = presetList('rules');
    const arenas = meta.arenas || [];
    if (!this.selectedTrainers.size && strategies.length) {
      this.selectedTrainers.add(strategies[0].id);
    }
    if (!this.selectedTrainees.size && strategies.length > 1) {
      this.selectedTrainees.add(strategies[1].id);
    }
    const trainerOptions = strategies
      .map((s) => this.chipHtml('trainer', s))
      .join('');
    const traineeOptions = strategies
      .map((s) => this.chipHtml('trainee', s))
      .join('');
    root.innerHTML = `
      <div class="view view-tournament view-training">
        <aside class="tour-side scroll-y">
          <section class="panel">
            <div class="panel-head"><h3>${icon('trophy', 13)} 训练者</h3><span class="muted small" id="r-trainer-count"></span></div>
            <div class="panel-body">
              ${this.filterHtml('trainer')}
              <div class="strategy-chip-list scroll-y" id="r-trainers">${trainerOptions}</div>
              <div class="selected-summary" id="r-trainer-summary"></div>
            </div>
          </section>
          <section class="panel">
            <div class="panel-head"><h3>${icon('target', 13)} 被训练者</h3><span class="muted small" id="r-trainee-count"></span></div>
            <div class="panel-body">
              ${this.filterHtml('trainee')}
              <div class="strategy-chip-list scroll-y" id="r-trainees">${traineeOptions}</div>
              <div class="selected-summary" id="r-trainee-summary"></div>
            </div>
          </section>
          <section class="panel">
            <div class="panel-head"><h3>${icon('cpu', 13)} 实验参数</h3></div>
            <div class="panel-body form-stack">
              <div class="form-grid two">
                <label class="field"><span>每对种子数</span><input class="input mono" id="r-seeds" type="number" min="1" max="1000" value="3"></label>
                <label class="field"><span>并行度</span><input class="input mono" id="r-workers" type="number" min="0" max="64" value="12" title="0 = 自动"></label>
                <label class="field"><span>感知难度</span><select class="input" id="r-sensor">
                  ${sensors.map((s) => `<option value="${esc(s.id)}" ${s.id === 'realistic' ? 'selected' : ''}>${esc(s.name || s.id)}</option>`).join('')}
                </select></label>
                <label class="field"><span>规则预设</span><select class="input" id="r-rules">${ruleOptions(rulesList, this.rulesPreset)}</select></label>
                <label class="field"><span>回合数（覆盖）</span><input class="input mono" id="r-rules-rounds" type="number" min="1" max="20" value="3" title="覆盖规则预设的回合数"></label>
                <label class="field"><span>单回合时长 s（超时）</span><input class="input mono" id="r-rules-seconds" type="number" min="1" max="600" step="1" value="45" title="覆盖规则预设的单回合时长"></label>
                <label class="field"><span>种子基数</span><input class="input mono" id="r-seedbase" type="number" value="7000"></label>
                <label class="field field-inline"><span>保存回放</span><label class="switch"><input type="checkbox" id="r-save-replays"><span class="switch-track"></span></label></label>
              </div>
              <div class="field"><span>场地池（不选则用默认池）</span>
                <div class="chip-list" id="r-arenas">
                  ${arenas.slice(0, 10).map((a, i) => `<label class="chip ${i === 0 ? 'active' : ''}"><input type="checkbox" value="${esc(a.id)}" ${i === 0 ? 'checked' : ''}>${esc(a.name)}</label>`).join('')}
                </div>
              </div>
              <p class="muted small" id="r-estimate">每个被训练者 × 所有训练者 + 所有被训练者（含自己）；训练者之间不打；自对弈不计分。</p>
              <div class="btn-row">
                <button class="btn btn-primary" id="r-start">${icon('play', 13)} 开始训练赛</button>
                <button class="btn btn-ghost" id="r-cancel" disabled>取消</button>
              </div>
            </div>
          </section>
        </aside>
        <section class="tour-main scroll-y">
          <section class="panel progress-panel" id="r-progress"></section>
          <div id="r-results"></div>
        </section>
      </div>`;

    this.els = {
      root,
      progress: $('#r-progress', root),
      results: $('#r-results', root),
      start: $('#r-start', root),
      cancel: $('#r-cancel', root),
    };
    this.bind(root);
    this.refreshCounts();
    this.refreshSummaries();
    this.syncRuleFields();
    this.refreshEstimate();
    this.renderProgress();
    if (this.task) {
      if (this.task.result && this.task.status === 'done') this.renderResults();
      else this.renderProgress();
    }
    if (state.mode === 'mock' && !this.task && !this.autoDemoStarted) {
      this.autoDemoStarted = true;
      setTimeout(() => {
        if (!this.task) this.startTraining({ demoFast: true, silent: true });
      }, 350);
    }
  }

  filterHtml(kind) {
    const cats = [
      ['all', '全部'], ['elite', '优秀'], ['sparring', '陪练'], ['retired', '淘汰'],
    ];
    return `<div class="filter-tabs" data-kind="${kind}">${cats.map(([cat, label], i) =>
      `<button type="button" class="filter-btn ${i === 0 ? 'active' : ''}" data-cat="${cat}">${label}</button>`
    ).join('')}</div>`;
  }

  chipHtml(kind, strategy) {
    const selected = (kind === 'trainer' ? this.selectedTrainers : this.selectedTrainees)
      .has(strategy.id);
    const cat = strategy.category || 'unrated';
    const label = strategy.category_label || '未评级';
    const alias = strategy.alias || '';
    const tier = strategy.tier || '';
    const desc = strategy.description || strategy.note || '';
    return `<label class="strategy-chip cat-border-${cat} ${selected ? 'active' : ''}" data-category="${cat}" title="${esc(desc)}">
      <input type="checkbox" value="${esc(strategy.id)}" ${selected ? 'checked' : ''}>
      <span class="cat-badge cat-${cat}">${esc(label)}</span>
      <span class="chip-main">
        <span class="chip-name">${esc(strategy.name || strategy.id)}</span>
        ${alias ? `<span class="chip-alias">${esc(alias)}</span>` : ''}
      </span>
      ${tier ? `<span class="chip-tier">${esc(tier)}</span>` : ''}
    </label>`;
  }

  bind(root) {
    $('#r-start', root)?.addEventListener('click', () => this.startTraining({}));
    $('#r-cancel', root)?.addEventListener('click', () => this.cancelTraining());
    $('#r-trainers', root)?.addEventListener('change', () => this.syncSelection('trainer'));
    $('#r-trainees', root)?.addEventListener('change', () => this.syncSelection('trainee'));
    $$('.filter-tabs', root).forEach((tabs) => {
      tabs.addEventListener('click', (event) => {
        const btn = event.target.closest('.filter-btn');
        if (!btn) return;
        const kind = tabs.dataset.kind;
        const cat = btn.dataset.cat;
        $$('.filter-btn', tabs).forEach((b) => b.classList.toggle('active', b === btn));
        const list = kind === 'trainer' ? $('#r-trainers', root) : $('#r-trainees', root);
        $$('.strategy-chip', list).forEach((chip) => {
          chip.classList.toggle('hidden', cat !== 'all' && chip.dataset.category !== cat);
        });
      });
    });
    $('#r-arenas', root)?.addEventListener('change', () => this.syncArenaChips());
    $('#r-seeds', root)?.addEventListener('change', () => this.refreshEstimate());
    $('#r-workers', root)?.addEventListener('change', () => this.refreshEstimate());
    $('#r-rules', root)?.addEventListener('change', (ev) => {
      this.rulesPreset = ev.target.value;
      this.rulesRounds = null;
      this.rulesSeconds = null;
      this.syncRuleFields();
    });
    $('#r-rules-rounds', root)?.addEventListener('change', (ev) => {
      this.rulesRounds = Math.max(1, Math.min(20, Math.round(Number(ev.target.value) || 1)));
      ev.target.value = this.rulesRounds;
    });
    $('#r-rules-seconds', root)?.addEventListener('change', (ev) => {
      this.rulesSeconds = Math.max(1, Math.min(600, Number(ev.target.value) || 1));
      ev.target.value = this.rulesSeconds;
    });
  }

  syncSelection(kind) {
    const selector = kind === 'trainer' ? '#r-trainers' : '#r-trainees';
    const set = kind === 'trainer' ? this.selectedTrainers : this.selectedTrainees;
    set.clear();
    $$(`${selector} input:checked`, this.els.root).forEach((input) => set.add(input.value));
    $$(`${selector} .strategy-chip`, this.els.root).forEach((chip) => {
      chip.classList.toggle('active', Boolean(chip.querySelector('input')?.checked));
    });
    this.refreshCounts();
    this.refreshSummaries();
    this.refreshEstimate();
  }

  refreshSummaries() {
    const render = (el, ids) => {
      if (!el) return;
      if (!ids.size) {
        el.innerHTML = '<span class="muted small">未选择策略</span>';
        return;
      }
      el.innerHTML = [...ids].map((id) => {
        const s = strategyById(id) || { id, name: id };
        const cat = s.category || 'unrated';
        const desc = s.description || s.note || '';
        return `<div class="summary-item cat-border-${cat}">
          <span class="cat-badge cat-${cat}">${esc(s.category_label || '未评级')}</span>
          <b>${esc(s.name || id)}</b>
          ${s.alias ? `<span class="chip-alias">${esc(s.alias)}</span>` : ''}
          ${desc ? `<div class="summary-desc">${esc(desc)}</div>` : ''}
        </div>`;
      }).join('');
    };
    render($('#r-trainer-summary', this.els.root), this.selectedTrainers);
    render($('#r-trainee-summary', this.els.root), this.selectedTrainees);
  }

  specFor(id) {
    const s = strategyById(id);
    return { id, params: {}, display_name: (s && s.name) || id };
  }

  rulesPresetData() {
    const list = presetList('rules');
    const found = list.find((p) => p && p.id === this.rulesPreset) || list[0] || null;
    return presetProfile(found) || { rounds: 3, round_seconds: 45, inter_round_seconds: 1 };
  }

  ruleFieldValue(kind) {
    const preset = this.rulesPresetData();
    if (kind === 'rounds') return this.rulesRounds ?? preset.rounds ?? 3;
    return this.rulesSeconds ?? preset.round_seconds ?? 45;
  }

  syncRuleFields() {
    const roundsEl = $('#r-rules-rounds', this.els.root);
    const secondsEl = $('#r-rules-seconds', this.els.root);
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

  syncArenaChips() {
    $$('#r-arenas .chip', this.els.root).forEach((chip) => {
      chip.classList.toggle('active', Boolean(chip.querySelector('input')?.checked));
    });
    this.refreshEstimate();
  }

  refreshCounts() {
    const tc = $('#r-trainer-count', this.els.root);
    const sc = $('#r-trainee-count', this.els.root);
    if (tc) tc.textContent = `${this.selectedTrainers.size} 个`;
    if (sc) sc.textContent = `${this.selectedTrainees.size} 个`;
  }

  selectedArenaIds() {
    return $$('#r-arenas input:checked', this.els.root).map((i) => i.value);
  }

  estimate() {
    const n = this.selectedTrainers.size;
    const m = this.selectedTrainees.size;
    if (!n || !m) return 0;
    const seeds = Math.max(1, Number($('#r-seeds', this.els.root)?.value) || 3);
    const pairs = n * m + (m * (m + 1)) / 2;
    return pairs * seeds;
  }

  refreshEstimate() {
    const el = $('#r-estimate', this.els.root);
    if (!el) return;
    const total = this.estimate();
    el.textContent = total
      ? `预计 ${total} 场：${this.selectedTrainees.size} 个被训练者 × ${this.selectedTrainers.size} 个训练者 + 被训练者内部（含自对弈）；自对弈不计分。`
      : '请至少选择 1 个训练者和 1 个被训练者。';
  }

  buildBody({ demoFast = false } = {}) {
    const body = {
      trainers: [...this.selectedTrainers].map((id) => this.specFor(id)),
      trainees: [...this.selectedTrainees].map((id) => this.specFor(id)),
      seeds_per_pair: Math.max(1, Math.min(1000, Number($('#r-seeds', this.els.root)?.value) || 3)),
      max_workers: Math.max(0, Number($('#r-workers', this.els.root)?.value) || 0),
      sensor: $('#r-sensor', this.els.root)?.value || 'realistic',
      seed_base: Number($('#r-seedbase', this.els.root)?.value) || 7000,
      rules: this.rulesWithOverrides(),
      arena_ids: this.selectedArenaIds(),
      save_replays: Boolean($('#r-save-replays', this.els.root)?.checked),
    };
    if (demoFast) body.demoFast = true;
    return body;
  }

  async startTraining({ demoFast = false, silent = false } = {}) {
    const body = this.buildBody({ demoFast });
    if (!body.trainers.length || !body.trainees.length) {
      toast('请至少选择 1 个训练者和 1 个被训练者', 'warn');
      return;
    }
    const overlap = body.trainers.filter((id) => body.trainees.includes(id));
    if (overlap.length) {
      toast(`训练者和被训练者不能是同一策略：${overlap.join('、')}`, 'warn');
      return;
    }
    if (!silent) this.renderProgress({ running: true });
    try {
      const res = await api.createTraining(body);
      this.task = {
        id: res.training_id,
        status: 'running',
        progress: { done: 0, total: 0 },
        result: null,
        error: null,
      };
      this.renderProgress();
      this.schedulePoll();
      if (!silent) toast('训练赛任务已提交', 'info');
    } catch (err) {
      toast(`创建训练赛失败：${err.message}`, 'error');
      this.renderProgress({ error: err.message });
    }
  }

  schedulePoll() {
    clearTimeout(this.pollTimer);
    const tick = async () => {
      if (!this.task || !['running', 'queued'].includes(this.task.status)) return;
      try {
        const st = await api.trainingStatus(this.task.id);
        this.task.status = st.status || 'running';
        this.task.progress = st.progress || this.task.progress;
        this.task.result = st.result || this.task.result;
        this.task.error = st.error || null;
        this.renderProgress();
        if (this.task.status === 'running') {
          this.pollTimer = setTimeout(tick, 700);
        } else if (this.task.status === 'done') {
          this.renderResults();
          toast('训练赛完成', 'success');
        } else if (this.task.status === 'cancelled') {
          this.renderProgress();
        } else {
          toast(`训练赛失败：${this.task.error || '未知错误'}`, 'error');
        }
      } catch (err) {
        console.warn('[lite3-arena] 训练赛进度查询失败', err);
        this.pollTimer = setTimeout(tick, 1600);
      }
    };
    tick();
  }

  async cancelTraining() {
    if (!this.task) return;
    const ok = await confirmDialog('取消训练赛', '确定取消当前训练赛吗？', '取消任务');
    if (!ok) return;
    try {
      await api.cancelTraining(this.task.id);
      this.task.status = 'cancelled';
    } catch (err) {
      toast(`取消失败：${err.message}`, 'error');
    }
    clearTimeout(this.pollTimer);
    this.renderProgress();
  }

  /* ================================================================== */

  renderProgress(opts = {}) {
    const el = this.els.progress;
    if (!el) return;
    const cancel = $('#r-cancel', this.els.root);
    if (opts.error) {
      el.innerHTML = `<div class="panel-head"><h3>${icon('warn', 13)} 训练赛</h3><span class="badge tone-danger">失败</span></div>
        <div class="panel-body error-box">${esc(opts.error)}</div>`;
      if (cancel) cancel.disabled = true;
      return;
    }
    if (!this.task) {
      el.innerHTML = `<div class="panel-head"><h3>${icon('pulse', 13)} 训练进度</h3><span class="badge tone-muted">空闲</span></div>
        <div class="panel-body">${emptyState('trophy', '尚未运行训练赛', '选择训练者/被训练者后点击「开始训练赛」；自对弈会运行但不计分。')}</div>`;
      if (cancel) cancel.disabled = true;
      return;
    }
    const total = Number(this.task.progress?.total) || 0;
    const done = Number(this.task.progress?.done) || 0;
    const pct = total ? Math.min(100, (done / total) * 100) : 0;
    const running = ['running', 'queued'].includes(this.task.status);
    if (cancel) cancel.disabled = !running;
    const result = this.task.result;
    let actions = '';
    if (this.task.status === 'done') {
      actions = `<a class="btn btn-ghost btn-sm" href="${api.trainingReportUrl(this.task.id)}" target="_blank" rel="noopener">${icon('download', 12)} HTML 报告</a>
        <a class="btn btn-ghost btn-sm" href="${api.trainingExportUrl(this.task.id, 'json')}">${icon('download', 12)} JSON</a>
        <a class="btn btn-ghost btn-sm" href="${api.trainingExportUrl(this.task.id, 'csv')}">${icon('download', 12)} CSV</a>`;
    }
    el.innerHTML = `<div class="panel-head"><h3>${icon('pulse', 13)} 训练进度</h3>
      <span class="badge tone-${running ? 'info' : this.task.status === 'done' ? 'success' : 'muted'}">${running ? '运行中' : this.task.status}</span></div>
      <div class="panel-body">
        <div class="progress-row">
          <div class="progress-bar"><div class="progress-fill ${this.task.status === 'error' ? 'error' : ''}" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="progress-pct">${pct.toFixed(1)}%</span>
        </div>
        <div class="progress-meta">
          <span>${done} / ${total || '—'} 场</span>
          <span>${running ? '运行中' : result ? `计分 ${result.scored_matches ?? '—'} 场 · 自对弈 ${result.self_matches ?? '—'} 场` : ''}</span>
        </div>
        ${this.task.error ? `<p class="error-box" style="margin-top:8px">${esc(this.task.error)}</p>` : ''}
        ${actions ? `<div class="btn-row" style="margin-top:8px">${actions}</div>` : ''}
      </div>`;
  }

  renderResults() {
    const el = this.els.results;
    const result = this.task?.result;
    if (!el) return;
    if (!result) {
      el.innerHTML = '';
      return;
    }
    const rankings = result.rankings || [];
    const per = result.per_trainee || {};
    const self = result.self_play || {};
    const matches = result.matches || [];
    const trainers = result.config?.trainers || result.trainers || [];
    const trainees = result.config?.trainees || result.trainees || [];
    const trainerMap = result.per_trainer || {};

    const catBadge = (info) => {
      const cat = info?.category || 'unrated';
      return `<span class="cat-badge cat-${esc(cat)}">${esc(info?.category_label || '未评级')}</span>`;
    };
    const strategyCell = (info) => `<span class="strategy-cell">${catBadge(info)}
      <b>${esc(info?.display_name || info?.key || '—')}</b>
      ${info?.alias ? `<span class="chip-alias">${esc(info.alias)}</span>` : ''}
      ${info?.id ? `<span class="mono small">${esc(info.id)}</span>` : ''}</span>`;

    const rows = rankings.map((row) => {
      const info = per[row.key] || {};
      const scored = info.scored || {};
      return `<tr>
        <td class="mono">${row.rank ?? '—'}</td>
        <td>${strategyCell({ ...info, display_name: row.display_name || info.display_name || row.key })}</td>
        <td class="mono">${row.matches ?? 0}</td>
        <td class="mono">${row.wins ?? 0}/${row.draws ?? 0}/${row.losses ?? 0}</td>
        <td class="mono">${fmtPct(row.win_rate)}</td>
        <td class="mono"><b>${fmtNum(row.expected_score, 3)}</b></td>
        <td class="mono">${fmtPct(row.not_won_rate)}</td>
        <td class="mono">${fmtNum(info.vs_trainers?.expected_score, 3)}</td>
        <td class="mono">${fmtNum(info.vs_trainees?.expected_score, 3)}</td>
        <td class="mono">${row.self_matches ?? info.self_matches ?? 0}</td>
        <td class="mono">${scored.errors ?? 0}</td>
      </tr>`;
    }).join('');

    const trainerRows = trainers.map((tr) => ({ ...(trainerMap[tr.key] || {}), ...tr }))
      .sort((a, b) => {
        const avg = (entry) => {
          const vals = Object.values(entry.by_trainee || {})
            .filter((sub) => (sub.stats?.matches || 0) > 0)
            .map((sub) => 1 - (sub.stats?.expected_score ?? 0.5));
          return vals.length ? vals.reduce((x, y) => x + y, 0) / vals.length : 1;
        };
        return avg(a) - avg(b);
      });
    const trainerHeader = trainees.map((t) =>
      `<th class="group" colspan="3">vs ${esc(t.display_name || t.key)}</th>`).join('');
    const trainerSubHeader = trainees.map(() =>
      '<th>场次</th><th>被训练者 W/D/L</th><th>被训练者期望</th>').join('');
    const trainerBody = trainerRows.map((tr) => {
      const cells = [`<td>${strategyCell(tr)}</td>`];
      const vals = [];
      trainees.forEach((t) => {
        const sub = (tr.by_trainee || {})[t.key];
        const stats = sub?.stats;
        if (!stats || !stats.matches) {
          cells.push('<td class="mono muted">—</td><td class="mono muted">—</td><td class="mono muted">—</td>');
          return;
        }
        const traineeWins = stats.losses ?? 0;
        const traineeDraws = stats.draws ?? 0;
        const traineeLosses = stats.wins ?? 0;
        const traineeExp = 1 - (stats.expected_score ?? 0.5);
        vals.push(traineeExp);
        cells.push(`<td class="mono">${stats.matches}</td>
          <td class="mono">${traineeWins}/${traineeDraws}/${traineeLosses}</td>
          <td class="mono"><b>${fmtNum(traineeExp, 3)}</b></td>`);
      });
      const avg = vals.length ? vals.reduce((x, y) => x + y, 0) / vals.length : null;
      cells.push(`<td class="mono"><b>${avg == null ? '—' : fmtNum(avg, 3)}</b></td>`);
      return `<tr>${cells.join('')}</tr>`;
    }).join('');

    const selfRows = Object.entries(self).map(([key, info]) => `<tr>
      <td>${strategyCell(per[key] || { display_name: key })}</td>
      <td class="mono">${info.matches ?? 0}</td>
      <td class="mono">${info.a_wins ?? 0}</td>
      <td class="mono">${info.b_wins ?? 0}</td>
      <td class="mono">${info.draws ?? 0}</td>
      <td class="mono">${info.errors ?? 0}</td>
      <td class="mono">${fmtNum(info.avg_score_a, 2)}</td>
      <td class="mono">${fmtNum(info.avg_score_b, 2)}</td>
    </tr>`).join('');

    const matchRows = matches.slice(0, 300).map((m) => `<tr>
      <td class="mono">${m.index ?? '—'}</td>
      <td>${esc(m.kind_label || m.kind || '—')}</td>
      <td>${esc(m.a_name || m.a_key || '—')} vs ${esc(m.b_name || m.b_key || '—')}</td>
      <td class="mono">${Array.isArray(m.score) ? `${fmtNum(m.score[0], 0)} : ${fmtNum(m.score[1], 0)}` : '—'}</td>
      <td>${m.scored ? '计分' : '<span class="muted">自对弈·不计分</span>'}</td>
      <td>${esc(m.error || '—')}</td>
    </tr>`).join('');

    const strategyCard = (info) => {
      const cat = info.category || 'unrated';
      return `<div class="strategy-item cat-border-${esc(cat)}">
        <div class="strategy-head">${catBadge(info)}<b>${esc(info.display_name || info.name || info.key)}</b>
          ${info.alias ? `<span class="chip-alias">${esc(info.alias)}</span>` : ''}
          ${info.tier ? `<span class="chip-tier">${esc(info.tier)}</span>` : ''}
          ${info.id ? `<span class="mono small">${esc(info.id)}</span>` : ''}</div>
        <div class="strategy-desc">${esc(info.description || '—')}</div>
        ${info.note ? `<div class="strategy-note">分级：${esc(info.note)}</div>` : ''}
      </div>`;
    };
    const strategyDetails = `
      <details class="strategy-details">
        <summary>训练者策略清单与描述（${trainers.length} 个）</summary>
        <div class="strategy-grid">${trainers.map(strategyCard).join('')}</div>
      </details>
      <details class="strategy-details" open>
        <summary>被训练者策略清单与描述（${trainees.length} 个）</summary>
        <div class="strategy-grid">${trainees.map(strategyCard).join('')}</div>
      </details>`;

    el.innerHTML = `
      <section class="panel">
        <div class="panel-head"><h3>${icon('trophy', 13)} 训练赛结果</h3><span class="muted small">按被训练者拆分统计</span></div>
        <div class="panel-body">
          <div class="stat-cards">
            <div class="stat-card"><span class="stat-label">训练者</span><span class="stat-value mono">${trainers.length}</span></div>
            <div class="stat-card"><span class="stat-label">被训练者</span><span class="stat-value mono">${trainees.length}</span></div>
            <div class="stat-card"><span class="stat-label">总场次</span><span class="stat-value mono">${result.total_matches ?? matches.length}</span></div>
            <div class="stat-card"><span class="stat-label">计分场次</span><span class="stat-value mono">${result.scored_matches ?? '—'}</span></div>
            <div class="stat-card"><span class="stat-label">自对弈（不计分）</span><span class="stat-value mono">${result.self_matches ?? '—'}</span></div>
            <div class="stat-card"><span class="stat-label">耗时</span><span class="stat-value mono">${fmtNum(result.elapsed_s, 1)}s</span></div>
          </div>
          <div class="strategy-details-wrap">${strategyDetails}</div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h3>${icon('chart', 13)} 被训练者排名</h3><span class="muted small">自对弈不计入</span></div>
        <div class="panel-body">
          <div class="scroll"><table class="data compact"><thead><tr>
            <th>#</th><th>被训练者</th><th>计分场次</th><th>胜/平/负</th><th>胜率</th><th>期望得分</th>
            <th>未获胜率</th><th>对训练者期望分</th><th>对被训练者期望分</th><th>自对弈场次</th><th>错误</th>
          </tr></thead><tbody>${rows || '<tr><td colspan="11">无数据</td></tr>'}</tbody></table></div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h3>${icon('layers', 13)} 训练者表现</h3><span class="muted small">按被训练者拆分 · 被训练者视角</span></div>
        <div class="panel-body">
          <p class="muted small">每个被训练者独立一组列：同一训练者对不同被训练者的成绩不再合并；训练者按“被训练者平均期望得分”升序（越难越靠前）。</p>
          <div class="scroll"><table class="data compact trainer-breakdown"><thead>
            <tr><th rowspan="2">训练者</th>${trainerHeader}<th rowspan="2">平均<br><span class="muted small">参考</span></th></tr>
            <tr>${trainerSubHeader}</tr>
          </thead><tbody>${trainerBody || '<tr><td colspan="10">无训练者数据</td></tr>'}</tbody></table></div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h3>${icon('pulse', 13)} 自对弈（分析用，不计分）</h3></div>
        <div class="panel-body">
          <div class="scroll"><table class="data compact"><thead><tr>
            <th>被训练者</th><th>场次</th><th>A 胜</th><th>B 胜</th><th>平</th><th>错误</th><th>平均 A 分</th><th>平均 B 分</th>
          </tr></thead><tbody>${selfRows || '<tr><td colspan="8">无自对弈</td></tr>'}</tbody></table></div>
        </div>
      </section>
      <section class="panel">
        <div class="panel-head"><h3>${icon('grid', 13)} 对局明细</h3><span class="muted small">前 ${Math.min(300, matches.length)} / ${matches.length} 场</span></div>
        <div class="panel-body">
          <div class="scroll"><table class="data compact"><thead><tr>
            <th>#</th><th>类型</th><th>A vs B</th><th>比分</th><th>计分</th><th>错误</th>
          </tr></thead><tbody>${matchRows || '<tr><td colspan="6">无对局</td></tr>'}</tbody></table></div>
        </div>
      </section>`;
  }
}

function ruleOptions(list, selected) {
  return (list || [])
    .map((r) => `<option value="${esc(r.id)}" ${r.id === selected ? 'selected' : ''}>${esc(r.name || r.id)}</option>`)
    .join('');
}

export default TrainingView;

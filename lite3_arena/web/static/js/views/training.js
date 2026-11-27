/**
 * 训练赛视图：选择训练者/被训练者，运行专项对局。
 *
 * 规则：每个被训练者都要和所有训练者、所有被训练者（含自己）打；
 * 训练者之间不打；自对弈只用于分析，不计入得分。
 */

import {
  $, $$, esc, fmtNum, fmtPct, toast, icon, downloadText, confirmDialog,
} from '../ui.js';
import { state, presetList, strategyName } from '../state.js';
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
  }

  mount(root) {
    const meta = state.meta || {};
    const strategies = (meta.strategies || []).filter((s) => s.id !== 'human');
    const sensors = presetList('sensors');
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
            <div class="panel-body"><div class="chip-list" id="r-trainers">${trainerOptions}</div></div>
          </section>
          <section class="panel">
            <div class="panel-head"><h3>${icon('target', 13)} 被训练者</h3><span class="muted small" id="r-trainee-count"></span></div>
            <div class="panel-body"><div class="chip-list" id="r-trainees">${traineeOptions}</div></div>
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

  chipHtml(kind, strategy) {
    const selected = (kind === 'trainer' ? this.selectedTrainers : this.selectedTrainees)
      .has(strategy.id);
    return `<label class="chip ${selected ? 'active' : ''}"><input type="checkbox" value="${esc(strategy.id)}" ${selected ? 'checked' : ''}>${esc(strategy.name || strategy.id)}</label>`;
  }

  bind(root) {
    $('#r-start', root)?.addEventListener('click', () => this.startTraining({}));
    $('#r-cancel', root)?.addEventListener('click', () => this.cancelTraining());
    $('#r-trainers', root)?.addEventListener('change', () => this.syncSelection('trainer'));
    $('#r-trainees', root)?.addEventListener('change', () => this.syncSelection('trainee'));
    $('#r-arenas', root)?.addEventListener('change', () => this.syncArenaChips());
    $('#r-seeds', root)?.addEventListener('change', () => this.refreshEstimate());
    $('#r-workers', root)?.addEventListener('change', () => this.refreshEstimate());
  }

  syncSelection(kind) {
    const selector = kind === 'trainer' ? '#r-trainers' : '#r-trainees';
    const set = kind === 'trainer' ? this.selectedTrainers : this.selectedTrainees;
    set.clear();
    $$(`${selector} input:checked`, this.els.root).forEach((input) => set.add(input.value));
    $$(`${selector} .chip`, this.els.root).forEach((chip) => {
      chip.classList.toggle('active', Boolean(chip.querySelector('input')?.checked));
    });
    this.refreshCounts();
    this.refreshEstimate();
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
      trainers: [...this.selectedTrainers],
      trainees: [...this.selectedTrainees],
      seeds_per_pair: Math.max(1, Math.min(1000, Number($('#r-seeds', this.els.root)?.value) || 3)),
      max_workers: Math.max(0, Number($('#r-workers', this.els.root)?.value) || 0),
      sensor: $('#r-sensor', this.els.root)?.value || 'realistic',
      seed_base: Number($('#r-seedbase', this.els.root)?.value) || 7000,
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
    const rows = rankings.map((row) => {
      const info = per[row.key] || {};
      const scored = info.scored || {};
      return `<tr>
        <td class="mono">${row.rank ?? '—'}</td>
        <td><strong>${esc(row.display_name || row.key)}</strong></td>
        <td class="mono">${row.matches ?? 0}</td>
        <td class="mono">${row.wins ?? 0}/${row.draws ?? 0}/${row.losses ?? 0}</td>
        <td class="mono">${fmtPct(row.win_rate)}</td>
        <td class="mono">${fmtNum(row.expected_score, 3)}</td>
        <td class="mono">${fmtPct(row.not_won_rate)}</td>
        <td class="mono">${fmtNum(info.vs_trainers?.expected_score, 3)}</td>
        <td class="mono">${fmtNum(info.vs_trainees?.expected_score, 3)}</td>
        <td class="mono">${row.self_matches ?? info.self_matches ?? 0}</td>
        <td class="mono">${scored.errors ?? 0}</td>
      </tr>`;
    }).join('');
    const selfRows = Object.entries(self).map(([key, info]) => `<tr>
      <td>${esc(per[key]?.display_name || key)}</td>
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
    el.innerHTML = `
      <section class="panel">
        <div class="panel-head"><h3>${icon('trophy', 13)} 训练赛结果</h3></div>
        <div class="panel-body">
          <div class="stat-cards">
            <div class="stat-card"><span class="stat-label">训练者</span><span class="stat-value mono">${trainers.length}</span></div>
            <div class="stat-card"><span class="stat-label">被训练者</span><span class="stat-value mono">${trainees.length}</span></div>
            <div class="stat-card"><span class="stat-label">总场次</span><span class="stat-value mono">${result.total_matches ?? matches.length}</span></div>
            <div class="stat-card"><span class="stat-label">计分场次</span><span class="stat-value mono">${result.scored_matches ?? '—'}</span></div>
            <div class="stat-card"><span class="stat-label">自对弈（不计分）</span><span class="stat-value mono">${result.self_matches ?? '—'}</span></div>
            <div class="stat-card"><span class="stat-label">耗时</span><span class="stat-value mono">${fmtNum(result.elapsed_s, 1)}s</span></div>
          </div>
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
        <div class="panel-head"><h3>${icon('layers', 13)} 自对弈（分析用，不计分）</h3></div>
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

export default TrainingView;

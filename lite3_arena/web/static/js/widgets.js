/**
 * 复用 UI 组件：策略参数控件、结果统计、标签等。
 */

import { esc, fmtNum, fmtPct, icon } from './ui.js';

/* ------------------------------------------------------------------ */
/* 策略参数控件（由 ParamSpec schema 自动生成）                          */
/* ------------------------------------------------------------------ */

const TYPE_LABELS = { float: '浮点', int: '整数', bool: '开关', choice: '枚举' };

function coerce(p, raw) {
  if (p.type === 'float') return Number(raw);
  if (p.type === 'int') return Math.round(Number(raw));
  if (p.type === 'bool') return Boolean(raw);
  return raw;
}

function rangeOf(p) {
  let min = p.min;
  let max = p.max;
  if (p.type === 'bool') return { min: 0, max: 1 };
  if (min == null && max == null) {
    const d = Number(p.default) || 0;
    min = Math.min(0, d - 1);
    max = Math.max(d + 1, 1);
  } else if (min == null) {
    min = Math.min(0, Number(max) - 1);
  } else if (max == null) {
    max = Number(min) + 1;
  }
  return { min: Number(min), max: Number(max) };
}

/**
 * 渲染参数列表到容器。
 * @param {HTMLElement} container
 * @param {Array} schema ParamSpec 列表
 * @param {object} values 当前参数值
 * @param {(key:string, value:any)=>void} onChange
 */
export function renderParams(container, schema, values, onChange) {
  if (!container) return;
  container.innerHTML = '';
  if (!Array.isArray(schema) || schema.length === 0) {
    container.innerHTML = '<div class="empty small">该策略没有可调参数</div>';
    return;
  }
  for (const p of schema) {
    const value = values && values[p.key] !== undefined ? values[p.key] : p.default;
    const row = document.createElement('div');
    row.className = 'param-row';
    row.title = p.description || '';
    if (p.type === 'bool') {
      row.innerHTML = `
        <div class="param-line">
          <label class="param-label" for="param-${esc(p.key)}">${esc(p.label)}</label>
          <label class="switch">
            <input type="checkbox" id="param-${esc(p.key)}" ${value ? 'checked' : ''}>
            <span class="switch-track"></span>
          </label>
        </div>
        <div class="param-desc">${esc(p.description || '')}</div>`;
      row.querySelector('input').addEventListener('change', (ev) => {
        onChange?.(p.key, ev.target.checked);
      });
      container.appendChild(row);
      continue;
    }
    if (p.type === 'choice') {
      const choices = p.choices || [];
      row.innerHTML = `
        <div class="param-line">
          <label class="param-label" for="param-${esc(p.key)}">${esc(p.label)}</label>
          <select class="input input-sm" id="param-${esc(p.key)}">
            ${choices.map((c) => `<option value="${esc(c)}" ${String(c) === String(value) ? 'selected' : ''}>${esc(c)}</option>`).join('')}
          </select>
        </div>
        <div class="param-desc">${esc(p.description || '')}</div>`;
      row.querySelector('select').addEventListener('change', (ev) => onChange?.(p.key, ev.target.value));
      container.appendChild(row);
      continue;
    }
    const { min, max } = rangeOf(p);
    const step = p.step != null ? Number(p.step) : p.type === 'int' ? 1 : 0.01;
    row.innerHTML = `
      <div class="param-line">
        <label class="param-label" for="param-${esc(p.key)}">${esc(p.label)}</label>
        <span class="param-value mono" data-param-value>${formatParamValue(p, value)}</span>
      </div>
      <input class="range" type="range" id="param-${esc(p.key)}" min="${min}" max="${max}" step="${step}" value="${Number(value) || 0}">
      <div class="param-meta">
        <span>${esc(formatParamValue(p, min))}</span>
        <span class="param-desc-inline">${esc(p.description || '')}</span>
        <span>${esc(formatParamValue(p, max))}</span>
      </div>`;
    const range = row.querySelector('input');
    const readout = row.querySelector('[data-param-value]');
    range.addEventListener('input', () => {
      const v = coerce(p, range.value);
      readout.textContent = formatParamValue(p, v);
      onChange?.(p.key, v);
    });
    container.appendChild(row);
  }
}

export function formatParamValue(p, value) {
  if (p.type === 'bool') return value ? '开' : '关';
  if (p.type === 'int') return String(Math.round(Number(value) || 0));
  if (p.type === 'float') {
    const step = p.step != null ? Number(p.step) : 0.01;
    const digits = step >= 1 ? 0 : step >= 0.1 ? 1 : 2;
    return Number(value).toFixed(digits);
  }
  return String(value);
}

/* ------------------------------------------------------------------ */
/* 下拉选项                                                            */
/* ------------------------------------------------------------------ */

export function strategyOptions(strategies, selectedId) {
  return (strategies || [])
    .map(
      (s) =>
        `<option value="${esc(s.id)}" ${s.id === selectedId ? 'selected' : ''}>${
          s.category_short ? `[${esc(s.category_short)}] ` : ''
        }${esc(s.name || s.id)}${s.kind === 'external' ? '（真人）' : ''}</option>`
    )
    .join('');
}

export function arenaOptions(arenas, selectedId) {
  return (arenas || [])
    .map((a) => `<option value="${esc(a.id)}" ${a.id === selectedId ? 'selected' : ''}>${esc(a.name || a.id)}</option>`)
    .join('');
}

export function presetOptions(list, selectedId) {
  return (list || [])
    .map((p) => `<option value="${esc(p.id || p.name)}" ${(p.id || p.name) === selectedId ? 'selected' : ''}>${esc(p.name || p.id)}</option>`)
    .join('');
}

/* ------------------------------------------------------------------ */
/* 回合结局 / 比分                                                      */
/* ------------------------------------------------------------------ */

export const OUTCOME_LABELS = {
  a_out: 'A 出界',
  b_out: 'B 出界',
  both_out: '双方出界',
  collision: '碰撞判负',
  a_fell: 'A 移动失效',
  b_fell: 'B 移动失效',
  timeout_draw: '超时平局',
  timeout_judge_a: '超时判 A 胜',
  timeout_judge_b: '超时判 B 胜',
  win_out: '逼出对手',
  lose_out: '被逼出界',
  timeout: '超时',
  win: '胜',
  loss: '负',
  draw: '平',
};

export function outcomeLabel(outcome) {
  return OUTCOME_LABELS[outcome] || outcome || '—';
}

export function outcomeTone(outcome) {
  if (['collision', 'both_out', 'a_fell', 'b_fell'].includes(outcome)) return 'danger';
  if (['a_out', 'b_out'].includes(outcome)) return 'warning';
  if (outcome && outcome.startsWith('timeout')) return 'muted';
  if (outcome === 'win_out' || outcome === 'win') return 'success';
  if (outcome === 'lose_out' || outcome === 'loss') return 'danger';
  return 'info';
}

export function winnerLabel(winner, names = ['A 队', 'B 队']) {
  if (winner === 0) return `${names[0]} 获胜`;
  if (winner === 1) return `${names[1]} 获胜`;
  return '平局';
}

export function resultScore(result) {
  const score = Array.isArray(result?.score) ? result.score : [0, 0];
  return score.map((s) => Number(s) || 0);
}

/** 比赛结果头部（比分 + 胜者）HTML。 */
export function resultHeadline(result, names = ['A 队', 'B 队']) {
  const score = resultScore(result);
  const winner = result?.winner;
  return `
    <div class="result-headline">
      <div class="result-team ${winner === 0 ? 'winner' : ''}">
        <span class="result-team-name">${esc(names[0])}</span>
        <span class="result-score mono">${fmtNum(score[0], 0)}</span>
      </div>
      <div class="result-vs">
        <span class="result-winner ${winner == null ? 'draw' : ''}">${esc(winnerLabel(winner, names))}</span>
        <span class="muted small">${result?.elapsed_sim_s != null ? `仿真时长 ${fmtNum(result.elapsed_sim_s, 1)}s` : ''}</span>
      </div>
      <div class="result-team ${winner === 1 ? 'winner' : ''}">
        <span class="result-score mono">${fmtNum(score[1], 0)}</span>
        <span class="result-team-name">${esc(names[1])}</span>
      </div>
    </div>`;
}

/** 回合结果表格。 */
export function roundsTable(rounds) {
  if (!Array.isArray(rounds) || rounds.length === 0) {
    return '<div class="empty small">暂无回合数据</div>';
  }
  return `<table class="data-table compact">
    <thead><tr><th>回合</th><th>结局</th><th>比分</th><th>时长</th><th>判定原因</th></tr></thead>
    <tbody>${rounds
      .map(
        (r) => `<tr>
          <td class="mono">R${(r.index ?? 0) + 1}</td>
          <td><span class="badge tone-${outcomeTone(r.outcome)}">${esc(outcomeLabel(r.outcome))}</span></td>
          <td class="mono">${fmtNum(r.points?.[0], 0)} : ${fmtNum(r.points?.[1], 0)}</td>
          <td class="mono">${fmtNum(r.duration, 1)}s</td>
          <td class="reason-cell">${esc(r.reason || '—')}</td>
        </tr>`
      )
      .join('')}</tbody></table>`;
}

/* ------------------------------------------------------------------ */
/* 指标统计                                                            */
/* ------------------------------------------------------------------ */

const METRIC_ROWS = [
  ['distance_traveled_m', '移动距离', 'm', 2],
  ['avg_speed', '平均速度', 'm/s', 2],
  ['max_speed', '最高速度', 'm/s', 2],
  ['min_boundary_clearance_m', '最小离界距离', 'm', 3],
  ['time_in_danger_s', '危险区停留', 's', 2],
  ['danger_entries', '进入危险区次数', '次', 0],
  ['closest_approach_m', '双方最近距离', 'm', 3],
  ['near_miss_count', '擦身次数', '次', 0],
  ['yaw_reversals_per_s', '偏航反转频率', 'Hz', 2],
  ['cmd_smoothness', '指令平滑度', '', 2],
  ['idle_time_s', '空转时间', 's', 2],
  ['collision_count', '碰撞次数', '次', 0],
];

function dogStatsArray(result) {
  const stats = result?.stats || {};
  for (const key of ['dogs', 'per_dog', 'dog_stats', 'agents']) {
    if (Array.isArray(stats[key]) && stats[key].length) return stats[key];
  }
  return null;
}

/**
 * 生成每狗指标表（后端缺字段时只显示已有项）。
 */
export function dogMetricsTable(result) {
  const dogs = dogStatsArray(result);
  const stats = result?.stats || {};
  if (!dogs) {
    const rows = [];
    if (stats.closest_approach_m != null) rows.push(['双方最近距离', `${fmtNum(stats.closest_approach_m, 3)} m`]);
    if (stats.near_miss_count != null) rows.push(['擦身次数', `${fmtNum(stats.near_miss_count, 0)} 次`]);
    if (stats.duration_s != null) rows.push(['总时长', `${fmtNum(stats.duration_s, 2)} s`]);
    if (!rows.length) return '<div class="empty small">该对局没有返回详细指标</div>';
    return `<table class="data-table compact"><tbody>${rows
      .map(([k, v]) => `<tr><td>${k}</td><td class="mono">${v}</td></tr>`)
      .join('')}</tbody></table>`;
  }
  const available = METRIC_ROWS.filter(([key]) => dogs.some((d) => d && d[key] != null));
  if (!available.length) return '<div class="empty small">该对局没有返回详细指标</div>';
  return `<table class="data-table compact metrics-table">
    <thead><tr><th>指标</th><th class="col-a">A 队</th><th class="col-b">B 队</th></tr></thead>
    <tbody>${available
      .map(
        ([key, label, unit, digits]) => `<tr>
          <td>${label}</td>
          <td class="mono">${dogs[0] && dogs[0][key] != null ? `${fmtNum(dogs[0][key], digits)} ${unit}` : '—'}</td>
          <td class="mono">${dogs[1] && dogs[1][key] != null ? `${fmtNum(dogs[1][key], digits)} ${unit}` : '—'}</td>
        </tr>`
      )
      .join('')}</tbody></table>`;
}

/* ------------------------------------------------------------------ */
/* 空状态 / 加载 / 错误                                                  */
/* ------------------------------------------------------------------ */

export function emptyState(iconName, title, message = '', actions = '') {
  return `<div class="empty-state">
    <div class="empty-icon">${icon(iconName, 30)}</div>
    <div class="empty-title">${esc(title)}</div>
    ${message ? `<div class="empty-message">${esc(message)}</div>` : ''}
    ${actions ? `<div class="empty-actions">${actions}</div>` : ''}
  </div>`;
}

export function loadingRow(text = '加载中…') {
  return `<div class="loading-row"><span class="spinner"></span>${esc(text)}</div>`;
}

export function errorBox(message) {
  return `<div class="error-box">${icon('warn', 14)}<span>${esc(message)}</span></div>`;
}

/* ------------------------------------------------------------------ */
/* 数值格式                                                            */
/* ------------------------------------------------------------------ */

export function metricsSummary(snapshot, arenaPolygon) {
  if (!snapshot || !snapshot.dogs || snapshot.dogs.length < 2) return null;
  const [a, b] = snapshot.dogs;
  const dist = Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
  void arenaPolygon;
  return { dist };
}

export function fmtPctMaybe(v) {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  return fmtPct(v, 1);
}

export function badge(text, tone = 'info') {
  return `<span class="badge tone-${tone}">${esc(text)}</span>`;
}

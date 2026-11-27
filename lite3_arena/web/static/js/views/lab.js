/**
 * 策略实验室：A/B 策略选择与参数自动生成、机器人/感知/规则/出生点预设、
 * 高级 JSON 编辑、配置保存/加载/导入导出、一键开战。
 */

import { $, $$, esc, toast, modal, icon, downloadText } from '../ui.js';
import {
  state, saveLabConfig, normalizeLabConfig, buildSessionBody, strategyById,
  strategyParamsDefaults, presetList, backendInfo, isHumanStrategy,
  loadPresets, savePreset, deletePreset, saveTournamentConfig, presetProfile,
} from '../state.js';
import { api } from '../api.js';
import { renderParams, strategyOptions, arenaOptions, presetOptions } from '../widgets.js';

const ADVANCED_KEY = '__custom__';

export class LabView {
  constructor(app) {
    this.app = app;
    this.id = 'lab';
    this.title = '策略实验室';
    this.els = {};
    this.advancedOpen = false;
  }

  /* ================================================================== */

  mount(root) {
    const meta = state.meta || {};
    const lab = state.lab;
    const strategies = meta.strategies || [];
    const arenas = meta.arenas || [];
    const robots = presetList('robots');
    const sensors = presetList('sensors');
    const rulesList = presetList('rules');
    const spawns = presetList('spawns');

    root.innerHTML = `
      <div class="view view-lab">
        <section class="panel agent-card" data-side="0">
          <div class="panel-head">
            <h3><span class="team-dot team-a"></span> A 队策略 <span class="muted small">蓝方</span></h3>
            <span class="muted small mono" id="lab-sid-0">—</span>
          </div>
          <div class="panel-body">
            <div class="form-grid two">
              <label class="field"><span>策略</span><select class="input" id="lab-strategy-0">${strategyOptions(strategies, lab.agents[0].strategyId)}</select></label>
              <label class="field"><span>机器人档案</span><select class="input" id="lab-robot-0">${robotOptions(robots, lab.agents[0])}</select></label>
              <label class="field"><span>感知档案</span><select class="input" id="lab-sensor-0">${sensorOptions(sensors, lab.agents[0])}</select></label>
              <label class="field"><span>显示名称</span><input class="input" id="lab-name-0" value="${esc(lab.agents[0].displayName || 'A 队 · 蓝')}"></label>
            </div>
            <div class="strategy-desc" id="lab-desc-0"></div>
            <div class="subhead">策略参数 <span class="muted small" id="lab-param-count-0"></span></div>
            <div class="params" id="lab-params-0"></div>
          </div>
        </section>
        <section class="panel agent-card" data-side="1">
          <div class="panel-head">
            <h3><span class="team-dot team-b"></span> B 队策略 <span class="muted small">橙方</span></h3>
            <span class="muted small mono" id="lab-sid-1">—</span>
          </div>
          <div class="panel-body">
            <div class="form-grid two">
              <label class="field"><span>策略</span><select class="input" id="lab-strategy-1">${strategyOptions(strategies, lab.agents[1].strategyId)}</select></label>
              <label class="field"><span>机器人档案</span><select class="input" id="lab-robot-1">${robotOptions(robots, lab.agents[1])}</select></label>
              <label class="field"><span>感知档案</span><select class="input" id="lab-sensor-1">${sensorOptions(sensors, lab.agents[1])}</select></label>
              <label class="field"><span>显示名称</span><input class="input" id="lab-name-1" value="${esc(lab.agents[1].displayName || 'B 队 · 橙')}"></label>
            </div>
            <div class="strategy-desc" id="lab-desc-1"></div>
            <div class="subhead">策略参数 <span class="muted small" id="lab-param-count-1"></span></div>
            <div class="params" id="lab-params-1"></div>
          </div>
        </section>
        <aside class="lab-side">
          <section class="panel">
            <div class="panel-head">
              <h3>${icon('target', 13)} 对局设置</h3>
              <button class="btn btn-xs btn-ghost" id="lab-advanced-toggle">${icon('grid', 12)} 高级 JSON</button>
            </div>
            <div class="panel-body form-stack">
              <label class="field"><span>场地</span><select class="input" id="lab-arena">${arenaOptions(arenas, lab.arenaId)}</select></label>
              <div class="form-grid two">
                <label class="field"><span>种子</span><input class="input mono" id="lab-seed" type="number" value="${esc(lab.seed)}"></label>
                <label class="field"><span>后端</span>
                  <select class="input" id="lab-backend">
                    <option value="planar" ${lab.backend === 'planar' ? 'selected' : ''}>planar</option>
                    <option value="mujoco" title="MuJoCo 内置步态为演示实现（非原厂步态），不能作为机器狗能力依据；策略评估请用 planar + 原厂步态档案" ${lab.backend === 'mujoco' ? 'selected' : ''} ${backendInfo().mujoco ? '' : 'disabled'}>mujoco 演示步态（非原厂）</option>
                  </select>
                  <div class="muted small" style="line-height:1.45">MuJoCo 内置步态是本平台演示实现（非原厂步态），仅用于 3D/物理观感；策略评估请用 planar + 原厂步态档案。</div>
                </label>
                <label class="field"><span>规则预设</span><select class="input" id="lab-rules">${ruleOptions(rulesList, lab)}</select></label>
                <label class="field"><span>出生点预设</span><select class="input" id="lab-spawn">${spawnOptions(spawns, lab)}</select></label>
                <label class="field"><span>回放倍速</span>
                  <select class="input mono" id="lab-speed">
                    ${[0.25, 0.5, 1, 2, 4, 8].map((v) => `<option value="${v}" ${Number(lab.speed) === v ? 'selected' : ''}>${v}×</option>`).join('')}
                  </select>
                </label>
              </div>
              <div id="lab-advanced" class="advanced-editor ${this.advancedOpen ? '' : 'hidden'}">
                <div class="advanced-head">
                  <span>会话请求 JSON（DESIGN §10.3）</span>
                  <div class="btn-row">
                    <button class="btn btn-xs" id="lab-json-apply">应用</button>
                    <button class="btn btn-xs btn-ghost" id="lab-json-format">格式化</button>
                  </div>
                </div>
                <textarea class="input code-area" id="lab-json" spellcheck="false"></textarea>
                <div class="muted small">可直接编辑 arena / agents / rules / spawn / seed / backend / speed；应用后回写到上方控件。</div>
              </div>
            </div>
          </section>
          <section class="panel">
            <div class="panel-head"><h3>${icon('save', 13)} 配置方案</h3></div>
            <div class="panel-body form-stack">
              <div class="btn-row">
                <button class="btn btn-sm" id="lab-save-preset">${icon('save', 12)} 保存配置</button>
                <button class="btn btn-sm" id="lab-export">${icon('download', 12)} 导出</button>
                <button class="btn btn-sm" id="lab-import">${icon('upload', 12)} 导入</button>
              </div>
              <input type="file" id="lab-file" class="hidden" accept=".json,application/json">
              <div class="preset-list" id="lab-presets"></div>
            </div>
          </section>
          <section class="panel">
            <div class="panel-body">
              <button class="btn btn-primary btn-block" id="lab-start">${icon('play', 13)} 用此配置开战</button>
              <button class="btn btn-block btn-ghost" id="lab-to-tournament">${icon('trophy', 13)} 加入锦标赛配置</button>
              <p class="muted small center">将跳转到对战/锦标赛视图并按当前配置创建任务。</p>
            </div>
          </section>
        </aside>
        <section class="panel lab-info">
          <div class="panel-head"><h3>${icon('flag', 13)} 规则与场地说明</h3></div>
          <div class="panel-body" id="lab-rules-info"></div>
        </section>
      </div>`;

    this.els = {
      root,
      advanced: $('#lab-advanced', root),
      json: $('#lab-json', root),
      rulesInfo: $('#lab-rules-info', root),
      presets: $('#lab-presets', root),
    };
    this.bind(root);
    for (const i of [0, 1]) this.renderAgentCard(i);
    this.renderPresetList();
    this.renderRulesInfo();
    if (this.advancedOpen) this.fillJson();
  }

  /* ================================================================== */

  bind(root) {
    for (const i of [0, 1]) {
      $(`#lab-strategy-${i}`, root)?.addEventListener('change', (ev) => {
        this.changeStrategy(i, ev.target.value);
      });
      $(`#lab-robot-${i}`, root)?.addEventListener('change', (ev) => {
        const agent = state.lab.agents[i];
        if (ev.target.value === ADVANCED_KEY) return;
        agent.robot = ev.target.value;
        agent.robotObject = null;
        this.persist();
      });
      $(`#lab-sensor-${i}`, root)?.addEventListener('change', (ev) => {
        const agent = state.lab.agents[i];
        if (ev.target.value === ADVANCED_KEY) return;
        agent.sensor = ev.target.value;
        agent.sensorObject = null;
        this.persist();
      });
      $(`#lab-name-${i}`, root)?.addEventListener('input', (ev) => {
        state.lab.agents[i].displayName = ev.target.value;
        this.persistDebounced();
      });
    }
    $('#lab-arena', root)?.addEventListener('change', (ev) => {
      state.lab.arenaId = ev.target.value;
      state.lab.arenaDraft = null;
      this.persist();
    });
    $('#lab-seed', root)?.addEventListener('change', (ev) => {
      state.lab.seed = Number(ev.target.value) || 0;
      this.persist();
    });
    $('#lab-backend', root)?.addEventListener('change', (ev) => {
      state.lab.backend = ev.target.value;
      this.persist();
    });
    $('#lab-rules', root)?.addEventListener('change', (ev) => {
      if (ev.target.value === ADVANCED_KEY) return;
      state.lab.rules = ev.target.value;
      state.lab.rulesObject = null;
      this.persist();
      this.renderRulesInfo();
    });
    $('#lab-spawn', root)?.addEventListener('change', (ev) => {
      if (ev.target.value === ADVANCED_KEY) return;
      state.lab.spawn = ev.target.value;
      state.lab.spawnObject = null;
      this.persist();
      this.renderRulesInfo();
    });
    $('#lab-speed', root)?.addEventListener('change', (ev) => {
      state.lab.speed = Number(ev.target.value) || 1;
      this.persist();
    });
    $('#lab-advanced-toggle', root)?.addEventListener('click', () => {
      this.advancedOpen = !this.advancedOpen;
      this.els.advanced?.classList.toggle('hidden', !this.advancedOpen);
      if (this.advancedOpen) this.fillJson();
    });
    $('#lab-json-apply', root)?.addEventListener('click', () => this.applyJson());
    $('#lab-json-format', root)?.addEventListener('click', () => {
      try {
        const obj = JSON.parse(this.els.json.value);
        this.els.json.value = JSON.stringify(obj, null, 2);
        toast('JSON 已格式化', 'success');
      } catch (err) {
        toast(`JSON 解析失败：${err.message}`, 'error');
      }
    });
    $('#lab-save-preset', root)?.addEventListener('click', () => this.savePresetDialog());
    $('#lab-export', root)?.addEventListener('click', () => {
      downloadText('lite3-config.json', JSON.stringify(state.lab, null, 2));
      toast('配置已导出为 lite3-config.json', 'success');
    });
    $('#lab-import', root)?.addEventListener('click', () => $('#lab-file', root)?.click());
    $('#lab-file', root)?.addEventListener('change', (ev) => this.importFile(ev));
    $('#lab-start', root)?.addEventListener('click', () => this.startBattle());
    $('#lab-to-tournament', root)?.addEventListener('click', () => this.toTournament());
  }

  persist() {
    saveLabConfig(state.lab);
    this.renderAdvancedIfOpen();
  }

  persistDebounced() {
    clearTimeout(this._persistTimer);
    this._persistTimer = setTimeout(() => this.persist(), 250);
  }

  renderAdvancedIfOpen() {
    if (this.advancedOpen && document.activeElement !== this.els.json) this.fillJson();
  }

  /* ================================================================== */
  /* A/B 策略卡片                                                        */
  /* ================================================================== */

  changeStrategy(index, strategyId) {
    const agent = state.lab.agents[index];
    agent.strategyId = strategyId;
    agent.params = strategyParamsDefaults(strategyId);
    this.persist();
    this.renderAgentCard(index);
    const strat = strategyById(strategyId);
    if (isHumanStrategy(strategyId)) {
      toast('已选择真人键盘策略：进入对战后使用 WASD / QE 控制', 'info', 4200);
    } else if (strat) {
      toast(`A${index === 0 ? '' : 'B'} 队策略：${strat.name}`, 'info', 2000);
    }
  }

  renderAgentCard(index) {
    const root = this.els.root;
    if (!root) return;
    const agent = state.lab.agents[index];
    const strat = strategyById(agent.strategyId);
    const desc = $(`#lab-desc-${index}`, root);
    if (desc) {
      desc.innerHTML = strat
        ? `<div class="strategy-desc-head">
             <span class="cat-badge cat-${esc(strat.category || 'unrated')}">${esc(strat.category_label || '未评级')}</span>
             <b>${esc(strat.name)}</b>
             ${strat.alias ? `<span class="tag tag-soft">${esc(strat.alias)}</span>` : ''}
             <span class="tag">${esc(strat.id)}</span>
             ${(strat.tags || []).map((t) => `<span class="tag tag-soft">${esc(t)}</span>`).join('')}
             ${isHumanStrategy(strat.id) ? '<span class="tag tag-accent">真人</span>' : ''}
           </div>
           <p>${esc(strat.description || '暂无说明')}</p>`
        : '<p class="muted">未知策略</p>';
    }
    const sid = $(`#lab-sid-${index}`, root);
    if (sid) sid.textContent = strat?.id || '—';
    const paramsBox = $(`#lab-params-${index}`, root);
    const paramCount = (strat?.params || []).length;
    const count = $(`#lab-param-count-${index}`, root);
    if (count) count.textContent = `${paramCount} 项`;
    // 参数 >=12 项时切两列紧凑布局（CSS 见 .agent-card[data-many-params="1"]）
    const card = paramsBox ? paramsBox.closest('.agent-card') : null;
    if (card) card.dataset.manyParams = paramCount >= 12 ? '1' : '0';
    if (paramsBox) {
      renderParams(paramsBox, strat?.params || [], agent.params, (key, value) => {
        agent.params[key] = value;
        this.persistDebounced();
      });
    }
  }

  renderRulesInfo() {
    const container = this.els.rulesInfo;
    if (!container) return;
    const rulesPreset = resolvePreset('rules', state.lab);
    const spawnPreset = resolvePreset('spawns', state.lab);
    const arena = state.meta?.arenas?.find((a) => a.id === state.lab.arenaId);
    const r = { contact_mode: 'fault', boundary_mode: 'body', rounds: 3, round_seconds: 45, timeout_outcome: 'draw', sudden_death: false, ...(rulesPreset || {}) };
    const sp = { mode: 'symmetric', separation_m: 1.6, min_boundary_clearance_m: 0.45, ...(spawnPreset || {}) };
    const contactText = r.contact_mode === 'push' ? '推挤模式（允许接触，高速对撞才判罚）' : '碰撞判负（胶囊接触即回合结束，双方 0 分）';
    const boundaryText = { center: '狗体中心越界', body: '狗体轮廓任一点越界', margin: '越过内缩安全线即出界' }[r.boundary_mode] || r.boundary_mode;
    container.innerHTML = `
      <div class="rules-grid">
        <div class="rules-block">
          <div class="subhead">${icon('flag', 12)} 规则判定</div>
          <dl class="kv-list">
            <div><dt>碰撞</dt><dd>${esc(contactText)}</dd></div>
            <div><dt>出界</dt><dd>${esc(boundaryText)}</dd></div>
            <div><dt>回合</dt><dd class="mono">${esc(r.rounds)} 回合 × ${esc(r.round_seconds)}s</dd></div>
            <div><dt>超时</dt><dd>${r.timeout_outcome === 'judge_center' ? '距质心近者胜' : '双方 0 分（平局）'}</dd></div>
            <div><dt>加赛</dt><dd>${r.sudden_death ? '平分进入突然死亡' : '平分即平局'}</dd></div>
          </dl>
        </div>
        <div class="rules-block">
          <div class="subhead">${icon('target', 12)} 出生点</div>
          <dl class="kv-list">
            <div><dt>模式</dt><dd>${esc(spawnModeText(sp.mode))}</dd></div>
            <div><dt>间距</dt><dd class="mono">${esc(sp.separation_m)} m</dd></div>
            <div><dt>离界净空</dt><dd class="mono">${esc(sp.min_boundary_clearance_m)} m</dd></div>
            <div><dt>位置抖动</dt><dd class="mono">±${esc(sp.jitter_pos_m)} m</dd></div>
          </dl>
        </div>
        <div class="rules-block">
          <div class="subhead">${icon('arena', 12)} 当前场地</div>
          <dl class="kv-list">
            <div><dt>名称</dt><dd>${esc(arena?.name || '—')}</dd></div>
            <div><dt>顶点</dt><dd class="mono">${arena?.polygon?.length ?? '—'}</dd></div>
            <div><dt>描述</dt><dd>${esc(arena?.description || '—')}</dd></div>
            <div><dt>种子</dt><dd class="mono">${esc(state.lab.seed)}</dd></div>
          </dl>
        </div>
      </div>`;
  }

  /* ================================================================== */
  /* 高级 JSON                                                           */
  /* ================================================================== */

  fillJson() {
    if (!this.els.json) return;
    try {
      const body = buildSessionBody(state.lab);
      this.els.json.value = JSON.stringify(body, null, 2);
    } catch (err) {
      console.warn('[lite3-arena] 生成会话 JSON 失败', err);
    }
  }

  applyJson() {
    let body;
    try {
      body = JSON.parse(this.els.json.value);
    } catch (err) {
      toast(`JSON 解析失败：${err.message}`, 'error');
      return;
    }
    if (!body || typeof body !== 'object') {
      toast('JSON 必须是对象', 'error');
      return;
    }
    const lab = state.lab;
    const meta = state.meta || {};
    try {
      // 场地
      if (body.arena) {
        if (typeof body.arena === 'string') {
          lab.arenaId = body.arena;
          lab.arenaDraft = null;
        } else if (body.arena.arena_id) {
          const exists = (meta.arenas || []).some((a) => a.id === body.arena.arena_id);
          lab.arenaId = exists ? body.arena.arena_id : lab.arenaId;
          lab.arenaDraft = exists ? null : body.arena;
        } else if (Array.isArray(body.arena.polygon)) {
          lab.arenaDraft = {
            id: body.arena.id || 'draft_custom',
            name: body.arena.name || '自定义场地',
            polygon: body.arena.polygon,
            description: body.arena.description || '',
            tags: body.arena.tags || ['draft'],
          };
        }
      }
      // 策略
      if (Array.isArray(body.agents) && body.agents.length >= 2) {
        for (const i of [0, 1]) {
          const a = body.agents[i] || {};
          const agent = lab.agents[i];
          const sid = typeof a.strategy === 'string' ? a.strategy : a.strategy?.id;
          const strat = strategyById(sid);
          if (!strat) throw new Error(`第 ${i + 1} 个 agent 的策略 id 无效：${sid}`);
          agent.strategyId = sid;
          const defaults = strategyParamsDefaults(sid);
          const rawParams = (a.strategy && a.strategy.params) || {};
          const known = new Set((strat.params || []).map((p) => p.key));
          agent.params = { ...defaults };
          for (const [k, v] of Object.entries(rawParams)) {
            if (known.has(k)) agent.params[k] = v;
          }
          agent.robotObject = a.robot && typeof a.robot === 'object' ? a.robot : null;
          agent.robot = agent.robotObject?.id || (typeof a.robot === 'string' ? a.robot : agent.robot);
          agent.sensorObject = a.sensor && typeof a.sensor === 'object' ? a.sensor : null;
          agent.sensor = agent.sensorObject?.id || (typeof a.sensor === 'string' ? a.sensor : agent.sensor);
          agent.displayName = a.display_name || a.displayName || agent.displayName;
        }
      }
      if (body.seed !== undefined) lab.seed = Number(body.seed) || 0;
      if (body.backend) lab.backend = body.backend === 'mujoco' ? 'mujoco' : 'planar';
      if (body.speed !== undefined) lab.speed = Math.max(0.25, Math.min(8, Number(body.speed) || 1));
      if (typeof body.rules === 'string') {
        lab.rules = body.rules;
        lab.rulesObject = null;
      } else if (body.rules && typeof body.rules === 'object') {
        lab.rulesObject = body.rules;
      }
      if (typeof body.spawn === 'string') {
        lab.spawn = body.spawn;
        lab.spawnObject = null;
      } else if (body.spawn && typeof body.spawn === 'object') {
        lab.spawnObject = body.spawn;
      }
      saveLabConfig(lab);
      toast('JSON 已应用到实验配置', 'success');
      this.app.reloadView();
    } catch (err) {
      toast(`应用失败：${err.message}`, 'error');
    }
  }

  /* ================================================================== */
  /* 配置方案                                                            */
  /* ================================================================== */

  renderPresetList() {
    const container = this.els.presets;
    if (!container) return;
    const list = loadPresets();
    if (!list.length) {
      container.innerHTML = '<div class="empty small">还没有保存的配置方案</div>';
      return;
    }
    container.innerHTML = list
      .map(
        (p) => `<div class="preset-item" data-preset-name="${esc(p.name)}">
          <div class="preset-main">
            <span class="preset-name">${esc(p.name)}</span>
            <span class="muted small">${esc((p.savedAt || '').slice(0, 16).replace('T', ' '))}</span>
          </div>
          <div class="preset-actions">
            <button class="btn btn-xs" data-preset-action="load">载入</button>
            <button class="btn btn-xs btn-ghost danger-text" data-preset-action="delete">删除</button>
          </div>
        </div>`
      )
      .join('');
    container.onclick = (ev) => {
      const item = ev.target.closest('[data-preset-name]');
      if (!item) return;
      const name = item.dataset.presetName;
      const action = ev.target.closest('[data-preset-action]')?.dataset.presetAction;
      if (action === 'load') this.loadPresetByName(name);
      else if (action === 'delete') {
        deletePreset(name);
        this.renderPresetList();
        toast('配置方案已删除', 'success');
      }
    };
  }

  savePresetDialog() {
    const wrap = document.createElement('div');
    wrap.innerHTML = `<div class="form-stack">
      <label class="field"><span>方案名称</span><input class="input" id="preset-name-input" maxlength="40" placeholder="例如：激进 A vs 稳健 B"></label>
      <p class="muted small">保存当前 A/B 策略、参数、场地、规则与种子等全部配置（浏览器 localStorage）。</p>
    </div>`;
    modal({
      title: '保存实验配置',
      body: wrap,
      width: 460,
      actions: [
        { label: '取消', kind: 'ghost' },
        {
          label: '保存',
          kind: 'primary',
          onClick: () => {
            const input = wrap.querySelector('#preset-name-input');
            const name = (input?.value || '').trim();
            if (!name) {
              toast('请填写方案名称', 'warn');
              input?.focus();
              return false;
            }
            savePreset(name, state.lab);
            this.renderPresetList();
            toast(`配置方案「${name}」已保存`, 'success');
            return true;
          },
        },
      ],
    });
  }

  loadPresetByName(name) {
    const item = loadPresets().find((p) => p.name === name);
    if (!item) return;
    state.lab = normalizeLabConfig(item.config, state.meta);
    saveLabConfig(state.lab);
    toast(`已载入配置方案「${name}」`, 'success');
    this.app.reloadView();
  }

  importFile(ev) {
    const file = ev.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const data = JSON.parse(String(reader.result));
        if (!data || typeof data !== 'object') throw new Error('文件内容不是对象');
        const normalized =
          data.agents || data.arenaId !== undefined || data.arena_id !== undefined
            ? normalizeLabConfig(data, state.meta)
            : null;
        if (!normalized) throw new Error('无法识别的配置文件格式');
        state.lab = normalized;
        saveLabConfig(state.lab);
        toast('配置已导入', 'success');
        this.app.reloadView();
      } catch (err) {
        toast(`导入失败：${err.message}`, 'error');
      }
      ev.target.value = '';
    };
    reader.onerror = () => toast('文件读取失败', 'error');
    reader.readAsText(file, 'utf-8');
  }

  /* ================================================================== */
  /* 开战                                                                */
  /* ================================================================== */

  startBattle() {
    const lab = state.lab;
    const arenaValid = (state.meta?.arenas || []).some((a) => a.id === lab.arenaId) || lab.arenaDraft;
    if (!arenaValid) {
      toast('请选择有效场地', 'warn');
      return;
    }
    for (const [i, agent] of lab.agents.entries()) {
      if (!strategyById(agent.strategyId)) {
        toast(`第 ${i + 1} 个 agent 策略无效`, 'error');
        return;
      }
    }
    saveLabConfig(lab);
    state.pendingStart = true;
    this.app.go('match');
    toast('已按实验配置创建对局', 'success');
  }

  toTournament() {
    const lab = state.lab;
    const cfg = state.tournament || {
      strategyIds: [lab.agents[0].strategyId, lab.agents[1].strategyId],
      params: {},
      seedsPerPair: 4,
      arenaIds: [lab.arenaId],
      sensor: lab.agents[0].sensor,
      rules: lab.rules,
      maxWorkers: 0,
      saveReplays: false,
      seedBase: lab.seed,
    };
    cfg.strategyIds = Array.from(new Set([...(cfg.strategyIds || []), lab.agents[0].strategyId, lab.agents[1].strategyId]));
    cfg.params = cfg.params || {};
    cfg.params[lab.agents[0].strategyId] = lab.agents[0].params;
    cfg.params[lab.agents[1].strategyId] = lab.agents[1].params;
    cfg.arenaIds = Array.from(new Set([...(cfg.arenaIds || []), lab.arenaId]));
    saveTournamentConfig(cfg);
    this.app.go('tournament');
    toast('已将 A/B 策略加入锦标赛配置', 'success');
  }
}

/* ------------------------------------------------------------------ */
/* 辅助                                                                */
/* ------------------------------------------------------------------ */

function resolvePreset(kind, lab) {
  if (kind === 'rules' && lab.rulesObject) return lab.rulesObject;
  if (kind === 'spawns' && lab.spawnObject) return lab.spawnObject;
  const list = presetList(kind);
  const key = kind === 'rules' ? lab.rules : lab.spawn;
  const found = list.find((p) => p.id === key) || list[0] || null;
  return presetProfile(found);
}

function robotOptions(robots, agent) {
  const custom = agent.robotObject
    ? `<option value="${ADVANCED_KEY}" selected>高级自定义（${esc(agent.robotObject.id || '对象')}）</option>`
    : '';
  return custom + (robots || []).map((p) => `<option value="${esc(p.id)}" ${!agent.robotObject && p.id === agent.robot ? 'selected' : ''}>${esc(p.name || p.id)}</option>`).join('');
}

function sensorOptions(sensors, agent) {
  const custom = agent.sensorObject
    ? `<option value="${ADVANCED_KEY}" selected>高级自定义（${esc(agent.sensorObject.id || '对象')}）</option>`
    : '';
  return custom + (sensors || []).map((p) => `<option value="${esc(p.id)}" ${!agent.sensorObject && p.id === agent.sensor ? 'selected' : ''}>${esc(p.name || p.id)}</option>`).join('');
}

function ruleOptions(rulesList, lab) {
  const custom = lab.rulesObject ? `<option value="${ADVANCED_KEY}" selected>高级自定义（JSON）</option>` : '';
  return custom + presetOptions(rulesList, lab.rules);
}

function spawnOptions(spawns, lab) {
  const custom = lab.spawnObject ? `<option value="${ADVANCED_KEY}" selected>高级自定义（JSON）</option>` : '';
  return custom + presetOptions(spawns, lab.spawn);
}

function spawnModeText(mode) {
  return { symmetric: '对称出生', random: '随机出生', fixed: '固定出生点', near_edge: '贴边出生' }[mode] || mode || '—';
}

export default LabView;

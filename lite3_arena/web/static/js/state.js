/**
 * 全局状态：后端元数据、实验配置（localStorage 持久化）、当前会话/回放。
 * 所有视图共享同一个 state 对象；修改通过 setLabConfig 等函数以便持久化。
 */

const LS_LAB = 'lite3arena.lab.v1';
const LS_PRESETS = 'lite3arena.lab.presets.v1';
const LS_TOURN = 'lite3arena.tournament.v1';
const LS_LAST = 'lite3arena.last.v1';

export const state = {
  /** boot | real | mock */
  mode: 'boot',
  modeReason: '',
  meta: null,
  version: '—',
  lab: null,
  tournament: null,
  session: null,
  lastRoute: 'match',
  listeners: new Map(),
};

/* ------------------------------------------------------------------ */
/* 极简事件总线                                                         */
/* ------------------------------------------------------------------ */

export function on(event, fn) {
  if (!state.listeners.has(event)) state.listeners.set(event, new Set());
  state.listeners.get(event).add(fn);
  return () => state.listeners.get(event)?.delete(fn);
}

export function emit(event, payload) {
  const set = state.listeners.get(event);
  if (!set) return;
  for (const fn of Array.from(set)) {
    try {
      fn(payload);
    } catch (err) {
      console.warn('[lite3-arena] 事件处理异常', event, err);
    }
  }
}

/* ------------------------------------------------------------------ */
/* 安全 localStorage                                                   */
/* ------------------------------------------------------------------ */

export function lsGet(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw);
  } catch (err) {
    console.warn('[lite3-arena] localStorage 读取失败', key, err);
    return fallback;
  }
}

export function lsSet(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch (err) {
    console.warn('[lite3-arena] localStorage 写入失败', key, err);
    return false;
  }
}

export function lsRemove(key) {
  try {
    localStorage.removeItem(key);
  } catch (err) {
    console.warn('[lite3-arena] localStorage 删除失败', key, err);
  }
}

/* ------------------------------------------------------------------ */
/* 元数据查询辅助                                                       */
/* ------------------------------------------------------------------ */

export function strategyById(id) {
  return (state.meta?.strategies || []).find((s) => s.id === id) || null;
}

export function arenaById(id) {
  return (state.meta?.arenas || []).find((a) => a.id === id) || null;
}

export function presetList(kind) {
  const presets = state.meta?.presets || {};
  return presets[kind] || [];
}

export function presetById(kind, id) {
  const list = presetList(kind);
  return list.find((p) => p && (p.id === id || p.name === id)) || list[0] || null;
}

export function backendInfo() {
  const b = state.meta?.backends || {};
  return {
    planar: b.planar !== false,
    mujoco: Boolean(b.mujoco),
    mujocoError: b.mujoco_error || '',
  };
}

export function strategyName(id) {
  const s = strategyById(id);
  return s ? s.name || s.id : id || '—';
}

export function strategyParamsDefaults(id) {
  const s = strategyById(id);
  const out = {};
  for (const p of s?.params || []) out[p.key] = p.default;
  return out;
}

/** 按当前策略 schema 过滤参数值（防止本地旧配置/导入 JSON 携带未知参数被后端拒绝）。 */
export function knownStrategyParams(id, raw) {
  const s = strategyById(id);
  const out = {};
  for (const p of s?.params || []) {
    const value = raw && raw[p.key] !== undefined ? raw[p.key] : p.default;
    out[p.key] = value;
  }
  return out;
}

export function isHumanStrategy(id) {
  const s = strategyById(id);
  return id === 'human' || s?.kind === 'external' || (s?.tags || []).includes('human');
}

/* ------------------------------------------------------------------ */
/* 实验配置（策略实验室 ↔ 对战视图共享）                                 */
/* ------------------------------------------------------------------ */

export function defaultLabConfig(meta) {
  const strategies = (meta?.strategies || []).filter((s) => !isHumanStrategy(s.id));
  const arenas = meta?.arenas || [];
  const preferred = ['hold_center', 'keep_distance'];
  const pick = (i) => {
    const wanted = strategies.find((s) => s.id === preferred[i]);
    return wanted?.id || strategies[i]?.id || strategies[0]?.id || 'hold_center';
  };
  const agents = [
    {
      strategyId: pick(0),
      params: {},
      robot: (meta?.presets?.robots?.[0]?.id) || 'lite3_factory',
      sensor: 'realistic',
      displayName: 'A 队 · 蓝',
    },
    {
      strategyId: pick(1),
      params: {},
      robot: (meta?.presets?.robots?.[0]?.id) || 'lite3_factory',
      sensor: 'realistic',
      displayName: 'B 队 · 橙',
    },
  ];
  agents.forEach((a) => {
    a.params = strategyParamsDefaults(a.strategyId);
    a.robotObject = null;
    a.sensorObject = null;
  });
  return {
    arenaId: arenas[0]?.id || '',
    seed: 42,
    backend: 'planar',
    speed: 1,
    rules: 'official_corrected',
    spawn: 'symmetric',
    rulesObject: null,
    spawnObject: null,
    agents,
    arenaDraft: null,
    advanced: false,
  };
}

function normalizeAgent(agent, fallback) {
  const base = fallback || {};
  const strategyId = agent?.strategyId || base.strategyId || '';
  const defaults = strategyParamsDefaults(strategyId);
  return {
    strategyId,
    params: { ...defaults, ...(base.params || {}), ...(agent?.params || {}) },
    robot: agent?.robot || base.robot || 'lite3_factory',
    sensor: agent?.sensor || base.sensor || 'realistic',
    displayName: agent?.displayName || base.displayName || '',
    robotObject: agent?.robotObject && typeof agent.robotObject === 'object' ? agent.robotObject : null,
    sensorObject: agent?.sensorObject && typeof agent.sensorObject === 'object' ? agent.sensorObject : null,
  };
}

export function normalizeLabConfig(raw, meta) {
  const base = defaultLabConfig(meta || state.meta);
  if (!raw || typeof raw !== 'object') return base;
  const arenaIds = new Set((meta?.arenas || []).map((a) => a.id));
  let arenaId = raw.arenaId;
  if (arenaId && arenaIds.size && !arenaIds.has(arenaId)) arenaId = base.arenaId;
  const cfg = {
    ...base,
    ...raw,
    arenaId: arenaId || base.arenaId,
    seed: Number.isFinite(Number(raw.seed)) ? Number(raw.seed) : base.seed,
    backend: raw.backend === 'mujoco' ? 'mujoco' : 'planar',
    speed: clampSpeed(raw.speed),
    agents: [
      normalizeAgent(raw.agents?.[0], base.agents[0]),
      normalizeAgent(raw.agents?.[1], base.agents[1]),
    ],
    rulesObject: raw.rulesObject && typeof raw.rulesObject === 'object' ? raw.rulesObject : null,
    spawnObject: raw.spawnObject && typeof raw.spawnObject === 'object' ? raw.spawnObject : null,
    arenaDraft: raw.arenaDraft && Array.isArray(raw.arenaDraft.polygon) ? raw.arenaDraft : null,
    advanced: Boolean(raw.advanced),
  };
  if (cfg.backend === 'mujoco' && !backendInfo().mujoco) cfg.backend = 'planar';
  // 过滤旧版本/导入配置中已不存在的策略参数
  cfg.agents.forEach((agent, index) => {
    if (!strategyById(agent.strategyId)) {
      agent.strategyId = base.agents[index]?.strategyId || (meta?.strategies?.find((s) => !isHumanStrategy(s.id))?.id ?? agent.strategyId);
      agent.params = strategyParamsDefaults(agent.strategyId);
    }
    agent.params = knownStrategyParams(agent.strategyId, agent.params);
  });
  return cfg;
}

export function clampSpeed(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return 1;
  return Math.min(8, Math.max(0.25, n));
}

export function loadLabConfig(meta) {
  const raw = lsGet(LS_LAB, null);
  return normalizeLabConfig(raw, meta);
}

export function saveLabConfig(cfg) {
  state.lab = cfg;
  lsSet(LS_LAB, cfg);
}

/* ---------------- 配置方案（保存/加载/导入导出） ---------------- */

export function loadPresets() {
  const list = lsGet(LS_PRESETS, []);
  return Array.isArray(list) ? list : [];
}

export function savePreset(name, cfg) {
  const list = loadPresets();
  const item = { name, savedAt: new Date().toISOString(), config: cfg };
  const idx = list.findIndex((p) => p.name === name);
  if (idx >= 0) list[idx] = item;
  else list.unshift(item);
  lsSet(LS_PRESETS, list.slice(0, 30));
  return item;
}

export function deletePreset(name) {
  const list = loadPresets().filter((p) => p.name !== name);
  lsSet(LS_PRESETS, list);
  return list;
}

/* ---------------- localStorage 记住上次会话/回放 ---------------- */

export function rememberLast(key, value) {
  const last = lsGet(LS_LAST, {});
  last[key] = value;
  lsSet(LS_LAST, last);
}

export function recallLast(key, fallback = null) {
  const last = lsGet(LS_LAST, {});
  return last[key] ?? fallback;
}

/* ---------------- 锦标赛配置持久化 ---------------- */

export function loadTournamentConfig(meta) {
  const raw = lsGet(LS_TOURN, null);
  const strategies = (meta?.strategies || []).filter((s) => !isHumanStrategy(s.id));
  const arenas = meta?.arenas || [];
  const baseArenaIds = arenas.slice(0, 3).map((a) => a.id);
  const base = {
    strategyIds: strategies.slice(0, 4).map((s) => s.id),
    params: {},
    seedsPerPair: 4,
    arenaIds: baseArenaIds,
    arenaMode: 'rotate',
    sensor: 'realistic',
    rules: 'official_corrected',
    rulesRounds: null,
    rulesRoundSeconds: null,
    maxWorkers: 0,
    saveReplays: false,
    seedBase: 1000,
  };
  if (!raw || typeof raw !== 'object') return base;
  const validIds = new Set(strategies.map((s) => s.id));
  const arenaSet = new Set(arenas.map((a) => a.id));
  return {
    ...base,
    ...raw,
    strategyIds: Array.isArray(raw.strategyIds)
      ? raw.strategyIds.filter((id) => validIds.has(id))
      : base.strategyIds,
    params: raw.params && typeof raw.params === 'object' ? raw.params : {},
    arenaMode: raw.arenaMode === 'per_arena' ? 'per_arena' : 'rotate',
    rulesRounds: Number.isFinite(Number(raw.rulesRounds)) && raw.rulesRounds !== null
      ? Math.max(1, Math.min(20, Math.round(Number(raw.rulesRounds)))) : null,
    rulesRoundSeconds: Number.isFinite(Number(raw.rulesRoundSeconds)) && raw.rulesRoundSeconds !== null
      ? Math.max(1, Math.min(600, Number(raw.rulesRoundSeconds))) : null,
    seedsPerPair: Math.max(1, Math.min(100, Number(raw.seedsPerPair) || 4)),
    arenaIds: Array.isArray(raw.arenaIds) ? raw.arenaIds.filter((id) => arenaSet.has(id)) : base.arenaIds,
    seedBase: Number(raw.seedBase) || 1000,
  };
}

export function saveTournamentConfig(cfg) {
  state.tournament = cfg;
  lsSet(LS_TOURN, cfg);
}

/* ------------------------------------------------------------------ */
/* 2D / 3D 视图偏好 & URL 直达参数                                       */
/* ------------------------------------------------------------------ */

const LS_VIEW_MODE = 'lite3arena.viewMode.v1';

/**
 * 读取视图模式（'2d' | '3d'）。
 * 优先级：URL `?view3d=1/0` → hash `?3d` → localStorage → 默认 2d。
 * 支持验收直接打开：
 *   /?mock=1&view3d=1#match
 *   /?view3d=1&autostart=1#match
 *   /?view3d=1#replay
 */
export function readViewMode() {
  try {
    const params = new URLSearchParams(location.search);
    const v = (params.get('view3d') || '').toLowerCase();
    if (v === '1' || v === 'true' || v === 'on' || v === '3d') return '3d';
    if (v === '0' || v === 'false' || v === 'off' || v === '2d') return '2d';
    const hash = location.hash || '';
    if (/[?&]3d(?:=1)?(?:&|$)/.test(hash)) return '3d';
    if (/[?&]2d(?:=1)?(?:&|$)/.test(hash)) return '2d';
    const saved = localStorage.getItem(LS_VIEW_MODE);
    if (saved === '2d' || saved === '3d') return saved;
  } catch (err) {
    console.warn('[lite3-arena] 读取 2D/3D 偏好失败', err);
  }
  return '2d';
}

export function saveViewMode(mode) {
  try {
    localStorage.setItem(LS_VIEW_MODE, mode === '3d' ? '3d' : '2d');
  } catch (err) {
    console.warn('[lite3-arena] 保存 2D/3D 偏好失败', err);
  }
}

/** 真实后端 + `?autostart=1`：无会话时自动创建并开始一场对局（headless 截图用）。 */
export function wantsAutostart() {
  try {
    const params = new URLSearchParams(location.search);
    const v = (params.get('autostart') || '').toLowerCase();
    return v === '1' || v === 'true' || v === 'on';
  } catch (err) {
    return false;
  }
}

/** 当前会话/快照是否携带 MuJoCo 关节数据（3D 徽标用）。 */
export function dogsHaveJoints(dogs) {
  return Array.isArray(dogs) && dogs.some((d) => d && Array.isArray(d.jointPos) && d.jointPos.length === 12);
}

/* ------------------------------------------------------------------ */
/* 创建会话 body（严格符合 DESIGN §10.3）                               */
/* ------------------------------------------------------------------ */

/** 预设项 → 具体档案对象（兼容真实后端 {id,name,description,data} 与 mock 扁平结构）。 */
export function presetProfile(preset) {
  if (!preset) return null;
  if (preset.data && typeof preset.data === 'object') return { ...preset.data };
  const { id, name, description, data, ...rest } = preset;
  void data;
  if (Object.keys(rest).length > 0) return rest;
  return id ? id : null;
}

function rulesObject(meta, rulesId) {
  const list = presetList('rules');
  const found = list.find((p) => p && (p.id === rulesId || p.name === rulesId));
  if (found) return presetProfile(found) || rulesId || 'official_corrected';
  return rulesId || 'official_corrected';
}

function spawnObject(meta, spawnId) {
  const list = presetList('spawns');
  const found = list.find((p) => p && (p.id === spawnId || p.name === spawnId));
  if (found) return presetProfile(found) || spawnId || 'symmetric';
  return spawnId || 'symmetric';
}

export function resolveArenaSpec(cfg) {
  if (cfg?.arenaDraft) return cfg.arenaDraft;
  const arena = arenaById(cfg?.arenaId);
  if (arena) return { arena_id: arena.id };
  return { arena_id: cfg?.arenaId || '' };
}

export function buildSessionBody(cfg, opts = {}) {
  const meta = state.meta;
  const agents = (cfg.agents || []).map((agent, i) => {
    const strat = strategyById(agent.strategyId);
    return {
      strategy: {
        id: agent.strategyId,
        params: knownStrategyParams(agent.strategyId, agent.params),
        display_name: strat?.name || agent.strategyId,
      },
      robot: agent.robotObject || agent.robot || 'lite3_factory',
      sensor: agent.sensorObject || agent.sensor || 'realistic',
      display_name: agent.displayName || `${i === 0 ? 'A' : 'B'} 队`,
    };
  });
  return {
    arena: resolveArenaSpec(cfg),
    agents,
    rules:
      opts.rulesObject !== undefined
        ? opts.rulesObject
        : cfg.rulesObject || rulesObject(meta, cfg.rules),
    spawn:
      opts.spawnObject !== undefined
        ? opts.spawnObject
        : cfg.spawnObject || spawnObject(meta, cfg.spawn),
    seed: Number(cfg.seed) || 0,
    backend: cfg.backend === 'mujoco' && backendInfo().mujoco ? 'mujoco' : 'planar',
    speed: clampSpeed(cfg.speed),
  };
}

/** 从后端 config（MatchConfig）反推 UI 展示信息（对战 HUD 用）。 */
export function sessionDisplayInfo(config) {
  const agents = config?.agents || [];
  const rules = config?.rules || {};
  const arena = config?.arena || {};
  const info = {
    arenaName: arena.name || arena.id || '未知场地',
    arena,
    rules,
    backend: config?.backend || 'planar',
    seed: config?.seed ?? 0,
    agents: agents.map((a, i) => {
      const stratId = a?.strategy?.id || a?.strategy || '';
      const meta = strategyById(stratId);
      return {
        name: a?.display_name || (i === 0 ? 'A 队' : 'B 队'),
        strategyId: stratId,
        strategyName: meta?.name || stratId || '—',
        robot: typeof a?.robot === 'object' ? a.robot?.name || a.robot?.id : a.robot,
        sensor: typeof a?.sensor === 'object' ? a.sensor : a?.sensor,
        fovDeg: typeof a?.sensor === 'object' ? a.sensor?.fov_deg : undefined,
        rangeM: typeof a?.sensor === 'object' ? a.sensor?.range_m : undefined,
        human: isHumanStrategy(stratId),
        color: i === 0 ? 'a' : 'b',
      };
    }),
  };
  return info;
}

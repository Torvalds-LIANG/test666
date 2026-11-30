/**
 * 后端访问层：统一封装 fetch / SSE / MockBackend。
 *
 * - 启动时探测 `/api/meta`：成功 → 真实后端；失败或 `?mock=1` → Mock 演示模式。
 * - 所有返回数据都经过 normalize（容忍字段缺失，向后兼容）。
 * - SSE 断线自动重连，并重新拉取 `/state`。
 */

import { state, emit } from './state.js';
import { MockBackend } from './mock.js';
import { num } from './geometry.js';
import { eventTypeLabel } from './ui.js';

let mockBackend = null;

export function isMock() {
  return state.mode === 'mock';
}

export function mockInstance() {
  return mockBackend;
}

export function setMode(mode, reason = '') {
  state.mode = mode;
  state.modeReason = reason;
  emit('mode', { mode, reason });
}

/* ------------------------------------------------------------------ */
/* fetch 封装                                                          */
/* ------------------------------------------------------------------ */

async function request(url, options = {}) {
  const { timeout = 20000, body, method = 'GET', headers = {} } = options;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const res = await fetch(url, {
      method,
      headers: { 'Content-Type': 'application/json', ...headers },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: controller.signal,
    });
    const text = await res.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch {
        data = text;
      }
    }
    if (!res.ok) {
      const message = (data && data.error && data.error.message) || `请求失败（HTTP ${res.status}）`;
      const err = new Error(message);
      err.code = (data && data.error && data.error.code) || 'http_error';
      err.status = res.status;
      throw err;
    }
    return data;
  } catch (err) {
    if (err.name === 'AbortError') {
      const e = new Error(`请求超时：${url}`);
      e.code = 'timeout';
      throw e;
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

/* ------------------------------------------------------------------ */
/* 数据规范化（真实后端字段可能缺失/变体）                               */
/* ------------------------------------------------------------------ */

export function normEvent(raw) {
  if (!raw || typeof raw !== 'object') return null;
  return {
    t: num(raw.t),
    type: raw.type || 'event',
    dogs: Array.isArray(raw.dogs) ? raw.dogs.map((d) => num(d, -1)) : [],
    text: raw.text || eventTypeLabel(raw.type),
    data: raw.data && typeof raw.data === 'object' ? raw.data : {},
    pos: raw.pos || raw.data?.pos || null,
  };
}

function normDog(raw, index) {
  const pos = raw.pos || raw.p || [0, 0];
  const vel = raw.vel_body || raw.v || [0, 0];
  const jointRaw = raw.joint_pos || raw.joint || null;
  const baseRaw = raw.base && typeof raw.base === 'object' ? raw.base : null;
  const baseZRaw = raw.base_z != null ? raw.base_z : baseRaw ? baseRaw.z : null;
  const baseQuatRaw = raw.base_quat || (baseRaw && baseRaw.q) || null;
  return {
    id: raw.id ?? index,
    pos: [num(pos[0]), num(pos[1])],
    heading: num(raw.heading ?? raw.h),
    velBody: [num(vel[0]), num(vel[1])],
    yawRate: num(raw.yaw_rate ?? raw.w),
    mobilityOk: raw.mobility_ok !== false && raw.alive !== false,
    contact: Boolean(raw.contact),
    // MuJoCo 3D 可视化字段（planar 为 null）
    jointPos: Array.isArray(jointRaw) && jointRaw.length ? jointRaw.map((v) => num(v)) : null,
    baseZ: baseZRaw != null && Number.isFinite(Number(baseZRaw)) ? Number(baseZRaw) : null,
    baseQuat:
      Array.isArray(baseQuatRaw) && baseQuatRaw.length === 4 ? baseQuatRaw.map((v) => num(v)) : null,
  };
}

/** Snapshot（含 frame 兜底）→ 前端统一结构。 */
export function normSnapshot(raw) {
  if (!raw) return null;
  const snap = raw.snapshot || raw;
  const frame = snap.frame || null;
  let rawDogs = snap.dogs;
  if ((!rawDogs || !rawDogs.length) && Array.isArray(frame?.dogs)) rawDogs = frame.dogs;
  const dogs = (rawDogs || []).map(normDog);
  let believedRaw = snap.believed || frame?.believed || null;
  let believed = null;
  if (Array.isArray(believedRaw) && believedRaw.length) {
    believed = believedRaw.map((b) => (Array.isArray(b) && b.length >= 3 ? [num(b[0]), num(b[1]), num(b[2])] : null));
  }
  const eventsRaw = snap.events || frame?.events || [];
  const scores = Array.isArray(snap.scores) ? snap.scores.map((s) => num(s)) : [0, 0];
  return {
    t: num(snap.t ?? frame?.t),
    status: snap.status || 'running',
    roundIndex: num(snap.round_index ?? frame?.round_index),
    roundTimeLeft: num(snap.round_time_left),
    scores,
    dogs,
    believed,
    events: (eventsRaw || []).map(normEvent).filter(Boolean),
    result: snap.result || null,
    raw: snap,
  };
}

/** Replay → 前端统一结构。 */
export function normReplay(raw) {
  if (!raw || typeof raw !== 'object') throw new Error('回放数据为空');
  const framesRaw = Array.isArray(raw.frames) ? raw.frames : [];
  const frames = framesRaw.map((f, index) => {
    const dogs = (f.dogs || []).map(normDog);
    let believed = null;
    if (Array.isArray(f.believed) && f.believed.length) {
      believed = f.believed.map((b) => (Array.isArray(b) && b.length >= 3 ? [num(b[0]), num(b[1]), num(b[2])] : null));
    }
    return {
      t: num(f.t, index / Math.max(1, num(raw.fps, 30))),
      dogs,
      believed,
      events: (f.events || []).map(normEvent).filter(Boolean),
      roundIndex: num(f.round_index),
    };
  });
  return {
    __normalized: true,
    schemaVersion: raw.schema_version || '',
    config: raw.config || {},
    result: raw.result || null,
    frames,
    fps: Math.max(1, num(raw.fps, 30)),
    replayId: raw.replay_id || '',
    createdAt: raw.created_at || '',
    raw,
  };
}

/** 从 replay/result 中取回合结果（容错）。 */
export function extractRounds(result) {
  if (!result || !Array.isArray(result.rounds)) return [];
  return result.rounds.map((r, i) => ({
    index: r.index ?? i,
    outcome: r.outcome || '',
    winner: r.winner ?? null,
    points: Array.isArray(r.points) ? r.points.map((p) => num(p)) : [0, 0],
    duration: num(r.duration),
    reason: r.reason || '',
  }));
}

/* ------------------------------------------------------------------ */
/* 启动探测                                                            */
/* ------------------------------------------------------------------ */

export async function initBackend() {
  const forcedMock = new URLSearchParams(location.search).has('mock');
  if (forcedMock) {
    mockBackend = new MockBackend();
    setMode('mock', 'URL 指定 ?mock=1');
    state.meta = await mockBackend.meta();
    return state.meta;
  }
  try {
    const meta = await request('/api/meta', { timeout: 4000 });
    if (!meta || typeof meta !== 'object') throw new Error('meta 响应为空');
    state.meta = meta;
    setMode('real');
    return meta;
  } catch (err) {
    console.warn('[lite3-arena] 后端 /api/meta 不可用，切换到 Mock 演示模式：', err.message);
    mockBackend = new MockBackend();
    setMode('mock', err.message || '后端不可用');
    state.meta = await mockBackend.meta();
    return state.meta;
  }
}

/* ------------------------------------------------------------------ */
/* API                                                                 */
/* ------------------------------------------------------------------ */

export const api = {
  async meta() {
    if (isMock()) return mockBackend.meta();
    return request('/api/meta');
  },

  async listArenas() {
    if (isMock()) return mockBackend.listArenas();
    return request('/api/arenas');
  },

  async saveArena(body) {
    if (isMock()) return mockBackend.saveArena(body);
    return request('/api/arenas', { method: 'POST', body });
  },

  async deleteArena(id) {
    if (isMock()) return mockBackend.deleteArena(id);
    return request(`/api/arenas/${encodeURIComponent(id)}`, { method: 'DELETE' });
  },

  async createSession(body) {
    if (isMock()) return mockBackend.createSession(body);
    return request('/api/session', { method: 'POST', body });
  },

  async sessionInfo(id) {
    if (isMock()) return mockBackend.sessionInfo(id);
    return request(`/api/session/${encodeURIComponent(id)}`);
  },

  async sessionState(id) {
    if (isMock()) return mockBackend.sessionState(id);
    return request(`/api/session/${encodeURIComponent(id)}/state`);
  },

  async control(id, action, value) {
    if (isMock()) return mockBackend.controlSession(id, action, value);
    const body = { action };
    if (value !== undefined) body.value = value;
    return request(`/api/session/${encodeURIComponent(id)}/control`, { method: 'POST', body });
  },

  async humanInput(id, vals) {
    if (isMock()) return mockBackend.humanInput(id, vals);
    return request(`/api/session/${encodeURIComponent(id)}/input`, { method: 'POST', body: vals });
  },

  async getReplay(id) {
    if (isMock()) return mockBackend.sessionReplay(id);
    return request(`/api/session/${encodeURIComponent(id)}/replay`);
  },

  async getResult(id) {
    if (isMock()) return mockBackend.sessionResult(id);
    return request(`/api/session/${encodeURIComponent(id)}/result`);
  },

  async exportSession(id, format) {
    if (isMock()) return mockBackend.exportSession(id, format);
    return request(`/api/session/${encodeURIComponent(id)}/export`, { method: 'POST', body: { format } });
  },

  async loadReplayById(replayId) {
    if (isMock()) return mockBackend.loadReplay(replayId);
    // 契约：GET /replays/<replay_id>.json（静态文件）
    return request(`/replays/${encodeURIComponent(replayId)}.json`);
  },

  async listReplays() {
    if (isMock()) return mockBackend.meta().replays;
    return request('/api/meta').then((m) => m.replays || []);
  },

  async createTournament(body) {
    if (isMock()) return mockBackend.createTournament(body);
    return request('/api/tournament', { method: 'POST', body });
  },

  async tournamentStatus(id) {
    if (isMock()) return mockBackend.tournamentStatus(id);
    return request(`/api/tournament/${encodeURIComponent(id)}`);
  },

  async tournamentHistory(limit = 20) {
    if (isMock()) return { tasks: [] };
    return request(`/api/tournament/history?limit=${encodeURIComponent(limit)}`);
  },

  async cancelTournament(id) {
    if (isMock()) return mockBackend.cancelTournament(id);
    return request(`/api/tournament/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: {} });
  },

  tournamentReportUrl(id) {
    return `/api/tournament/${encodeURIComponent(id)}/report`;
  },

  tournamentExportUrl(id, format) {
    return `/api/tournament/${encodeURIComponent(id)}/export?format=${encodeURIComponent(format)}`;
  },

  async createTraining(body) {
    if (isMock()) return mockBackend.createTraining(body);
    return request('/api/training', { method: 'POST', body });
  },

  async trainingStatus(id) {
    if (isMock()) return mockBackend.trainingStatus(id);
    return request(`/api/training/${encodeURIComponent(id)}`);
  },

  async cancelTraining(id) {
    if (isMock()) return mockBackend.cancelTraining(id);
    return request(`/api/training/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: {} });
  },

  trainingReportUrl(id) {
    return `/api/training/${encodeURIComponent(id)}/report`;
  },

  trainingExportUrl(id, format) {
    return `/api/training/${encodeURIComponent(id)}/export?format=${encodeURIComponent(format)}`;
  },

  async createBugfind(body) {
    if (isMock()) return mockBackend.createBugfind(body);
    return request('/api/bugfind', { method: 'POST', body });
  },

  async bugfindStatus(id) {
    if (isMock()) return mockBackend.bugfindStatus(id);
    return request(`/api/bugfind/${encodeURIComponent(id)}`);
  },

  bugfindReportUrl(id) {
    return `/api/bugfind/${encodeURIComponent(id)}/report`;
  },
};

/* ------------------------------------------------------------------ */
/* SSE / Mock 流                                                       */
/* ------------------------------------------------------------------ */

function safeParse(text) {
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch (err) {
    console.warn('[lite3-arena] SSE 数据解析失败', err);
    return null;
  }
}

/**
 * 打开会话流。
 * @param {string} sessionId
 * @param {{onHello?:Function,onSnapshot?:Function,onRoundEnd?:Function,onMatchEnd?:Function,
 *          onError?:Function,onStatus?:Function,onResync?:Function}} handlers
 * @returns {{close:Function}}
 */
export function openStream(sessionId, handlers) {
  const cb = handlers || {};
  if (isMock()) {
    const dispose = mockBackend.streamSession(sessionId, {
      onHello: (data) => cb.onHello?.(data),
      onSnapshot: (snap) => cb.onSnapshot?.(normSnapshot(snap)),
      onRoundEnd: (data) => cb.onRoundEnd?.(data),
      onMatchEnd: (data) => cb.onMatchEnd?.(data),
      onStatus: (status) => cb.onStatus?.(status),
    });
    return { close: () => dispose() };
  }

  let es = null;
  let closed = false;
  let retry = 0;
  let retryTimer = null;
  let opened = false;

  const connect = () => {
    if (closed) return;
    cb.onStatus?.(opened ? 'reconnecting' : 'connecting');
    try {
      es = new EventSource(`/api/session/${encodeURIComponent(sessionId)}/stream`);
    } catch (err) {
      console.warn('[lite3-arena] 无法创建 EventSource', err);
      cb.onStatus?.('error');
      return;
    }
    es.addEventListener('open', () => {
      opened = true;
      retry = 0;
      cb.onStatus?.('open');
    });
    es.addEventListener('hello', (ev) => {
      const data = safeParse(ev.data);
      if (data) cb.onHello?.(data);
    });
    es.addEventListener('snapshot', (ev) => {
      const data = safeParse(ev.data);
      if (data) cb.onSnapshot?.(normSnapshot(data));
    });
    es.addEventListener('round_end', (ev) => {
      const data = safeParse(ev.data);
      if (data) cb.onRoundEnd?.(data);
    });
    es.addEventListener('match_end', (ev) => {
      const data = safeParse(ev.data);
      if (data) cb.onMatchEnd?.(data);
    });
    es.addEventListener('error', (ev) => {
      if (ev && typeof ev.data === 'string' && ev.data) {
        const data = safeParse(ev.data);
        if (data) cb.onError?.(data);
      }
    });
    es.onerror = () => {
      if (closed) return;
      try {
        es.close();
      } catch (err) {
        console.warn('[lite3-arena] EventSource 关闭异常', err);
      }
      retry += 1;
      cb.onStatus?.('reconnecting');
      const delay = Math.min(8000, 400 * 2 ** Math.min(retry, 5));
      retryTimer = setTimeout(async () => {
        if (closed) return;
        try {
          const st = await api.sessionState(sessionId);
          cb.onResync?.(st);
        } catch (err) {
          console.warn('[lite3-arena] 重连后状态同步失败', err.message);
        }
        connect();
      }, delay);
    };
  };

  connect();
  return {
    close() {
      closed = true;
      clearTimeout(retryTimer);
      try {
        es?.close();
      } catch (err) {
        console.warn('[lite3-arena] 关闭流异常', err);
      }
    },
  };
}

/** 一次性 JSON 下载（真实后端返回文件）。 */
export function downloadUrl(url, filename) {
  const a = document.createElement('a');
  a.href = url;
  if (filename) a.download = filename;
  a.rel = 'noopener';
  document.body.appendChild(a);
  a.click();
  a.remove();
}

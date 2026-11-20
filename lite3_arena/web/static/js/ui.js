/**
 * 通用 UI 工具：DOM 助手、Toast、Modal、图标、格式化、文件下载。
 * 无任何外部依赖。
 */

export function $(sel, root = document) {
  return root.querySelector(sel);
}

export function $$(sel, root = document) {
  return Array.from(root.querySelectorAll(sel));
}

export function esc(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function el(html) {
  const tpl = document.createElement('template');
  tpl.innerHTML = html.trim();
  return tpl.content.firstElementChild;
}

export function fmtNum(v, digits = 2, fallback = '—') {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return n.toFixed(digits);
}

export function fmtPct(v, digits = 0, fallback = '—') {
  const n = Number(v);
  if (!Number.isFinite(n)) return fallback;
  return `${(n * 100).toFixed(digits)}%`;
}

/** 秒 → mm:ss（或 mm:ss.d） */
export function fmtTime(sec, withTenths = false) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const rest = s - m * 60;
  if (withTenths) {
    const whole = Math.floor(rest);
    const tenth = Math.floor((rest - whole) * 10);
    return `${String(m).padStart(2, '0')}:${String(whole).padStart(2, '0')}.${tenth}`;
  }
  return `${String(m).padStart(2, '0')}:${String(Math.floor(rest)).padStart(2, '0')}`;
}

export function fmtClock(date = new Date()) {
  return date.toLocaleTimeString('zh-CN', { hour12: false });
}

export function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

export function debounce(fn, ms = 120) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

let uidCounter = 0;
export function uid(prefix = 'id') {
  uidCounter += 1;
  return `${prefix}_${Date.now().toString(36)}_${uidCounter}`;
}

export function downloadText(filename, text, mime = 'application/json;charset=utf-8') {
  const blob = new Blob([typeof text === 'string' ? text : JSON.stringify(text, null, 2)], {
    type: mime,
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => {
    URL.revokeObjectURL(url);
    a.remove();
  }, 500);
}

/* ------------------------------------------------------------------ */
/* Toast                                                               */
/* ------------------------------------------------------------------ */

const TOAST_ICONS = {
  info: 'i',
  success: '✓',
  warn: '!',
  error: '✕',
};

export function toast(message, type = 'info', ms = 3400) {
  const stack = document.getElementById('toast-stack');
  if (!stack) return;
  const node = document.createElement('div');
  node.className = `toast toast-${type}`;
  node.innerHTML = `<span class="toast-icon">${TOAST_ICONS[type] || 'i'}</span><span class="toast-msg">${esc(
    message
  )}</span>`;
  stack.appendChild(node);
  requestAnimationFrame(() => node.classList.add('show'));
  let removed = false;
  const remove = () => {
    if (removed) return;
    removed = true;
    node.classList.remove('show');
    setTimeout(() => node.remove(), 220);
  };
  const timer = setTimeout(remove, ms);
  node.addEventListener('click', () => {
    clearTimeout(timer);
    remove();
  });
}

/* ------------------------------------------------------------------ */
/* Modal                                                               */
/* ------------------------------------------------------------------ */

let modalSeq = 0;

/**
 * @param {{title:string, body:string|HTMLElement, actions?:{label:string,kind?:string,onClick?:Function}[],
 *          width?:number, onClose?:Function}} opts
 * @returns {{close:Function, root:HTMLElement}}
 */
export function modal(opts) {
  const root = document.getElementById('modal-root');
  if (!root) return { close() {}, root: null };
  modalSeq += 1;
  const overlay = document.createElement('div');
  overlay.className = 'modal-overlay';
  overlay.dataset.modalId = String(modalSeq);
  const actions = opts.actions || [{ label: '关闭', kind: 'ghost' }];
  overlay.innerHTML = `
    <div class="modal" role="dialog" aria-modal="true" style="max-width:${opts.width || 620}px">
      <div class="modal-head">
        <h3>${esc(opts.title || '')}</h3>
        <button class="btn btn-icon btn-ghost" data-modal-close aria-label="关闭">${icon('x', 14)}</button>
      </div>
      <div class="modal-body"></div>
      <div class="modal-foot">
        ${actions
          .map(
            (a, i) =>
              `<button class="btn ${a.kind === 'primary' ? 'btn-primary' : a.kind === 'danger' ? 'btn-danger' : 'btn-ghost'}" data-modal-action="${i}">${esc(a.label)}</button>`
          )
          .join('')}
      </div>
    </div>`;
  const body = overlay.querySelector('.modal-body');
  if (opts.body instanceof HTMLElement) body.appendChild(opts.body);
  else body.innerHTML = opts.body || '';
  root.appendChild(overlay);
  requestAnimationFrame(() => overlay.classList.add('show'));

  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    overlay.classList.remove('show');
    setTimeout(() => overlay.remove(), 180);
    if (typeof opts.onClose === 'function') opts.onClose();
  };
  overlay.addEventListener('click', (ev) => {
    if (ev.target === overlay) close();
  });
  overlay.querySelector('[data-modal-close]').addEventListener('click', close);
  actions.forEach((a, i) => {
    const btn = overlay.querySelector(`[data-modal-action="${i}"]`);
    if (!btn) return;
    btn.addEventListener('click', () => {
      if (typeof a.onClick === 'function') {
        const ret = a.onClick();
        if (ret === false) return;
      }
      close();
    });
  });
  return { close, root: overlay };
}

export function confirmDialog(title, message, okText = '确定') {
  return new Promise((resolve) => {
    let done = false;
    const finish = (v) => {
      if (done) return;
      done = true;
      resolve(v);
    };
    modal({
      title,
      width: 460,
      body: `<p class="modal-msg">${esc(message)}</p>`,
      actions: [
        { label: '取消', kind: 'ghost', onClick: () => finish(false) },
        { label: okText, kind: 'primary', onClick: () => finish(true) },
      ],
      onClose: () => finish(false),
    });
  });
}

/* ------------------------------------------------------------------ */
/* 内联 SVG 图标（无外部资源）                                          */
/* ------------------------------------------------------------------ */

const ICON_PATHS = {
  bolt: '<path d="M13 2 4.5 13.5H11l-1 8.5 8.5-11.5H12l1-8.5Z"/>',
  arena: '<path d="M3 5h18v14H3z" fill="none"/><path d="M3 19 12 5l9 14" fill="none"/><circle cx="12" cy="14" r="2.2"/>',
  flask: '<path d="M9 3h6M10 3v5.2L4.8 18a2 2 0 0 0 1.8 3h10.8a2 2 0 0 0 1.8-3L14 8.2V3" fill="none"/><path d="M7.4 14h9.2" fill="none"/>',
  trophy: '<path d="M7 4h10v4a5 5 0 0 1-10 0V4Z"/><path d="M7 5H4v2a3 3 0 0 0 3 3M17 5h3v2a3 3 0 0 1-3 3" fill="none"/><path d="M12 13v4M8.5 20h7M9.5 17h5v3h-5z" fill="none"/>',
  play: '<path d="M8 5.5v13l11-6.5-11-6.5Z"/>',
  pause: '<path d="M7 5h3.6v14H7zM13.4 5H17v14h-3.6z"/>',
  step: '<path d="M6 5.5v13l9-6.5-9-6.5Z"/><path d="M18 5v14" fill="none"/>',
  reset: '<path d="M4 12a8 8 0 1 0 2.4-5.7" fill="none"/><path d="M4 4v4.5h4.5" fill="none"/>',
  replay: '<path d="M4 12a8 8 0 1 0 2.4-5.7" fill="none"/><path d="M4 4v4.5h4.5" fill="none"/><path d="M10 8.5v7l6-3.5-6-3.5Z"/>',
  bug: '<path d="M12 6a3 3 0 0 1 3 3v6a3 3 0 0 1-6 0V9a3 3 0 0 1 3-3Z" fill="none"/><path d="M12 6V4M6.5 9 4 7.5M6.5 13H3.5M6.5 17 4 18.8M17.5 9 20 7.5M17.5 13h3M17.5 17 20 18.8" fill="none"/>',
  plus: '<path d="M12 5v14M5 12h14" fill="none"/>',
  trash: '<path d="M4.5 7h15M9 7V4.5h6V7M6.5 7l1 13h9l1-13" fill="none"/><path d="M10 11v5.5M14 11v5.5" fill="none"/>',
  download: '<path d="M12 4v11M7.5 11 12 15.5 16.5 11M5 19h14" fill="none"/>',
  upload: '<path d="M12 15.5V4M7.5 8 12 3.5 16.5 8M5 19h14" fill="none"/>',
  save: '<path d="M5 4h11l3 3v13H5z" fill="none"/><path d="M8 4v5h7V4M8 20v-6h8v6" fill="none"/>',
  x: '<path d="M6 6l12 12M18 6 6 18" fill="none"/>',
  check: '<path d="m4.5 12.5 5 5 10-11" fill="none"/>',
  warn: '<path d="M12 3 2.5 20h19L12 3Z" fill="none"/><path d="M12 9v5M12 17.2v.4" fill="none"/>',
  target: '<circle cx="12" cy="12" r="8" fill="none"/><circle cx="12" cy="12" r="3.2" fill="none"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4" fill="none"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Z" fill="none"/><path d="m3 13 9 5 9-5M3 17l9 5 9-5" fill="none"/>',
  eye: '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12Z" fill="none"/><circle cx="12" cy="12" r="2.6" fill="none"/>',
  keyboard: '<rect x="2.5" y="6" width="19" height="12" rx="2" fill="none"/><path d="M6 10h.5M9.5 10h.5M13 10h.5M16.5 10h.5M7 14h10" fill="none"/>',
  seed: '<path d="M12 21c4 0 7-3.6 7-8 0-5.4-7-10-7-10S5 7.6 5 13c0 4.4 3 8 7 8Z" fill="none"/><path d="M12 21V9" fill="none"/>',
  cpu: '<rect x="6" y="6" width="12" height="12" rx="1.5" fill="none"/><rect x="9.5" y="9.5" width="5" height="5" fill="none"/><path d="M12 2v4M12 18v4M2 12h4M18 12h4M5 2v2M19 2v2M5 20v2M19 20v2M2 5h2M2 19h2M20 5h2M20 19h2" fill="none"/>',
  grid: '<path d="M4 4h16v16H4z" fill="none"/><path d="M4 10h16M4 16h16M10 4v16M16 4v16" fill="none"/>',
  link: '<path d="M10 14a4 4 0 0 0 5.7 0l3-3a4 4 0 0 0-5.7-5.7l-1.2 1.2" fill="none"/><path d="M14 10a4 4 0 0 0-5.7 0l-3 3a4 4 0 0 0 5.7 5.7l1.2-1.2" fill="none"/>',
  flag: '<path d="M6 21V4M6 4h11l-2.5 4L17 12H6" fill="none"/>',
  chart: '<path d="M4 20V4M4 20h16" fill="none"/><path d="M8 16v-4M12 16V8M16 16v-7" fill="none"/>',
  pulse: '<path d="M3 12h4l2.5-6 4 12 2.5-6h5" fill="none"/>',
};

export function icon(name, size = 16) {
  const path = ICON_PATHS[name] || ICON_PATHS.bolt;
  return `<svg class="icon" width="${size}" height="${size}" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${path}</svg>`;
}

/** 分段控件 / 标签组 */
export function segmented(options, active, dataAttr = 'value') {
  return `<div class="segmented">${options
    .map(
      (o) =>
        `<button class="seg-btn${o.value === active ? ' active' : ''}" data-${dataAttr}="${esc(o.value)}">${esc(o.label)}</button>`
    )
    .join('')}</div>`;
}

/** HTML 事件委托 */
export function delegate(root, eventName, selector, handler) {
  const listener = (ev) => {
    const target = ev.target instanceof Element ? ev.target.closest(selector) : null;
    if (target && root.contains(target)) handler(ev, target);
  };
  root.addEventListener(eventName, listener);
  return () => root.removeEventListener(eventName, listener);
}

export function escapeAttr(value) {
  return esc(value).replace(/\n/g, ' ');
}

export function eventTypeLabel(type) {
  const map = {
    round_start: '回合开始',
    round_end: '回合结束',
    match_start: '比赛开始',
    match_end: '比赛结束',
    contact: '碰撞',
    out: '出界',
    both_out: '双方出界',
    mobility_failure: '移动失效',
    near_edge: '危险接近',
    timeout: '超时',
    strategy_error: '策略异常',
    round_reset: '回合重置',
  };
  return map[type] || type || '事件';
}

export function eventTypeClass(type) {
  if (type === 'contact') return 'danger';
  if (type === 'out' || type === 'both_out') return 'warning';
  if (type === 'near_edge') return 'caution';
  if (type === 'round_start' || type === 'round_end') return 'info';
  if (type === 'match_end' || type === 'match_start') return 'accent';
  if (type === 'strategy_error' || type === 'mobility_failure') return 'danger';
  return 'muted';
}

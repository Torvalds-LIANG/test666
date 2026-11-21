// cdp_screenshot.mjs —— 用 Chrome DevTools Protocol 给实时页面截图（Node 22+ 内置 WebSocket/fetch，无第三方依赖）
//
// 为什么不用 `msedge --headless --screenshot`：真实后端对局页面有常驻 SSE + requestAnimationFrame，
// 配合 `--virtual-time-budget` 时 Chromium 会因未决网络请求一直等下去（截图挂起）；而不用 budget 又会在
// 3D 资产加载前就截图。CDP 可以"先导航、等待固定时间、再截图"，并顺带抓取 console 错误。
//
// 用法：
//   node scripts/cdp_screenshot.mjs --url "http://127.0.0.1:8765/?view3d=1&autostart=1#match" \
//        --out results/_accept/images/accept_3d_real.png --wait 8000 [--window 1600x1000]
//
// 退出码 0 = 截图成功；输出 JSON 汇总（含 bytes / consoleErrors / exceptions）。

import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import net from 'node:net';

function parseArgs(argv) {
  const out = { url: '', out: '', wait: 7000, window: '1600x1000', edge: '', keepOpen: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--url') out.url = argv[++i];
    else if (a === '--out') out.out = argv[++i];
    else if (a === '--wait') out.wait = Number(argv[++i]);
    else if (a === '--window') out.window = argv[++i];
    else if (a === '--edge') out.edge = argv[++i];
    else if (a === '--keep-open') out.keepOpen = true;
  }
  return out;
}

const EDGE_DEFAULT = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';

function freePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.listen(0, '127.0.0.1', () => {
      const port = srv.address().port;
      srv.close(() => resolve(port));
    });
    srv.on('error', reject);
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function httpJson(url, timeoutMs = 5000, method = 'GET') {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(url, { method, signal: ctl.signal });
    const text = await r.text();
    return JSON.parse(text);
  } finally {
    clearTimeout(timer);
  }
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.events = [];
    ws.addEventListener('message', (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.id != null && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
      }
    });
  }
  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error(`CDP ${method} 超时`));
        }
      }, 15000);
    });
  }
  close() { try { this.ws.close(); } catch { /* ignore */ } }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (!args.url || !args.out) {
    console.error('用法: node scripts/cdp_screenshot.mjs --url <url> --out <png> [--wait ms] [--window WxH]');
    process.exit(2);
  }
  const edge = args.edge || (existsSync(EDGE_DEFAULT) ? EDGE_DEFAULT : 'msedge');
  const [w, h] = args.window.split('x').map(Number);
  const port = await freePort();
  const profile = mkdtempSync(path.join(tmpdir(), 'lite3cdn-'));
  const child = spawn(edge, [
    '--headless=new', '--disable-gpu', '--no-sandbox', '--disable-extensions',
    '--hide-scrollbars', '--mute-audio',
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    `--window-size=${w},${h}`, 'about:blank',
  ], { stdio: 'ignore' });
  let ws = null;
  const consoleErrors = [];
  const exceptions = [];
  try {
    // 等待 DevTools 端口就绪
    let version = null;
    for (let i = 0; i < 120; i++) {
      try {
        version = await httpJson(`http://127.0.0.1:${port}/json/version`, 1500);
        if (version && version.webSocketDebuggerUrl) break;
      } catch { /* retry */ }
      await sleep(100);
    }
    if (!version || !version.webSocketDebuggerUrl) throw new Error('DevTools 端口未就绪');

    // 取一个 page target
    let targets = [];
    for (let i = 0; i < 40; i++) {
      targets = await httpJson(`http://127.0.0.1:${port}/json/list`, 1500).catch(() => []);
      if (Array.isArray(targets) && targets.some((t) => t.type === 'page')) break;
      await sleep(100);
    }
    const page = (targets || []).find((t) => t.type === 'page');
    if (!page) throw new Error('找不到 page target');

    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', () => reject(new Error('CDP WebSocket 连接失败')), { once: true });
      setTimeout(() => reject(new Error('CDP WebSocket 连接超时')), 8000);
    });
    const cdp = new Cdp(ws);
    cdp.ws.addEventListener('message', (ev) => {
      let msg;
      try { msg = JSON.parse(ev.data); } catch { return; }
      if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
        const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        consoleErrors.push(text.slice(0, 300));
      } else if (msg.method === 'Runtime.exceptionThrown') {
        const d = msg.params?.exceptionDetails;
        exceptions.push((d?.exception?.description || d?.text || 'exception').slice(0, 300));
      }
    });

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: w, height: h, deviceScaleFactor: 1, mobile: false,
    });
    await cdp.send('Page.navigate', { url: args.url });
    await sleep(args.wait);
    const shot = await cdp.send('Page.captureScreenshot', { format: 'png', fromSurface: true });
    mkdirSync(path.dirname(path.resolve(args.out)), { recursive: true });
    const png = Buffer.from(shot.data, 'base64');
    writeFileSync(args.out, png);
    const summary = {
      ok: png.length > 8000,
      out: path.resolve(args.out),
      bytes: png.length,
      url: args.url,
      consoleErrors,
      exceptions,
      browser: version?.Browser || '',
    };
    console.log(JSON.stringify(summary, null, 2));
    process.exitCode = summary.ok ? 0 : 1;
  } catch (err) {
    console.error(JSON.stringify({ ok: false, error: String(err), consoleErrors, exceptions }));
    process.exitCode = 1;
  } finally {
    try { ws?.close(); } catch { /* ignore */ }
    if (!args.keepOpen) {
      child.kill('SIGKILL');
      await sleep(200);
      try { rmSync(profile, { recursive: true, force: true }); } catch { /* ignore */ }
    }
  }
}

main();

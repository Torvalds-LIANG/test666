"""回放序列化与导出（DESIGN §8、§11.5.4）。

- 回放 JSON：``schema = "lite3arena.replay.v1"``，含完整 ``config`` / ``result`` /
  ``frames``，默认目录 ``results/replays/``；
- :func:`save_replay` 支持普通 ``.json`` 与 ``.json.gz``；
- :func:`export_replay_html` 生成**自包含** HTML（内嵌帧数据 + 内联 Canvas 渲染器，
  双击即可离线播放，无任何外部请求）；
- :func:`export_replay_gif` 用 Pillow 逐帧绘制 GIF（不依赖 ffmpeg）。

回放渲染与 Web 前端各写一份轻量实现（本项目 CORE 不依赖前端代码）；
两者读取同一份 :class:`~lite3_arena.core.types.Replay` 数据，视觉约定一致
（深色背景、A 蓝 B 红、胶囊体 + 朝向线）。
"""
from __future__ import annotations

import gzip
import json
import math
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lite3_arena import RESULTS_DIR
from lite3_arena.core.types import (
    SCHEMA_REPLAY,
    FrameRecord,
    MatchConfig,
    MatchResult,
    Replay,
)

__all__ = [
    "ReplayRecorder",
    "replay_dir",
    "save_replay",
    "save_replay_auto",
    "load_replay",
    "export_replay_html",
    "export_replay_gif",
]

#: GIF 最多渲染帧数（防止 45 s×3 回合回放生成超大文件）。
MAX_GIF_FRAMES = 600
#: GIF 与 HTML 中狗体颜色的 RGB（A 蓝 / B 红）。
DOG_COLORS = ((77, 163, 255), (255, 107, 107))


# ---------------------------------------------------------------------------
# 目录与 JSON 存取
# ---------------------------------------------------------------------------


def replay_dir() -> Path:
    """回放默认目录 ``results/replays/``（不存在时创建）。"""
    path = RESULTS_DIR / "replays"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _json_dumps(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _safe_name(text: str, fallback: str = "replay") -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in text)
    return cleaned.strip("_") or fallback


def save_replay(replay: Replay, path: str | Path | None = None) -> Path:
    """保存回放到 JSON（``.json`` 或 ``.json.gz``）；``path=None`` 时自动命名。"""
    if path is None:
        return save_replay_auto(replay)
    target = Path(path)
    if target.suffix == "":
        target = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = _json_dumps(replay.to_dict())
    if target.suffix.lower() == ".gz":
        with gzip.open(target, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        target.write_text(text, encoding="utf-8")
    return target


def save_replay_auto(replay: Replay) -> Path:
    """自动命名保存：``results/replays/<timestamp>_<id>.json``，返回最终路径。"""
    stamp = _timestamp()
    raw_id = replay.replay_id or f"seed{int(replay.config.seed)}"
    replay_id = f"{stamp}_{_safe_name(raw_id, 'replay')}"
    payload = replace(
        replay,
        replay_id=replay_id,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return save_replay(payload, replay_dir() / f"{replay_id}.json")


def load_replay(path: str | Path) -> Replay:
    """读取回放 JSON/JSON.GZ；结构与 :class:`Replay` 一致。"""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"回放文件不存在: {source}")
    if source.suffix.lower() == ".gz":
        with gzip.open(source, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(source.read_text(encoding="utf-8"))
    replay = Replay.from_dict(data)
    if not replay.schema_version:
        replay.schema_version = SCHEMA_REPLAY
    return replay


# ---------------------------------------------------------------------------
# 录制器（引擎之外也可用；引擎内部直接维护 frames）
# ---------------------------------------------------------------------------


class ReplayRecorder:
    """简单的帧录制器（供 CLI/额外工具复用；MatchEngine 内部自带录制逻辑）。"""

    def __init__(self, config: MatchConfig) -> None:
        self.config = config
        self._frames: list[FrameRecord] = []

    def add_frame(self, frame: FrameRecord) -> None:
        """追加一帧（不做去重/排序，调用方负责按时间顺序）。"""
        self._frames.append(frame)

    @property
    def frames(self) -> tuple[FrameRecord, ...]:
        return tuple(self._frames)

    def clear(self) -> None:
        self._frames.clear()

    def build_replay(self, result: MatchResult | dict[str, Any],
                     replay_id: str = "") -> Replay:
        """构造 :class:`Replay`（``result`` 可为 MatchResult 或已 to_dict 的结果）。"""
        result_dict = result.to_dict() if isinstance(result, MatchResult) else dict(result)
        return Replay(
            schema_version=SCHEMA_REPLAY,
            config=self.config,
            result=result_dict,
            frames=tuple(self._frames),
            fps=float(self.config.viz_hz),
            created_at="",
            replay_id=replay_id,
        )


# ---------------------------------------------------------------------------
# 公共几何辅助
# ---------------------------------------------------------------------------


def _arena_points(replay: Replay) -> list[tuple[float, float]]:
    return [(float(p[0]), float(p[1])) for p in replay.config.arena.polygon]


def _arena_bounds(replay: Replay) -> tuple[float, float, float, float]:
    pts = _arena_points(replay)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def _dog_frame_data(frame: FrameRecord) -> list[dict[str, Any]]:
    return [dict(d) for d in frame.dogs]


# ---------------------------------------------------------------------------
# HTML 导出（自包含）
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; background: #0d1117; color: #e6edf3;
         font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  header { padding: 14px 20px; border-bottom: 1px solid #21262d; display: flex;
           flex-wrap: wrap; gap: 16px; align-items: center; }
  header h1 { font-size: 18px; margin: 0; font-weight: 600; }
  .badge { padding: 2px 10px; border-radius: 999px; background: #1f6feb33;
           border: 1px solid #1f6feb66; font-size: 12px; color: #79c0ff; }
  .score { font-size: 22px; font-weight: 700; letter-spacing: 1px; }
  .score .a { color: #4da3ff; } .score .b { color: #ff6b6b; }
  main { display: flex; gap: 16px; padding: 16px 20px; flex-wrap: wrap; }
  .stage { flex: 1 1 560px; min-width: 320px; }
  canvas { width: 100%; height: auto; background: #0b0f14; border-radius: 12px;
           border: 1px solid #21262d; display: block; }
  .side { flex: 0 1 320px; min-width: 240px; }
  .panel { background: #11161d; border: 1px solid #21262d; border-radius: 12px;
           padding: 12px 14px; margin-bottom: 12px; font-size: 13px; }
  .panel h2 { margin: 0 0 8px; font-size: 13px; color: #8b949e; font-weight: 600;
              text-transform: uppercase; letter-spacing: .06em; }
  #events { max-height: 260px; overflow-y: auto; display: flex; flex-direction: column;
            gap: 6px; }
  .ev { padding: 6px 8px; background: #161b22; border-radius: 8px; border-left: 3px solid #30363d; }
  .ev b { color: #8b949e; font-weight: 500; }
  .ev.contact { border-left-color: #f85149; } .ev.out { border-left-color: #d29922; }
  .ev.round { border-left-color: #3fb950; } .ev.match_end { border-left-color: #1f6feb; }
  .controls { display: flex; align-items: center; gap: 10px; margin-top: 10px;
              flex-wrap: wrap; }
  button { background: #21262d; color: #e6edf3; border: 1px solid #30363d;
           border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 13px; }
  button:hover { background: #30363d; }
  input[type=range] { flex: 1 1 160px; accent-color: #1f6feb; }
  select { background: #21262d; color: #e6edf3; border: 1px solid #30363d;
           border-radius: 8px; padding: 5px 8px; }
  .muted { color: #8b949e; }
  .row { display: flex; justify-content: space-between; margin: 3px 0; }
</style>
</head>
<body>
<header>
  <h1>Lite3 对抗回放</h1>
  <span class="badge" id="round-badge">回合 1</span>
  <span class="score"><span class="a" id="s0">0</span> : <span class="b" id="s1">0</span></span>
  <span class="muted" id="time-label">t = 0.00 s</span>
</header>
<main>
  <div class="stage">
    <canvas id="stage" width="960" height="640"></canvas>
    <div class="controls">
      <button id="play">▶ 播放</button>
      <button id="prev">◀ 上一步</button>
      <button id="next">下一步 ▶</button>
      <select id="speed">
        <option value="0.25">0.25×</option>
        <option value="0.5">0.5×</option>
        <option value="1" selected>1×</option>
        <option value="2">2×</option>
        <option value="4">4×</option>
      </select>
      <input id="scrub" type="range" min="0" max="0" value="0" step="1">
      <span class="muted" id="counter">0 / 0</span>
    </div>
  </div>
  <div class="side">
    <div class="panel">
      <h2>对局信息</h2>
      <div class="row"><span class="muted">场地</span><span>__ARENA__</span></div>
      <div class="row"><span class="muted">A 方</span><span>__AGENT_A__</span></div>
      <div class="row"><span class="muted">B 方</span><span>__AGENT_B__</span></div>
      <div class="row"><span class="muted">种子</span><span>__SEED__</span></div>
      <div class="row"><span class="muted">结果</span><span>__RESULT__</span></div>
      <div class="row"><span class="muted">帧数</span><span id="frame-total">__FRAMES__</span></div>
    </div>
    <div class="panel">
      <h2>事件流</h2>
      <div id="events"></div>
    </div>
    <div class="panel">
      <h2>调试</h2>
      <label><input type="checkbox" id="toggle-believed"> 显示认知位姿</label><br>
      <label><input type="checkbox" id="toggle-trail" checked> 显示轨迹</label>
    </div>
  </div>
</main>
<script>
const DATA = __DATA__;
(function () {
  const canvas = document.getElementById('stage');
  const ctx = canvas.getContext('2d');
  const frames = DATA.frames || [];
  const arena = DATA.config.arena.polygon;
  const colors = [[77, 163, 255], [255, 107, 107]];
  const CSS_A = '#4da3ff', CSS_B = '#ff6b6b';
  const bounds = (function () {
    let minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity;
    for (const p of arena) {
      minx = Math.min(minx, p[0]); miny = Math.min(miny, p[1]);
      maxx = Math.max(maxx, p[0]); maxy = Math.max(maxy, p[1]);
    }
    return { minx, miny, maxx, maxy };
  })();
  const pad = 36;
  const scale = Math.min((canvas.width - 2 * pad) / (bounds.maxx - bounds.minx),
                         (canvas.height - 2 * pad) / (bounds.maxy - bounds.miny));
  const ox = (canvas.width - (bounds.maxx - bounds.minx) * scale) / 2;
  const oy = (canvas.height - (bounds.maxy - bounds.miny) * scale) / 2;
  function toPx(p) {
    return [ox + (p[0] - bounds.minx) * scale,
            canvas.height - oy - (p[1] - bounds.miny) * scale];
  }
  let idx = 0, playing = false, speed = 1, lastT = 0, raf = null;
  const $ = (id) => document.getElementById(id);
  const scrub = $('scrub');

  function drawPolygon() {
    ctx.beginPath();
    for (let i = 0; i < arena.length; i++) {
      const p = toPx(arena[i]);
      if (i === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }
    ctx.closePath();
    ctx.fillStyle = '#141b24';
    ctx.fill();
    ctx.strokeStyle = '#3b556e';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  function drawFrame() {
    const frame = frames[idx];
    if (!frame) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#0b0f14';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    drawPolygon();
    if (frame.events && frame.events.length) {
      ctx.fillStyle = '#d29922';
      ctx.font = '14px "Segoe UI", "Microsoft YaHei", sans-serif';
      ctx.fillText(frame.events[frame.events.length - 1].text || '', 16, 24);
    }
    const showTrail = $('toggle-trail').checked;
    for (let i = 0; i < 2; i++) {
      if (!showTrail) break;
      ctx.strokeStyle = i === 0 ? 'rgba(77,163,255,0.32)' : 'rgba(255,107,107,0.32)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      for (let k = Math.max(0, idx - 90); k <= idx; k++) {
        const dd = frames[k].dogs[i];
        if (!dd) continue;
        const pp = toPx(dd.p);
        if (!started) { ctx.moveTo(pp[0], pp[1]); started = true; }
        else { ctx.lineTo(pp[0], pp[1]); }
      }
      if (started) ctx.stroke();
    }
    for (let i = 0; i < 2; i++) {
      const d = frame.dogs[i];
      if (!d) continue;
      const pos = toPx(d.p);
      const h = d.h;
      const half = 0.12 * scale, radius = 0.185 * scale;
      const ax = pos[0] + Math.cos(h) * half, ay = pos[1] - Math.sin(h) * half;
      const bx = pos[0] - Math.cos(h) * half, by = pos[1] + Math.sin(h) * half;
      ctx.strokeStyle = d.alive === false ? '#56606a'
        : 'rgb(' + colors[i].join(',') + ')';
      ctx.lineWidth = radius * 2;
      ctx.lineCap = 'round';
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
      ctx.strokeStyle = 'rgba(255,255,255,0.75)';
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(pos[0], pos[1]);
      ctx.lineTo(pos[0] + Math.cos(h) * (half + radius * 2),
                 pos[1] - Math.sin(h) * (half + radius * 2));
      ctx.stroke();
      ctx.fillStyle = i === 0 ? CSS_A : CSS_B;
      ctx.font = 'bold 13px "Segoe UI", sans-serif';
      ctx.fillText(i === 0 ? 'A' : 'B', pos[0] - 5, pos[1] - radius - 8);
      if ($('toggle-believed').checked && frame.believed && frame.believed[i]) {
        const b = toPx(frame.believed[i]);
        ctx.strokeStyle = i === 0 ? CSS_A : CSS_B;
        ctx.globalAlpha = 0.55;
        ctx.beginPath(); ctx.arc(b[0], b[1], 7, 0, Math.PI * 2); ctx.stroke();
        ctx.globalAlpha = 1.0;
      }
    }
    const r = DATA.result || {};
    const rounds = r.rounds || [];
    let s0 = 0, s1 = 0;
    for (const rr of rounds) {
      if (rr.index < (frame.round_index || 0) ||
          (idx === frames.length - 1)) { s0 += rr.points[0]; s1 += rr.points[1]; }
    }
    $('s0').textContent = String(Math.round(s0));
    $('s1').textContent = String(Math.round(s1));
    $('round-badge').textContent = '回合 ' + ((frame.round_index || 0) + 1);
    $('time-label').textContent = 't = ' + Number(frame.t).toFixed(2) + ' s';
    $('counter').textContent = (idx + 1) + ' / ' + frames.length;
    scrub.value = String(idx);
  }

  function renderEvents() {
    const frame = frames[idx]; if (!frame) return;
    const list = $('events'); list.innerHTML = '';
    const events = [];
    for (let i = 0; i <= idx; i++) {
      const evs = frames[i].events || [];
      for (const e of evs) events.push(e);
    }
    const tail = events.slice(-40);
    for (const e of tail) {
      const div = document.createElement('div');
      div.className = 'ev ' + (e.type || '');
      div.innerHTML = '<b>' + Number(e.t).toFixed(2) + 's</b> ' + (e.text || e.type || '');
      list.appendChild(div);
    }
    list.scrollTop = list.scrollHeight;
  }

  function setIndex(i) {
    idx = Math.max(0, Math.min(frames.length - 1, i));
    drawFrame(); renderEvents();
  }

  function tick(ts) {
    if (!playing) return;
    if (!lastT) lastT = ts;
    const dt = (ts - lastT) / 1000; lastT = ts;
    const advance = dt * speed * (DATA.fps || 30);
    if (advance >= 1) setIndex(idx + Math.floor(advance));
    if (idx >= frames.length - 1) { playing = false; $('play').textContent = '▶ 播放'; return; }
    raf = requestAnimationFrame(tick);
  }

  $('play').onclick = () => {
    if (playing) { playing = false; $('play').textContent = '▶ 播放'; return; }
    if (idx >= frames.length - 1) setIndex(0);
    playing = true; lastT = 0; $('play').textContent = '⏸ 暂停';
    raf = requestAnimationFrame(tick);
  };
  $('prev').onclick = () => { setIndex(idx - 1); };
  $('next').onclick = () => { setIndex(idx + 1); };
  scrub.max = String(Math.max(0, frames.length - 1));
  scrub.oninput = () => { setIndex(parseInt(scrub.value, 10)); };
  $('speed').onchange = () => { speed = Number($('speed').value) || 1; };
  window.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') setIndex(idx - 1);
    if (e.key === 'ArrowRight') setIndex(idx + 1);
    if (e.key === ' ') { e.preventDefault(); $('play').click(); }
  });
  setIndex(0);
})();
</script>
</body>
</html>
"""


def _html_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _result_summary(replay: Replay) -> str:
    result = replay.result or {}
    score = result.get("score") or [0, 0]
    winner = result.get("winner")
    who = "A 胜" if winner == 0 else ("B 胜" if winner == 1 else "平局")
    return f"{who} {score[0]:g}:{score[1]:g}"


def _frame_payload(replay: Replay) -> dict[str, Any]:
    """HTML 内嵌的精简帧数据（只保留渲染需要的字段）。"""
    frames: list[dict[str, Any]] = []
    for f in replay.frames:
        dogs = []
        for d in f.dogs:
            item = {
                "p": [round(float(d["p"][0]), 5), round(float(d["p"][1]), 5)],
                "h": round(float(d.get("h", 0.0)), 6),
                "v": [round(float(v), 4) for v in d.get("v", [0, 0])],
                "w": round(float(d.get("w", 0.0)), 5),
                "alive": bool(d.get("alive", True)),
            }
            dogs.append(item)
        believed = None
        if f.believed:
            believed = [[round(float(v), 4) for v in pose] for pose in f.believed]
        events = [
            {"t": round(float(e.get("t", 0.0)), 4), "type": str(e.get("type", "")),
             "text": str(e.get("text", ""))}
            for e in f.events
        ]
        frames.append({"t": round(float(f.t), 5), "dogs": dogs,
                       "believed": believed, "events": events,
                       "round_index": int(f.round_index)})
    return {"schema": replay.schema_version, "fps": float(replay.fps),
            "config": {"arena": {"name": replay.config.arena.name,
                                 "id": replay.config.arena.id,
                                 "polygon": [[round(p[0], 5), round(p[1], 5)]
                                             for p in replay.config.arena.polygon]},
                       "seed": int(replay.config.seed)},
            "result": {"score": list(replay.result.get("score", [0, 0])),
                       "winner": replay.result.get("winner"),
                       "rounds": replay.result.get("rounds", [])},
            "frames": frames}


def export_replay_html(replay: Replay, path: str | Path) -> Path:
    """导出**自包含** HTML 回放（内嵌数据 + 内联 CSS/JS，可离线双击打开）。"""
    target = Path(path)
    if target.suffix.lower() != ".html":
        target = target.with_suffix(".html")
    target.parent.mkdir(parents=True, exist_ok=True)

    config = replay.config
    payload = _frame_payload(replay)
    data_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # 防止帧数据中出现 </script> 提前闭合脚本块
    data_text = data_text.replace("</", "<\\/")
    title = f"Lite3 对抗回放 · {config.arena.name}"
    html = _HTML_TEMPLATE
    replacements = {
        "__TITLE__": _html_escape(title),
        "__ARENA__": _html_escape(config.arena.name),
        "__AGENT_A__": _html_escape(config.agents[0].display_name
                                    or config.agents[0].strategy.id),
        "__AGENT_B__": _html_escape(config.agents[1].display_name
                                    or config.agents[1].strategy.id),
        "__SEED__": str(int(config.seed)),
        "__RESULT__": _html_escape(_result_summary(replay)),
        "__FRAMES__": str(len(replay.frames)),
        "__DATA__": data_text,
    }
    for key, value in replacements.items():
        html = html.replace(key, value)
    target.write_text(html, encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# GIF 导出（Pillow 逐帧绘制）
# ---------------------------------------------------------------------------


#: 常见中文字体候选（Windows / Linux / macOS）；找不到时自动回退英文标签。
_CJK_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
)
_FONT_CACHE: dict[int, Any] = {}
_CJK_FONT_PATH: list[str | None] = [None]
_CJK_PROBED = [False]


def _probe_cjk_font() -> str | None:
    """探测可用中文字体路径（只探测一次，结果缓存）。"""
    if _CJK_PROBED[0]:
        return _CJK_FONT_PATH[0]
    _CJK_PROBED[0] = True
    import os

    for candidate in _CJK_FONT_CANDIDATES:
        if os.path.exists(candidate):
            _CJK_FONT_PATH[0] = candidate
            return candidate
    return None


def _load_font(size: int) -> Any:
    """加载字号 ``size`` 的字体：优先中文字体，失败回退内置字体。"""
    cached = _FONT_CACHE.get(size)
    if cached is not None:
        return cached
    from PIL import ImageFont

    font = None
    cjk = _probe_cjk_font()
    if cjk is not None:
        try:
            font = ImageFont.truetype(cjk, size=size)
        except Exception:  # pragma: no cover - 字体损坏
            font = None
    if font is None:
        for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(name, size=size)
                break
            except Exception:  # pragma: no cover - 平台字体差异
                continue
    if font is None:  # pragma: no cover - 兜底
        try:
            font = ImageFont.load_default(size=size)
        except Exception:
            font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def _has_cjk_font() -> bool:
    return _probe_cjk_font() is not None


#: 无中文字体时，事件文本回退显示的英文标签。
_EVENT_EN = {
    "match_start": "MATCH START",
    "match_end": "MATCH END",
    "round_start": "ROUND START",
    "round_end": "ROUND END",
    "contact": "CONTACT",
    "out": "OUT OF BOUNDS",
    "both_out": "BOTH OUT",
    "mobility_failure": "MOBILITY FAILURE",
    "timeout": "TIMEOUT",
    "strategy_error": "STRATEGY ERROR",
}


def _event_label(event: dict[str, Any]) -> str:
    """事件单行文本（有中文字体用中文 text，否则退回英文事件类型）。"""
    if _has_cjk_font():
        return str(event.get("text", ""))
    return _EVENT_EN.get(str(event.get("type", "")), str(event.get("type", "")).upper())


def _agent_label(replay: Replay, dog: int) -> str:
    """GIF 标题里的策略标签：有中文字体用显示名，否则用 ASCII 的 id。"""
    agent = replay.config.agents[dog]
    if _has_cjk_font():
        return agent.display_name or agent.strategy.id
    return agent.strategy.id


def _gif_renderer(replay: Replay, width: int, height: int):
    """返回把一帧画到 RGB 图像上的绘制闭包（复用坐标映射 / 字体 / 轨迹）。"""
    from PIL import ImageDraw

    pts = _arena_points(replay)
    min_x = min(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    max_x = max(p[0] for p in pts)
    max_y = max(p[1] for p in pts)
    pad = 52  # 顶部/底部留标题栏
    scale = min((width - 2 * 34) / max(max_x - min_x, 1e-6),
                (height - 2 * pad - 40) / max(max_y - min_y, 1e-6))
    ox = (width - (max_x - min_x) * scale) / 2.0
    oy = (height - (max_y - min_y) * scale) / 2.0 + 14
    robots = (replay.config.agents[0].robot, replay.config.agents[1].robot)
    rad = [r.capsule_radius * scale for r in robots]
    half = [r.capsule_half_length * scale for r in robots]
    title_font = _load_font(20)
    body_font = _load_font(15)
    label_font = _load_font(16)
    trail: list[list[tuple[float, float]]] = [[], []]
    last_event: list[dict[str, Any] | None] = [None]
    rounds = replay.result.get("rounds") or []
    score_at_round = [0.0, 0.0]
    for rr in rounds:
        pts_pair = rr.get("points") or (0, 0)
        score_at_round[0] += float(pts_pair[0])
        score_at_round[1] += float(pts_pair[1])
    label_a = _agent_label(replay, 0)
    label_b = _agent_label(replay, 1)
    arena_label = replay.config.arena.name if _has_cjk_font() else replay.config.arena.id

    def to_px(px: float, py: float) -> tuple[float, float]:
        return (ox + (px - min_x) * scale, height - oy - (py - min_y) * scale)

    def draw_frame(frame: FrameRecord):
        from PIL import Image

        img = Image.new("RGB", (width, height), (11, 15, 20))
        draw = ImageDraw.Draw(img)
        label_positions: dict[int, tuple[float, float]] = {}
        # 顶部标题栏
        draw.rectangle([0, 0, width, 46], fill=(15, 20, 28))
        draw.line([(0, 46), (width, 46)], fill=(33, 40, 52), width=1)
        draw.text((16, 10), f"A  {label_a}", fill=(77, 163, 255), font=title_font)
        draw.text((width - 16, 10), f"{label_b}  B", fill=(255, 107, 107),
                  font=title_font, anchor="ra")
        draw.text((width // 2, 12), f"{score_at_round[0]:g} : {score_at_round[1]:g}",
                  fill=(235, 240, 245), font=title_font, anchor="ma")
        # 场地 + 边界危险带（加粗边界描边表示危险带，凹凸场地都不会画歪）
        poly_px = [to_px(*p) for p in pts]
        draw.polygon(poly_px, fill=(20, 27, 36))
        boundary = poly_px + [poly_px[0]]
        draw.line(boundary, fill=(70, 54, 24), width=9, joint="curve")
        draw.line(boundary, fill=(59, 85, 110), width=2)
        # 轨迹 + 两只狗
        for i in (0, 1):
            if i >= len(frame.dogs):
                continue
            item = frame.dogs[i]
            pos = item.get("p") or (0.0, 0.0)
            heading = float(item.get("h", 0.0))
            alive = bool(item.get("alive", True))
            trail[i].append(to_px(pos[0], pos[1]))
            if len(trail[i]) > 120:
                trail[i].pop(0)
            color = (86, 96, 106) if not alive else DOG_COLORS[i]
            if len(trail[i]) > 1:
                draw.line(trail[i], fill=tuple(int(c * 0.45) for c in color), width=2)
            hx, hy = math.cos(heading), math.sin(heading)
            half_world = half[i] / scale if scale > 0 else 0.0
            ax = to_px(pos[0] + hx * half_world, pos[1] + hy * half_world)
            bx = to_px(pos[0] - hx * half_world, pos[1] - hy * half_world)
            draw.line([ax, bx], fill=color, width=max(2, int(rad[i] * 2)))
            for cxp, cyp in (ax, bx):
                r = rad[i]
                draw.ellipse([cxp - r, cyp - r, cxp + r, cyp + r], fill=color)
            # 朝向线
            tip_world = half_world + (2.0 * rad[i] / scale if scale > 0 else 0.0)
            tip = to_px(pos[0] + hx * tip_world, pos[1] + hy * tip_world)
            center = to_px(pos[0], pos[1])
            draw.line([center, tip], fill=(235, 240, 245), width=2)
            # 标签先记录位置，两只狗都画完后再画（避免互相遮挡）
            extent_y = rad[i] + half[i] * abs(hy)
            label_positions[i] = (center[0], center[1] - extent_y - 20)
        # 狗标签（最后画，保证不被另一只狗遮挡）
        for i in (0, 1):
            if i not in label_positions:
                continue
            lx, ly = label_positions[i]
            label = "A" if i == 0 else "B"
            draw.text((lx + 1, ly + 1), label, fill=(8, 10, 13),
                      font=label_font, anchor="ma")
            draw.text((lx, ly), label, fill=DOG_COLORS[i],
                      font=label_font, anchor="ma")
        # 底部信息栏：回合/时间/场地/种子 + 最近事件
        draw.rectangle([0, height - 34, width, height], fill=(15, 20, 28))
        draw.line([(0, height - 34), (width, height - 34)], fill=(33, 40, 52), width=1)
        info = f"Round {frame.round_index + 1} / {len(rounds) or '?'}   " \
               f"t = {frame.t:6.2f}s   {arena_label}   seed={replay.config.seed}"
        draw.text((16, height - 27), info, fill=(139, 148, 158), font=body_font)
        if frame.events:
            last_event[0] = frame.events[-1]
        if last_event[0] is not None:
            draw.text((width - 16, height - 27), _event_label(last_event[0])[:70],
                      fill=(210, 153, 34), font=body_font, anchor="ra")
        return img

    return draw_frame


def _select_gif_frames(frames: list[FrameRecord], replay_fps: float,
                       target_fps: int, max_frames: int) -> tuple[list[FrameRecord], list[int]]:
    """按目标帧率抽帧（保持真实时间轴），返回 (帧列表, 相邻帧间隔毫秒)。"""
    n = len(frames)
    if n == 0:
        return [], []
    fps = max(1, int(target_fps))
    base_fps = float(replay_fps) if replay_fps > 0 else float(fps)
    if fps >= base_fps - 1e-9:
        indices = list(range(n))
    else:
        step = base_fps / fps
        indices = []
        x = 0.0
        while x <= n - 1 + 1e-9:
            indices.append(int(round(x)))
            x += step
        if indices[-1] != n - 1:
            indices.append(n - 1)
    if len(indices) > max_frames > 0:
        stride = int(math.ceil(len(indices) / float(max_frames)))
        indices = indices[::stride]
        if indices[-1] != n - 1:
            indices.append(n - 1)
    selected = [frames[i] for i in indices]
    # 每帧显示时长 = 到下一帧的真实仿真时间（保证回放速度与真实一致）
    durations: list[int] = []
    for k in range(len(indices)):
        if k + 1 < len(indices):
            dt = frames[indices[k + 1]].t - frames[indices[k]].t
        else:
            dt = 1.0 / base_fps
        durations.append(max(20, int(round(dt * 1000.0))))
    return selected, durations


def export_replay_gif(replay: Replay, path: str | Path, width: int = 1280,
                      height: int = 900, fps: int = 20) -> Path:
    """用 Pillow 逐帧绘制 GIF（中文标题/比分/回合/危险带；无需 ffmpeg）。

    ``fps`` 为 GIF 采样帧率上限：``fps < replay.fps`` 时按时间抽帧，
    每帧显示时长取真实仿真时间差，保证回放速度与真实对局一致。
    帧数超过 :data:`MAX_GIF_FRAMES` 时进一步等间隔抽帧（仍保持总时长）。
    """
    from PIL import Image

    target = Path(path)
    if target.suffix.lower() != ".gif":
        target = target.with_suffix(".gif")
    target.parent.mkdir(parents=True, exist_ok=True)
    frames = list(replay.frames)
    if not frames:
        raise ValueError("回放没有任何帧，无法导出 GIF")
    selected, durations = _select_gif_frames(frames, replay.fps, fps, MAX_GIF_FRAMES)
    draw = _gif_renderer(replay, int(width), int(height))
    images = [draw(frame) for frame in selected]
    palette = Image.Palette.ADAPTIVE if hasattr(Image, "Palette") else Image.ADAPTIVE
    images = [img.convert("P", palette=palette, colors=128) for img in images]
    images[0].save(
        target,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return target

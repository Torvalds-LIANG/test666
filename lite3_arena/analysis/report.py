"""锦标赛报告：自包含中文 HTML + JSON/CSV 导出（DESIGN §7 / §11.5.5）。

``write_report(result, out_dir)`` 生成::

    out_dir/report.html    # 自包含（内嵌 base64 PNG 图表，无外部请求，可离线双击打开）
    out_dir/result.json    # TournamentResult.to_dict()
    out_dir/config.json    # 解析后的完整配置（便于复现）
    out_dir/matches.csv    # 每场一行（含指标）
    out_dir/summary.csv    # 每策略一行

图表用 matplotlib Agg 后端渲染成 PNG 后 base64 内嵌；若系统缺少中文字体则自动
退化为英文轴标签（页面文字仍为中文），不会因为字体缺失而报错。

``load_tournament_result(path)`` 读取 ``result.json``（或目录）还原
:class:`~lite3_arena.analysis.tournament.TournamentResult`。
"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from lite3_arena.analysis import metrics as _metrics
from lite3_arena.analysis.tournament import TournamentResult

__all__ = ["write_report", "load_tournament_result", "report_html"]

_PLOT_CACHE: dict[str, Any] = {}

#: 结局大类配色（报告堆叠图）。
_OUTCOME_COLORS: dict[str, str] = {
    "out": "#e8743b",
    "collision": "#c0392b",
    "both_out": "#9b59b6",
    "fell": "#8e44ad",
    "timeout": "#95a5a6",
    "other": "#bdc3c7",
}


# ---------------------------------------------------------------------------
# matplotlib 延迟初始化 / 中文字体
# ---------------------------------------------------------------------------
def _plt() -> Any:
    if "plt" in _PLOT_CACHE:
        return _PLOT_CACHE["plt"]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = (
        "Microsoft YaHei",
        "Microsoft YaHei UI",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
        "PingFang SC",
        "Heiti SC",
    )
    try:
        installed = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:  # pragma: no cover - 字体扫描失败
        installed = set()
    chosen = [name for name in candidates if name in installed]
    cjk = bool(chosen)
    plt.rcParams["font.sans-serif"] = (chosen + ["DejaVu Sans"]) if chosen else ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _PLOT_CACHE["plt"] = plt
    _PLOT_CACHE["cjk"] = cjk
    return plt


def _has_cjk() -> bool:
    _plt()
    return bool(_PLOT_CACHE.get("cjk", False))


def _t(zh: str, en: str) -> str:
    """图表文字：有中文字体用中文，否则用英文（避免缺字方框）。"""
    return zh if _has_cjk() else en


# ---------------------------------------------------------------------------
# 图表
# ---------------------------------------------------------------------------
def _fig_to_base64(fig: Any) -> str:
    plt = _plt()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _img_tag(b64: str, alt: str) -> str:
    if not b64:
        return ""
    return f'<img class="chart" alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'


def _short_names(keys: Sequence[str]) -> list[str]:
    return [str(k) for k in keys]


def _chart_elo(ratings: Mapping[str, Mapping[str, Any]]) -> str:
    plt = _plt()
    rows = sorted(ratings.items(), key=lambda item: -float(item[1].get("elo", 0.0)))
    if not rows:
        return ""
    labels = [str(entry.get("display_name") or key) for key, entry in rows]
    values = [float(entry.get("elo", 0.0)) for _key, entry in rows]
    fig, ax = plt.subplots(figsize=(7.2, max(2.4, 0.42 * len(rows) + 1.4)))
    colors = ["#2e7d32" if i == 0 else ("#1565c0" if i < 3 else "#78909c") for i in range(len(rows))]
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.62)
    ax.axvline(1200.0, color="#9e9e9e", linestyle="--", linewidth=1)
    ax.set_xlabel(_t("Elo 评分（初始 1200，K=24）", "Elo rating (initial 1200, K=24)"))
    ax.set_title(_t("Elo 排行", "Elo ranking"), fontsize=13)
    ax.set_xlim(min(1000.0, min(values) - 60.0), max(values) + 80.0)
    for bar, value in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 3.0, bar.get_y() + bar.get_height() / 2.0,
                f"{value:.0f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_matrix(matrix: Mapping[str, Mapping[str, Mapping[str, Any]]],
                  keys: Sequence[str], names: Mapping[str, str]) -> str:
    plt = _plt()
    import numpy as np

    n = len(keys)
    if n < 2:
        return ""
    data = np.full((n, n), np.nan)
    for i, a in enumerate(keys):
        for j, b in enumerate(keys):
            if i == j:
                continue
            entry = (matrix.get(a) or {}).get(b) or {}
            if int(entry.get("matches", 0) or 0) > 0:
                data[i, j] = float(entry.get("win_rate", 0.0))
    fig, ax = plt.subplots(figsize=(max(5.2, 0.9 * n + 2.4), max(4.2, 0.8 * n + 2.0)))
    cmap = plt.get_cmap("RdYlGn").with_extremes(bad="#eeeeee")
    image = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0)
    labels = [names.get(k, k) for k in keys]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel(_t("对手（列）", "Opponent (column)"))
    ax.set_ylabel(_t("我方（行）", "Player (row)"))
    ax.set_title(_t("两两胜率矩阵（行方视角）", "Pairwise win-rate matrix (row perspective)"), fontsize=12)
    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color="#757575", fontsize=9)
                continue
            entry = (matrix.get(keys[i]) or {}).get(keys[j]) or {}
            if int(entry.get("matches", 0) or 0) == 0:
                ax.text(j, i, "0场", ha="center", va="center", color="#9e9e9e", fontsize=8)
                continue
            value = float(entry.get("win_rate", 0.0))
            text_color = "black" if 0.25 <= value <= 0.75 else "white"
            ax.text(j, i, f"{value * 100:.0f}%\n{entry.get('wins', 0)}胜{entry.get('losses', 0)}负",
                    ha="center", va="center", fontsize=7.5, color=text_color)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.03)
    colorbar.set_label(_t("胜率", "Win rate"))
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_outcomes(per_strategy: Mapping[str, Mapping[str, Any]]) -> str:
    plt = _plt()
    import numpy as np

    rows = [(str(entry.get("display_name") or key), entry) for key, entry in per_strategy.items()]
    if not rows:
        return ""
    families = ("out", "collision", "both_out", "fell", "timeout", "other")
    labels_zh = {"out": "出界", "collision": "碰撞", "both_out": "同时出界",
                 "fell": "摔倒/失效", "timeout": "超时", "other": "其它"}
    labels = [labels_zh[f] if _has_cjk() else f for f in families]
    matrix = np.zeros((len(rows), len(families)))
    for idx, (_name, entry) in enumerate(rows):
        counts = entry.get("outcome_counts") or {}
        totals = 0.0
        per_family = {f: 0.0 for f in families}
        for outcome, count in counts.items():
            fam = _metrics.OUTCOME_FAMILY.get(str(outcome), "other")
            per_family[fam] = per_family.get(fam, 0.0) + float(count)
            totals += float(count)
        if totals <= 0:
            continue
        for fi, fam in enumerate(families):
            matrix[idx, fi] = per_family.get(fam, 0.0) / totals
    fig, ax = plt.subplots(figsize=(8.2, max(2.6, 0.45 * len(rows) + 1.8)))
    left = np.zeros(len(rows))
    colors = {f: _OUTCOME_COLORS[f] for f in families}
    for fi, fam in enumerate(families):
        values = matrix[:, fi]
        if not values.any():
            continue
        ax.barh([r[0] for r in rows], values, left=left, color=colors[fam],
                height=0.56, label=labels[fi])
        left = left + values
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(_t("回合结局占比", "Round outcome share"))
    ax.set_title(_t("结局分布（每个策略参与过的回合）", "Outcome distribution (rounds per strategy)"), fontsize=12)
    ax.legend(loc="lower right", fontsize=8, ncol=3)
    ax.invert_yaxis()
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_metrics(per_strategy: Mapping[str, Mapping[str, Any]]) -> str:
    plt = _plt()
    entries = list(per_strategy.items())
    if not entries:
        return ""
    names = [str(entry.get("display_name") or key) for key, entry in entries]

    def _series(fn: Any) -> list[float]:
        out = []
        for _key, entry in entries:
            try:
                value = fn(entry)
            except Exception:  # pragma: no cover - 防御
                value = None
            out.append(float(value) if value is not None else 0.0)
        return out

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4))
    panels = (
        (axes[0][0], _series(lambda e: e.get("win_rate")),
         _t("胜率", "Win rate"), "#1565c0", _t("比例", "ratio"), 1.0),
        (axes[0][1], _series(lambda e: e.get("avg_score_for")),
         _t("平均每场得分", "Avg score"), "#2e7d32", _t("分", "points"), None),
        (axes[1][0],
         _series(lambda e: (e.get("metric_means") or {}).get("min_boundary_clearance_m")),
         _t("最小边界净空（均值）", "Min boundary clearance"), "#e65100",
         _t("米", "m"), None),
        (axes[1][1],
         _series(lambda e: (e.get("metric_means") or {}).get("time_in_danger_s")),
         _t("危险区时间（均值）", "Time in danger zone"), "#c62828", _t("秒", "s"), None),
    )
    for ax, values, title, color, ylabel, ymax in panels:
        bars = ax.bar(names, values, color=color, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=9)
        if ymax is not None:
            ax.set_ylim(0.0, ymax)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                    f"{value:.2f}", ha="center", va="bottom", fontsize=7.5)
    fig.suptitle(_t("关键指标", "Key metrics"), fontsize=13)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_sensor(rows: Sequence[Mapping[str, Any]]) -> str:
    plt = _plt()
    if not rows:
        return ""
    by_strategy: dict[str, dict[str, float]] = {}
    names: dict[str, str] = {}
    sensors: list[str] = []
    for row in rows:
        key = str(row.get("strategy"))
        names[key] = str(row.get("display_name") or key)
        sid = str(row.get("sensor"))
        if sid not in sensors:
            sensors.append(sid)
        by_strategy.setdefault(key, {})[sid] = float(row.get("win_rate", 0.0))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    xs = list(range(len(sensors)))
    for key, values in by_strategy.items():
        ys = [values.get(sid, 0.0) for sid in sensors]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=names.get(key, key))
    ax.set_xticks(xs)
    ax.set_xticklabels(sensors, fontsize=9)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel(_t("胜率", "Win rate"))
    ax.set_xlabel(_t("感知难度", "Perception difficulty"))
    ax.set_title(_t("感知难度鲁棒性曲线", "Robustness across perception difficulty"), fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _fig_to_base64(fig)


# ---------------------------------------------------------------------------
# HTML 片段
# ---------------------------------------------------------------------------
def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _fmt(value: Any, digits: int = 2, default: str = "—") -> str:
    if value is None:
        return default
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return _esc(value)


def _pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


def _replay_href(result: TournamentResult, out_dir: Path, replay_path: str | None) -> str:
    if not replay_path:
        return ""
    try:
        base = Path(result.out_dir) if result.out_dir else out_dir
        absolute = (base / replay_path).resolve()
        rel = os.path.relpath(str(absolute), str(out_dir.resolve()))
        return Path(rel).as_posix()
    except Exception:  # pragma: no cover - 防御
        return Path(str(replay_path)).as_posix()


def _replays_section(result: TournamentResult, out_dir: Path) -> str:
    links: list[str] = []
    for match in result.matches:
        path = match.get("replay_path")
        if not path:
            continue
        href = _replay_href(result, out_dir, str(path))
        label = (f"#{match.get('index')} {match.get('a_name') or match.get('a_key')} "
                 f"vs {match.get('b_name') or match.get('b_key')}"
                 f"（{match.get('arena_id')}，种子 {match.get('seed')}）")
        links.append(f'<li><a href="{_esc(href)}">{_esc(label)}</a></li>')
        if len(links) >= 50:
            break
    if not links:
        return (
            '<section><h2>示例回放</h2><p class="muted">本次锦标赛未保存回放'
            "（save_replays=false，或引擎不支持 build_replay）。"
            "加 <code>--save-replays</code> 重跑即可在报告中看到可点击的回放。</p></section>"
        )
    return (
        "<section><h2>示例回放</h2>"
        f'<p class="muted">共 {len(result.replay_ids)} 个回放文件；下列链接为相对路径，'
        "与 report.html 同目录的 <code>replays/</code> 目录可直接打开。</p>"
        f'<ul class="replays">{"".join(links)}</ul></section>'
    )


def _config_section(result: TournamentResult, generated_at: str) -> str:
    cfg = result.config or {}
    strategies = cfg.get("strategies") or []
    strategy_rows = "".join(
        "<tr>"
        f"<td>{_esc(item.get('key'))}</td>"
        f"<td>{_esc(item.get('display_name'))}</td>"
        f"<td><code>{_esc(item.get('id'))}</code></td>"
        f"<td>{_esc(item.get('description') or '')}</td>"
        f"<td>{_esc(json.dumps(item.get('params') or {}, ensure_ascii=False))}</td>"
        "</tr>"
        for item in strategies
        if isinstance(item, Mapping)
    )
    arenas = cfg.get("arenas") or []
    arena_text = "、".join(str(a.get("id")) for a in arenas if isinstance(a, Mapping)) or "—"
    sensors = cfg.get("sensors") or []
    sensor_text = "、".join(str(s.get("id")) for s in sensors if isinstance(s, Mapping)) or "—"
    rules = cfg.get("rules") or {}
    rules_text = (
        f"接触={rules.get('contact_mode')}，边界={rules.get('boundary_mode')}，"
        f"回合数={rules.get('rounds')}，每回合 {rules.get('round_seconds')}s，"
        f"超时={rules.get('timeout_outcome')}"
    )
    spawn = cfg.get("spawn") or {}
    return f"""
    <section>
      <h2>实验配置</h2>
      <table class="kv">
        <tr><th>锦标赛 ID</th><td>{_esc(result.tournament_id or cfg.get("tournament_id"))}</td>
            <th>生成时间</th><td>{_esc(generated_at)}</td></tr>
        <tr><th>策略数</th><td>{len(strategies)}</td>
            <th>每对种子数</th><td>{_esc(cfg.get("seeds_per_pair"))}</td></tr>
        <tr><th>场地池</th><td colspan="3">{_esc(arena_text)}</td></tr>
        <tr><th>感知档案</th><td colspan="3">{_esc(sensor_text)}
            （轮换方式：{_esc(cfg.get("sensor_rotation", "per_strategy"))}）</td></tr>
        <tr><th>规则</th><td colspan="3">{_esc(rules_text)}</td></tr>
        <tr><th>出生点</th><td>{_esc(spawn.get("mode"))}</td>
            <th>种子基准</th><td>{_esc(cfg.get("seed_base"))}</td></tr>
        <tr><th>后端</th><td>{_esc(cfg.get("backend"))}</td>
            <th>计划并行度</th><td>{_esc(cfg.get("max_workers"))}</td></tr>
      </table>
      <details>
        <summary>策略清单与参数</summary>
        <table class="data">
          <thead><tr><th>键</th><th>显示名</th><th>策略 id</th><th>策略描述</th><th>参数</th></tr></thead>
          <tbody>{strategy_rows}</tbody>
        </table>
      </details>
    </section>
    """


def _elo_table(result: TournamentResult) -> str:
    rows = sorted(
        result.ratings.items(),
        key=lambda item: (int(item[1].get("rank", 10**9)), -float(item[1].get("elo", 0.0))),
    )
    body = []
    for key, entry in rows:
        ci = entry.get("elo_ci95")
        ci_text = f"[{ci[0]:.0f}, {ci[1]:.0f}]" if isinstance(ci, (list, tuple)) and len(ci) == 2 else "—"
        body.append(
            "<tr>"
            f"<td>{_esc(entry.get('rank'))}</td>"
            f"<td>{_esc(entry.get('display_name') or key)}"
            f"<br><span style='color:#777;font-size:11px'>{_esc(entry.get('description') or '')}</span></td>"
            f"<td class='num'>{_fmt(entry.get('elo'), 1)}</td>"
            f"<td class='num'>{_esc(ci_text)}</td>"
            f"<td class='num'>{_fmt(entry.get('bt_rating'), 1)}</td>"
            f"<td class='num'>{_esc(entry.get('matches', 0))}</td>"
            f"<td class='num'>{_esc(entry.get('wins', 0))}</td>"
            f"<td class='num'>{_esc(entry.get('losses', 0))}</td>"
            f"<td class='num'>{_esc(entry.get('draws', 0))}</td>"
            f"<td class='num'>{_pct(entry.get('win_rate'))}</td>"
            f"<td class='num'>{_fmt(entry.get('expected_score', (entry.get('wins', 0) + 0.5 * entry.get('draws', 0)) / max(1, entry.get('matches', 0))), 3)}</td>"
            "</tr>"
        )
    return f"""
    <section>
      <h2>Elo 排行</h2>
      <p class="muted">初始 1200，K=24，平局记 0.5 分。<strong>平均得分 =（胜 + 0.5×平）/ 场次</strong>（0~1）；
      <code>elo_ci95</code> 为保持原始赛程顺序的 bootstrap 重采样（200 次）得到的 Elo 95% 置信区间；
      <code>bt_rating</code> 为 Bradley-Terry 补充强度（仅点估计，不是 Elo 的 CI）。</p>
      <table class="data">
        <thead><tr>
          <th>排名</th><th>策略</th><th>Elo</th><th>Elo 95% CI</th><th>BT</th>
          <th>场次</th><th>胜</th><th>负</th><th>平</th><th>胜率</th><th>平均得分</th>
        </tr></thead>
        <tbody>{''.join(body)}</tbody>
      </table>
    </section>
    """


def _matrix_table(result: TournamentResult) -> str:
    keys = list(result.ratings.keys()) or list(result.matrix.keys())
    names = {k: str((result.ratings.get(k) or {}).get("display_name") or k) for k in keys}
    if len(keys) < 2:
        return ""
    head = "".join(f"<th>{_esc(names[k])}</th>" for k in keys)
    rows = []
    for a in keys:
        cells = []
        for b in keys:
            if a == b:
                cells.append("<td class='diag'>—</td>")
                continue
            entry = (result.matrix.get(a) or {}).get(b) or {}
            matches = int(entry.get("matches", 0) or 0)
            if matches == 0:
                cells.append("<td class='diag'>0 场</td>")
                continue
            rate = float(entry.get("win_rate", 0.0))
            # 行方视角：0 红 → 1 绿
            red = int(255 * (1.0 - rate))
            green = int(180 * rate + 40)
            color = f"rgb({red},{green},120)"
            text_color = "white" if rate < 0.35 else "black"
            cells.append(
                f"<td class='num' style='background:{color};color:{text_color}'>"
                f"{rate * 100:.0f}%<br><small>{entry.get('wins', 0)}胜 "
                f"{entry.get('losses', 0)}负 {entry.get('draws', 0)}平</small></td>"
            )
        rows.append(f"<tr><th>{_esc(names[a])}</th>{''.join(cells)}</tr>")
    return f"""
    <section>
      <h2>胜率矩阵</h2>
      <p class="muted">行方对列方的胜率；<small>W胜 L负 D平</small>。</p>
      <div class="scroll"><table class="matrix">
        <thead><tr><th></th>{head}</tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </section>
    """


def _outcome_table(result: TournamentResult) -> str:
    dist = _metrics.overall_outcome_distribution(result.matches)
    rows = []
    for outcome, entry in sorted(
        ((k, v) for k, v in dist.items() if k != "families"),
        key=lambda item: -int(item[1].get("count", 0)),
    ):
        label = entry.get("label") or _metrics.OUTCOME_LABELS_ZH.get(outcome, outcome)
        rows.append(
            "<tr>"
            f"<td>{_esc(label)}</td><td><code>{_esc(outcome)}</code></td>"
            f"<td class='num'>{_esc(entry.get('count', 0))}</td>"
            f"<td class='num'>{_pct(entry.get('ratio'))}</td>"
            "</tr>"
        )
    families = dist.get("families") or {}
    family_rows = "".join(
        f"<tr><td>{_esc(item.get('label'))}</td>"
        f"<td class='num'>{_esc(item.get('count', 0))}</td>"
        f"<td class='num'>{_pct(item.get('ratio'))}</td></tr>"
        for _fam, item in sorted(families.items(), key=lambda item: -int(item[1].get("count", 0)))
    )
    total_rounds = sum(int(v.get("count", 0)) for k, v in dist.items() if k != "families")
    return f"""
    <section>
      <h2>结局分布</h2>
      <p class="muted">共 {total_rounds} 个回合。大类别：</p>
      <table class="data compact">
        <thead><tr><th>大类</th><th>回合数</th><th>占比</th></tr></thead>
        <tbody>{family_rows}</tbody>
      </table>
      <details><summary>按原始结局展开</summary>
        <table class="data compact">
          <thead><tr><th>结局</th><th>outcome</th><th>回合数</th><th>占比</th></tr></thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </details>
    </section>
    """


def _pair_table(result: TournamentResult) -> str:
    keys = list(result.ratings.keys())
    names = {k: str((result.ratings.get(k) or {}).get("display_name") or k) for k in keys}
    rows = _metrics.pair_aggregates(result.matches, keys, names)
    body = "".join(
        "<tr>"
        f"<td>{_esc(row['a_name'])} vs {_esc(row['b_name'])}</td>"
        f"<td class='num'>{_esc(row['matches'])}</td>"
        f"<td class='num'>{_esc(row['a_wins'])}</td>"
        f"<td class='num'>{_esc(row['b_wins'])}</td>"
        f"<td class='num'>{_esc(row['draws'])}</td>"
        f"<td class='num'>{_pct(row['a_win_rate'])}</td>"
        f"<td class='num'>{_fmt(row['a_avg_score'], 2)} : {_fmt(row['b_avg_score'], 2)}</td>"
        f"<td class='num'>{_fmt(row['avg_round_duration_s'], 1)}</td>"
        "</tr>"
        for row in rows
    )
    return f"""
    <section>
      <h2>每对详细表</h2>
      <table class="data">
        <thead><tr><th>对阵</th><th>场次</th><th>前者胜</th><th>后者胜</th><th>平</th>
        <th>前者胜率</th><th>平均比分（前者:后者）</th><th>平均回合时长(s)</th></tr></thead>
        <tbody>{body}</tbody>
      </table>
    </section>
    """


def _per_strategy_table(result: TournamentResult) -> str:
    body = []
    for key, entry in result.per_strategy.items():
        means = entry.get("metric_means") or {}
        body.append(
            "<tr>"
            f"<td>{_esc(entry.get('display_name') or key)}</td>"
            f"<td class='num'>{_esc(entry.get('matches', 0))}</td>"
            f"<td class='num'>{_pct(entry.get('win_rate'))}</td>"
            f"<td class='num'>{_fmt(entry.get('avg_score_for'), 2)}</td>"
            f"<td class='num'>{_fmt(entry.get('avg_round_duration_s'), 1)}</td>"
            f"<td class='num'>{_fmt(means.get('distance_traveled_m'), 2)}</td>"
            f"<td class='num'>{_fmt(means.get('min_boundary_clearance_m'), 3)}</td>"
            f"<td class='num'>{_fmt(means.get('time_in_danger_s'), 2)}</td>"
            f"<td class='num'>{_fmt(means.get('near_miss_count'), 2)}</td>"
            f"<td class='num'>{_fmt(means.get('closest_approach_m'), 3)}</td>"
            f"<td class='num'>{_fmt(means.get('cmd_smoothness'), 3)}</td>"
            f"<td class='num'>{_esc(entry.get('errors', 0))}</td>"
            "</tr>"
        )
    return f"""
    <section>
      <h2>关键指标（按策略聚合）</h2>
      <table class="data">
        <thead><tr>
          <th>策略</th><th>场次</th><th>胜率</th><th>平均得分</th><th>平均回合时长(s)</th>
          <th>移动距离(m)</th><th>最小净空(m)</th><th>危险区时间(s)</th>
          <th>近碰撞次数</th><th>最近距离(m)</th><th>指令平滑度</th><th>错误场次</th>
        </tr></thead>
        <tbody>{''.join(body)}</tbody>
      </table>
    </section>
    """


def _matches_table(result: TournamentResult, out_dir: Path, limit: int = 200) -> str:
    rows = sorted(result.matches, key=lambda m: int(m.get("index", 0)))
    body = []
    for match in rows[:limit]:
        rounds = "、".join(str(r.get("outcome")) for r in match.get("rounds") or ())
        winner = match.get("winner_key") or ("平局" if match.get("winner") is None else "—")
        replay_path = match.get("replay_path")
        replay = ""
        if replay_path:
            href = _replay_href(result, out_dir, str(replay_path))
            replay = f'<a href="{_esc(href)}">回放</a>'
        error = str(match.get("error") or "")
        status = "❌ " + _esc(error[:80]) if error else ""
        body.append(
            "<tr>"
            f"<td class='num'>{_esc(match.get('index'))}</td>"
            f"<td>{_esc(match.get('a_name') or match.get('a_key'))} vs "
            f"{_esc(match.get('b_name') or match.get('b_key'))}</td>"
            f"<td>{_esc(match.get('arena_id'))}</td>"
            f"<td class='num'>{_esc(match.get('seed'))}</td>"
            f"<td>{_esc(match.get('sensor_a'))}/{_esc(match.get('sensor_b'))}</td>"
            f"<td class='num'>{_fmt((match.get('score') or [0, 0])[0], 1)} : "
            f"{_fmt((match.get('score') or [0, 0])[1], 1)}</td>"
            f"<td>{_esc(winner)}</td>"
            f"<td class='small'>{_esc(rounds)}</td>"
            f"<td class='num'>{_fmt(match.get('elapsed_s'), 2)}</td>"
            f"<td>{_esc(status)}</td>"
            f"<td>{replay}</td>"
            "</tr>"
        )
    note = ""
    if len(rows) > limit:
        note = f'<p class="muted">表格仅显示前 {limit} 场（共 {len(rows)} 场），完整数据见 matches.csv。</p>'
    return f"""
    <section>
      <h2>对局明细</h2>
      {note}
      <div class="scroll"><table class="data compact">
        <thead><tr><th>#</th><th>对阵</th><th>场地</th><th>种子</th><th>感知(A/B)</th>
        <th>比分</th><th>胜者</th><th>回合结局</th><th>耗时(s)</th><th>错误</th><th>回放</th></tr></thead>
        <tbody>{''.join(body)}</tbody>
      </table></div>
    </section>
    """


def _sensor_section(result: TournamentResult) -> tuple[str, str]:
    rows = _metrics.sensor_robustness(result.per_strategy)
    if not rows:
        return "", ""
    body = "".join(
        "<tr>"
        f"<td>{_esc(row['display_name'])}</td>"
        f"<td>{_esc(row['sensor'])}</td>"
        f"<td class='num'>{_esc(row['matches'])}</td>"
        f"<td class='num'>{_pct(row['win_rate'])}</td>"
        f"<td class='num'>{_fmt(row['avg_score_for'], 2)} : {_fmt(row['avg_score_against'], 2)}</td>"
        "</tr>"
        for row in rows
    )
    section = f"""
    <section>
      <h2>感知难度鲁棒性</h2>
      <p class="muted">按每只狗自己的感知档案分组统计（需要传感器轮换或 sensors 含多种难度）。</p>
      <table class="data compact">
        <thead><tr><th>策略</th><th>感知难度</th><th>场次</th><th>胜率</th><th>平均比分</th></tr></thead>
        <tbody>{body}</tbody>
      </table>
    </section>
    """
    return section, _chart_sensor(rows)


# ---------------------------------------------------------------------------
# HTML 主模板
# ---------------------------------------------------------------------------
_CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 18px 48px; background: #f4f6f8; color: #1f2933;
       font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Segoe UI", sans-serif;
       font-size: 14px; line-height: 1.6; }
main { max-width: 1200px; margin: 0 auto; }
header { background: linear-gradient(135deg, #102a43 0%, #1f4e79 100%); color: #fff;
         border-radius: 12px; padding: 22px 28px; margin-bottom: 20px; }
header h1 { margin: 0 0 6px; font-size: 24px; letter-spacing: 1px; }
header .sub { opacity: .85; font-size: 13px; }
section { background: #fff; border-radius: 10px; padding: 18px 22px; margin-bottom: 18px;
          box-shadow: 0 1px 3px rgba(16,42,67,.08); }
h2 { margin: 4px 0 12px; font-size: 18px; color: #102a43; border-left: 4px solid #1f4e79;
     padding-left: 10px; }
h3 { font-size: 15px; margin: 14px 0 8px; }
p.muted, .muted { color: #616e7c; font-size: 12.5px; }
table { border-collapse: collapse; width: 100%; }
table.data th, table.data td { border-bottom: 1px solid #e4e7eb; padding: 6px 9px; text-align: left;
                               font-size: 13px; }
table.data thead th { background: #f0f4f8; color: #243b53; font-weight: 600;
                      border-bottom: 2px solid #d9e2ec; }
table.data tbody tr:hover { background: #f7fafc; }
table.kv th { width: 130px; color: #486581; text-align: right; padding: 5px 10px 5px 0;
              font-weight: 600; vertical-align: top; }
table.kv td { padding: 5px 18px 5px 0; }
table.data.compact th, table.data.compact td { padding: 4px 7px; font-size: 12.5px; }
table.matrix th, table.matrix td { border: 1px solid #fff; padding: 8px 10px; text-align: center;
                                   font-size: 12.5px; }
table.matrix thead th { background: #f0f4f8; }
table.matrix tbody th { background: #f7fafc; text-align: left; white-space: nowrap; }
.num { text-align: right !important; font-variant-numeric: tabular-nums; white-space: nowrap; }
td.small, .small { font-size: 11.5px; color: #486581; }
td.diag { background: #f4f6f8; color: #9aa5b1; text-align: center; }
.scroll { overflow-x: auto; }
.cards { display: flex; flex-wrap: wrap; gap: 12px; margin: 4px 0 6px; }
.card { flex: 1 1 150px; background: #f7fafc; border: 1px solid #e4e7eb; border-radius: 8px;
        padding: 12px 14px; }
.card .value { font-size: 24px; font-weight: 700; color: #1f4e79; }
.card .label { font-size: 12px; color: #616e7c; }
.chart { display: block; max-width: 100%; height: auto; margin: 8px auto 2px; }
ul.replays { columns: 2; margin: 8px 0; padding-left: 20px; font-size: 13px; }
ul.replays li { margin: 3px 0; break-inside: avoid; }
a { color: #1f6feb; text-decoration: none; }
a:hover { text-decoration: underline; }
.banner { border-radius: 8px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; }
.banner.warn { background: #fff4e5; color: #8a4b08; border: 1px solid #f7c948; }
.banner.ok { background: #e6f6ec; color: #14532d; border: 1px solid #7bd389; }
footer { text-align: center; color: #829ab1; font-size: 12px; margin-top: 26px; }
code { background: #f0f4f8; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
details summary { cursor: pointer; color: #1f6feb; margin: 8px 0; }
@media (max-width: 720px) { body { padding: 12px; } section { padding: 12px; } ul.replays { columns: 1; } }
"""


def report_html(result: TournamentResult, out_dir: str | Path, generated_at: str | None = None) -> str:
    """生成报告 HTML 文本（不写文件；``write_report`` 使用）。"""
    out_path = Path(out_dir)
    generated = generated_at or time.strftime("%Y-%m-%d %H:%M:%S")
    cfg = result.config or {}
    matches = list(result.matches)
    ok_matches = [m for m in matches if not m.get("error")]
    errors = len(matches) - len(ok_matches)
    total_rounds = sum(len(m.get("rounds") or ()) for m in ok_matches)
    round_durations = [
        float(r.get("duration"))
        for m in ok_matches
        for r in (m.get("rounds") or ())
        if r.get("duration") is not None
    ]
    avg_round = (sum(round_durations) / len(round_durations)) if round_durations else None

    charts = {
        "elo": _chart_elo(result.ratings),
        "matrix": _chart_matrix(result.matrix, list(result.ratings.keys()) or list(result.matrix.keys()),
                                {k: str((result.ratings.get(k) or {}).get("display_name") or k)
                                 for k in (list(result.ratings.keys()) or list(result.matrix.keys()))}),
        "outcomes": _chart_outcomes(result.per_strategy),
        "metrics": _chart_metrics(result.per_strategy),
    }
    sensor_html, sensor_chart = _sensor_section(result)
    banner = (
        f'<div class="banner warn">⚠ 有 {errors} 场对局因异常失败（已在明细表中标注），'
        "评分与矩阵只统计有效场次。</div>"
        if errors
        else '<div class="banner ok">✓ 全部对局正常完成。</div>'
    )
    cancelled_banner = (
        '<div class="banner warn">⚠ 本次锦标赛在完成前被取消，以下是已完成场次的部分结果。</div>'
        if result.cancelled
        else ""
    )
    title = "Lite3 机器狗对抗策略锦标赛报告"
    cards = f"""
      <div class="cards">
        <div class="card"><div class="value">{len(matches)}</div><div class="label">已完成对局</div></div>
        <div class="card"><div class="value">{len(result.ratings)}</div><div class="label">参赛策略</div></div>
        <div class="card"><div class="value">{total_rounds}</div><div class="label">总回合数</div></div>
        <div class="card"><div class="value">{_fmt(avg_round, 1)}</div><div class="label">平均回合时长(s)</div></div>
        <div class="card"><div class="value">{_fmt(result.elapsed_s, 1)}</div><div class="label">运行耗时(s)</div></div>
      </div>
    """
    body = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)} · {_esc(result.tournament_id)}</title>
<style>{_CSS}</style>
</head>
<body>
<main>
  <header>
    <h1>{_esc(title)}</h1>
    <div class="sub">锦标赛 ID：{_esc(result.tournament_id or cfg.get("tournament_id"))} ·
      生成时间：{_esc(generated)} ·
      结果目录：{_esc(result.out_dir)}</div>
  </header>
  {banner}{cancelled_banner}
  {_config_section(result, generated)}
  <section>
    <h2>总览</h2>
    {cards}
    {_img_tag(charts["elo"], "Elo 排行")}
  </section>
  {_elo_table(result)}
  <section>
    <h2>胜率矩阵热力图</h2>
    {_img_tag(charts["matrix"], "胜率矩阵热力图")}
  </section>
  {_matrix_table(result)}
  <section>
    <h2>结局分布图</h2>
    {_img_tag(charts["outcomes"], "结局分布")}
  </section>
  {_outcome_table(result)}
  <section>
    <h2>关键指标柱状图</h2>
    {_img_tag(charts["metrics"], "关键指标")}
  </section>
  {_per_strategy_table(result)}
  {sensor_html}
  {f'<section><h2>感知难度鲁棒性图</h2>{_img_tag(sensor_chart, "感知鲁棒性")}</section>' if sensor_chart else ""}
  {_pair_table(result)}
  {_matches_table(result, out_path)}
  {_replays_section(result, out_path)}
  <footer>
    由 Lite3 对抗策略仿真平台 ANALYSIS 层自动生成 ·
    schema {_esc(result.schema_version)} ·
    本页面自包含（图表 base64 内嵌，无外部网络请求），可离线打开/归档。
  </footer>
</main>
</body>
</html>
"""
    return body


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _match_row(match: Mapping[str, Any]) -> dict[str, Any]:
    rounds = match.get("rounds") or []
    metrics = match.get("metrics") or {}
    score = match.get("score") or [0.0, 0.0]
    row: dict[str, Any] = {
        "index": match.get("index"),
        "pair_index": match.get("pair_index"),
        "seed_index": match.get("seed_index"),
        "swapped": match.get("swapped"),
        "a_key": match.get("a_key"),
        "a_name": match.get("a_name"),
        "b_key": match.get("b_key"),
        "b_name": match.get("b_name"),
        "arena_id": match.get("arena_id"),
        "arena_name": match.get("arena_name"),
        "sensor_a": match.get("sensor_a"),
        "sensor_b": match.get("sensor_b"),
        "spawn_mode": match.get("spawn_mode"),
        "rules_id": match.get("rules_id"),
        "seed": match.get("seed"),
        "winner": match.get("winner"),
        "winner_key": match.get("winner_key"),
        "score_a": score[0],
        "score_b": score[1],
        "round_count": len(rounds),
        "outcomes": "|".join(str(r.get("outcome")) for r in rounds),
        "avg_round_duration_s": (
            round(sum(float(r.get("duration") or 0.0) for r in rounds) / len(rounds), 4)
            if rounds else ""
        ),
        "elapsed_s": match.get("elapsed_s"),
        "elapsed_sim_s": match.get("elapsed_sim_s"),
        "error": match.get("error") or "",
        "replay_id": match.get("replay_id") or "",
        "replay_path": match.get("replay_path") or "",
    }
    for side in ("a", "b"):
        dog = metrics.get(side) or {}
        for key in _metrics.DOG_METRIC_KEYS:
            row[f"{side}_{key}"] = dog.get(key, "")
    return row


def _write_matches_csv(result: TournamentResult, path: Path) -> None:
    rows = [_match_row(m) for m in sorted(result.matches, key=lambda m: int(m.get("index", 0)))]
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_csv(result: TournamentResult, path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for key, entry in result.per_strategy.items():
        row: dict[str, Any] = {
            "key": key,
            "display_name": entry.get("display_name", key),
            "description": entry.get("description", ""),
            "rank": (result.ratings.get(key) or {}).get("rank", ""),
            "elo": (result.ratings.get(key) or {}).get("elo", ""),
            "bt_rating": (result.ratings.get(key) or {}).get("bt_rating", ""),
            "matches": entry.get("matches", 0),
            "wins": entry.get("wins", 0),
            "losses": entry.get("losses", 0),
            "draws": entry.get("draws", 0),
            "errors": entry.get("errors", 0),
            "win_rate": entry.get("win_rate", 0.0),
            "expected_score": (result.ratings.get(key) or {}).get("expected_score", ""),
            "elo_ci95": (result.ratings.get(key) or {}).get("elo_ci95", ""),
            "avg_score_for": entry.get("avg_score_for", 0.0),
            "avg_score_against": entry.get("avg_score_against", 0.0),
            "avg_score_diff": entry.get("avg_score_diff", 0.0),
            "rounds": entry.get("rounds", 0),
            "round_win_rate": entry.get("round_win_rate", 0.0),
            "avg_round_duration_s": entry.get("avg_round_duration_s", ""),
        }
        for outcome, count in (entry.get("outcome_counts") or {}).items():
            row[f"outcome_{outcome}"] = count
        for metric_key, value in (entry.get("metric_means") or {}).items():
            row[f"metric_{metric_key}"] = "" if value is None else value
        rows.append(row)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames: list[str] = []
    for row in rows:
        for field_name in row:
            if field_name not in fieldnames:
                fieldnames.append(field_name)
    for row in rows:
        for field_name in fieldnames:
            row.setdefault(field_name, "")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------
def write_report(result: TournamentResult, out_dir: str | Path) -> Path:
    """生成自包含中文 ``report.html`` 及 ``result.json`` / ``matches.csv`` / ``summary.csv``。

    返回 ``report.html`` 路径。重复调用是幂等的（覆盖旧文件）。
    """
    if not isinstance(result, TournamentResult):
        raise TypeError(f"write_report 需要 TournamentResult，得到 {type(result).__name__}")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    generated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    # JSON / CSV
    payload = result.to_dict()
    (target / "result.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 轻量结果：不含 matches，供 Web 大结果浏览/状态轮询使用（避免浏览器加载 1GB+ JSON）
    summary_payload = {key: value for key, value in payload.items() if key != "matches"}
    summary_payload["matches_count"] = len(result.matches)
    summary_payload["matches_truncated"] = True
    summary_payload["full_result_file"] = "result.json"
    (target / "result_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    (target / "config.json").write_text(
        json.dumps(result.config or {}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_matches_csv(result, target / "matches.csv")
    _write_summary_csv(result, target / "summary.csv")

    html_text = report_html(result, target, generated_at=generated_at)
    report_path = target / "report.html"
    report_path.write_text(html_text, encoding="utf-8")
    return report_path


def load_tournament_result(path: str | Path) -> TournamentResult:
    """读取 ``result.json``（也接受锦标赛结果目录）并还原为 TournamentResult。"""
    target = Path(path)
    if target.is_dir():
        candidate = target / "result.json"
        if not candidate.exists():
            raise FileNotFoundError(f"目录中没有 result.json: {target}")
        target = candidate
    if not target.exists():
        raise FileNotFoundError(f"结果文件不存在: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"result.json 顶层必须是对象，得到 {type(data).__name__}")
    return TournamentResult.from_dict(data)

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一键生成示例结果（交付展示用）。

产出到 ``results/demo/``：

* ``tournament/``   一份多策略锦标赛报告（report.html / result.json / *.csv）
* ``showcase.gif``  一段有代表性的对局 GIF
* ``showcase.html`` 自包含回放 HTML（可双击打开）
* ``match_result.json`` 示例对局结果
* ``bugfind/``      一份缺陷搜索报告（最差场景 + 失败类型）
* ``README.txt``    产出清单与复现命令

用法::

    .venv/Scripts/python.exe scripts/generate_examples.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)
DEMO = ROOT / "results" / "demo"

try:  # Windows 控制台默认 GBK，避免打印中文/替换字符时崩溃
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:  # pragma: no cover
    pass


def cli(args: list[str], timeout: float = 1800) -> tuple[int, str]:
    proc = subprocess.run([str(PY), "-m", "lite3_arena", *args], cwd=str(ROOT),
                          capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    try:
        print(out[-2000:])
    except UnicodeEncodeError:  # pragma: no cover
        print(out[-2000:].encode("utf-8", "replace").decode("utf-8", "replace"))
    return proc.returncode, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="小规模（约 1~2 分钟）")
    args = ap.parse_args(argv)
    DEMO.mkdir(parents=True, exist_ok=True)
    log: list[str] = []
    t0 = time.time()

    # 1) 锦标赛
    cfg_path = DEMO / "tournament_config.yaml"
    strategies = [
        ("hold_center", "守中"),
        ("keep_distance", "控距"),
        ("orbit", "环绕"),
        ("bulldoze", "直线压迫"),
        ("feint_bait", "佯攻诱骗"),
        ("herd_edge", "驱赶出界"),
        ("edge_guard", "边界防守"),
        ("pid_chaser", "PID 追踪"),
    ]
    if args.quick:
        strategies = strategies[:4]
    lines = ["strategies:"]
    for sid, name in strategies:
        lines.append(f"  - {{id: {sid}, display_name: {name}}}")
    lines += [
        "arena_ids: [square_3m, circle_4m, lshape, hourglass]" if not args.quick
        else "arena_ids: [square_3m]",
        "seeds_per_pair: %d" % (3 if args.quick else 5),
        "sensors: [ideal, realistic]" if not args.quick else "sensors: [realistic]",
        "rules: official_corrected",
        "spawn: symmetric",
        "seed_base: 2026",
        "max_workers: 0",
        "save_replays: false",
    ]
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, _ = cli(["tournament", "--config", str(cfg_path),
                   "--out", str(DEMO / "tournament")], timeout=3600)
    log.append(f"tournament rc={code}")
    if code != 0:
        print("[warn] 锦标赛未成功，继续其它示例")

    # 2) 展示对局（L 形场地 + 佯攻 vs 绕后，视觉上有变化）
    code, _ = cli([
        "match", "--a", "feint_bait", "--b", "tail_chase",
        "--arena", "lshape", "--seed", "7", "--rounds", "3",
        "--out", str(DEMO / "match"),
        "--gif", str(DEMO / "showcase.gif"),
        "--html", str(DEMO / "showcase.html"),
    ], timeout=600)
    log.append(f"match rc={code}")

    # 3) 缺陷搜索
    code, _ = cli([
        "bugfind", "--victim", "hold_center",
        "--opponents", "bulldoze,herd_edge,feint_bait",
        "--seeds", "3" if args.quick else "5",
        "--out", str(DEMO / "bugfind"),
    ], timeout=1800)
    log.append(f"bugfind rc={code}")

    # 4) 清单
    readme = [
        "Lite3 对抗策略仿真平台 · 示例结果",
        "=" * 46,
        "",
        "1) 锦标赛：results/demo/tournament/report.html（浏览器打开；自包含）",
        "2) 展示对局：showcase.gif / showcase.html / match/match_result.json",
        "3) 缺陷搜索：bugfind/bug_report.json",
        "",
        "复现命令：",
        "  python -m lite3_arena tournament --config results/demo/tournament_config.yaml --out results/demo/tournament",
        "  python -m lite3_arena match --a feint_bait --b tail_chase --arena lshape --seed 7 --rounds 3 "
        "--out results/demo/match --gif results/demo/showcase.gif --html results/demo/showcase.html",
        "  python -m lite3_arena bugfind --victim hold_center --opponents bulldoze,herd_edge,feint_bait "
        "--seeds 5 --out results/demo/bugfind",
        "",
        f"（由 scripts/generate_examples.py 生成，{time.strftime('%Y-%m-%d %H:%M:%S')}）",
        "",
        "生成日志：",
        *[f"  - {x}" for x in log],
    ]
    (DEMO / "README.txt").write_text("\n".join(readme), encoding="utf-8")

    # 5) 汇总关键数字
    report = DEMO / "tournament" / "result.json"
    if report.exists():
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
            ratings = data.get("ratings", {})
            top = sorted(ratings.items(), key=lambda kv: -kv[1].get("elo", 0))[:3]
            print("[demo] Elo top3:", top)
        except Exception as exc:  # pragma: no cover
            print("[demo] 读取锦标赛结果失败:", exc)
    print(f"[demo] 完成，用时 {time.time() - t0:.1f}s，输出目录 {DEMO}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

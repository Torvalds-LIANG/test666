#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""端到端验收脚本（M7）。

按 docs/DESIGN.md 的验收清单自动检查：
  1. 项目文件完整性 / Python 依赖
  2. pytest 全量测试
  3. CLI：doctor / list / selftest / match（含回放与 GIF 导出）/ replay / tournament / bugfind
  4. Web：启动服务 → /api/meta → 场地 CRUD → 实时对局（开始/暂停/单步/结束/回放/导出）→ 锦标赛任务 → 报告下载 → 静态安全
  5. （可选）Edge headless 截图 5 个视图

用法::

    .venv/Scripts/python.exe scripts/acceptance_check.py [--skip-tests] [--skip-web]
        [--skip-mujoco] [--screenshots] [--quick]

输出：`results/_accept/acceptance.json` 与终端汇总；退出码 0=全部通过。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():  # pragma: no cover - 非 Windows/无 venv
    PY = Path(sys.executable)
OUT = ROOT / "results" / "_accept"
EDGE = Path(r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")

CHECKS: list[dict] = []


def record(name: str, ok: bool, detail: str = "", skipped: bool = False) -> None:
    status = "SKIP" if skipped else ("PASS" if ok else "FAIL")
    CHECKS.append({"name": name, "status": status, "detail": str(detail)[:2000]})
    print(f"  [{status}] {name}: {detail}")


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n  {title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def run(cmd: list[str], timeout: float = 900, cwd: Path | None = None) -> tuple[int, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run(cmd, cwd=str(cwd or ROOT), capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace", env=env)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except subprocess.TimeoutExpired as exc:
        out = ""
        for stream in (exc.stdout, exc.stderr):
            if stream:
                out += stream if isinstance(stream, str) else stream.decode("utf-8", "replace")
        return 124, out + f"\n[超时 {timeout}s]"


def cli(args: list[str], timeout: float = 900) -> tuple[int, str]:
    return run([str(PY), "-m", "lite3_arena", *args], timeout=timeout)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http(method: str, url: str, body: dict | None = None,
         timeout: float = 60) -> tuple[int, dict[str, str], bytes]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def get_json(url: str, timeout: float = 60):
    code, _, raw = http("GET", url, timeout=timeout)
    if code != 200:
        raise RuntimeError(f"GET {url} -> HTTP {code}: {raw[:300]!r}")
    return json.loads(raw.decode("utf-8"))


def post_json(url: str, body: dict | None = None, timeout: float = 120):
    code, _, raw = http("POST", url, body or {}, timeout=timeout)
    if code not in (200, 201):
        raise RuntimeError(f"POST {url} -> HTTP {code}: {raw[:300]!r}")
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def wait_until(predicate, timeout: float, interval: float = 0.25, desc: str = ""):
    t0 = time.time()
    last_exc: Exception | None = None
    while time.time() - t0 < timeout:
        try:
            if predicate():
                return True
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
        time.sleep(interval)
    if last_exc is not None:
        raise RuntimeError(f"{desc or '等待超时'}（最后一次错误: {last_exc}）")
    return False


def check_file(path: Path, min_size: int = 1) -> bool:
    return path.exists() and path.stat().st_size >= min_size


# ---------------------------------------------------------------------------
# 阶段 1：环境与静态检查
# ---------------------------------------------------------------------------


def phase_env() -> None:
    section("1/6 环境与静态文件")
    required = [
        "lite3_arena/core/types.py", "lite3_arena/core/match.py", "lite3_arena/core/dynamics.py",
        "lite3_arena/core/sensors.py", "lite3_arena/core/rules.py", "lite3_arena/core/replay.py",
        "lite3_arena/strategies/base.py", "lite3_arena/strategies/builtins/__init__.py",
        "lite3_arena/analysis/tournament.py", "lite3_arena/analysis/report.py",
        "lite3_arena/web/server.py", "lite3_arena/web/static/index.html",
        "lite3_arena/cli.py", "README.md", "docs/DESIGN.md",
    ]
    missing = [p for p in required if not (ROOT / p).exists()]
    record("项目文件完整性", not missing, "缺失: " + ", ".join(missing) if missing else "全部存在")

    code, out = run([str(PY), "-c",
                     "import numpy,yaml,matplotlib,PIL,pytest; print('ok')"], timeout=120)
    record("Python 依赖", code == 0 and "ok" in out, out.strip().splitlines()[-1] if out.strip() else "?")

    code, out = cli(["doctor"])
    record("CLI doctor", code == 0, out.strip().splitlines()[-1] if out.strip() else "")

    code, out = run([str(PY), "-c", "import mujoco; print(mujoco.__version__)"], timeout=120)
    record("MuJoCo 可用性", code == 0, out.strip() or "不可用（可选）", skipped=code != 0)

    # Web 3D 资产
    from pathlib import Path as _Path
    model3d = ROOT / "lite3_arena" / "web" / "static" / "models" / "lite3" / "model.json"
    torso = ROOT / "lite3_arena" / "web" / "static" / "models" / "lite3" / "meshes" / "torso.stl"
    three = ROOT / "lite3_arena" / "web" / "static" / "js" / "lib" / "three.module.js"
    ok_3d = model3d.exists() and torso.exists() and three.exists() \
        and model3d.stat().st_size > 5000 and torso.stat().st_size > 500000 \
        and three.stat().st_size > 300000
    record("Web 3D 资产（model/STL/three.js）", ok_3d,
           f"model={model3d.stat().st_size if model3d.exists() else 0}B, "
           f"torso={torso.stat().st_size if torso.exists() else 0}B, "
           f"three={three.stat().st_size if three.exists() else 0}B")
    code, out = run([str(PY), "-c",
        "import math\n"
        "from lite3_arena.core import arenas\n"
        "t = math.pi * 2.5 ** 2\n"
        "assert len(arenas.ARENA_PRESETS) >= 10\n"
        "bad = [a.id for a in arenas.ARENA_PRESETS if abs(a.area - t) / t > 0.01]\n"
        "assert not bad, bad\n"
        "print('all presets area = %.2f m2' % t)"], timeout=120)
    record("预设场地面积统一≈Φ5m 圆", code == 0, out.strip().splitlines()[-1] if out.strip() else "失败")
    import shutil as _shutil
    if _shutil.which("node"):
        code, out = run(["node", "scripts/check_web3d.mjs"], timeout=180)
        tail = " ".join(out.strip().splitlines()[-2:])[-300:]
        record("3D 骨架/网格数值自检（node）", code == 0 and "0 failed" in out, tail)
    else:
        record("3D 骨架/网格数值自检（node）", True, "未安装 node，跳过", skipped=True)


# ---------------------------------------------------------------------------
# 阶段 2：pytest
# ---------------------------------------------------------------------------


def phase_pytest(skip: bool) -> None:
    section("2/6 单元测试（pytest）")
    if skip:
        record("pytest 全量", True, "按参数跳过", skipped=True)
        return
    code, out = run([str(PY), "-m", "pytest", "tests", "-q"], timeout=1800)
    tail = "\n".join([ln for ln in out.strip().splitlines() if ln.strip()][-6:])
    record("pytest 全量", code == 0, tail)


# ---------------------------------------------------------------------------
# 阶段 3：CLI 流程
# ---------------------------------------------------------------------------


def phase_cli(quick: bool) -> None:
    section("3/6 CLI 流程")
    code, out = cli(["list", "all"])
    record("CLI list all", code == 0 and "策略" in out, out.strip().splitlines()[0] if out.strip() else "")

    code, out = cli(["selftest", "--quick"])
    record("CLI selftest --quick", code == 0, out.strip().splitlines()[-1] if out.strip() else "")

    match_out = OUT / "match"
    gif_path = OUT / "demo.gif"
    html_path = OUT / "demo.html"
    code, out = cli(["match", "--a", "hold_center", "--b", "keep_distance",
                     "--arena", "square_3m", "--seed", "3", "--rounds", "1",
                     "--out", str(match_out), "--gif", str(gif_path), "--html", str(html_path)],
                    timeout=300)
    ok = code == 0 and check_file(match_out / "match_result.json", 50)
    record("CLI match + 回放/导出", ok, "" if ok else out[-800:])
    if ok:
        record("match: GIF 生成", check_file(gif_path, 5000), f"{gif_path.stat().st_size} B"
               if gif_path.exists() else "缺失")
        record("match: 回放 HTML 生成", check_file(html_path, 5000),
               f"{html_path.stat().st_size} B" if html_path.exists() else "缺失")

    replays = sorted((ROOT / "results" / "replays").glob("*.json"))
    if replays:
        code, out = cli(["replay", str(replays[-1]), "--html", str(OUT / "replay_export.html")],
                        timeout=120)
        record("CLI replay 导出", code == 0 and check_file(OUT / "replay_export.html", 2000),
               out.strip().splitlines()[-1] if out.strip() else "")
    else:
        record("CLI replay 导出", False, "results/replays/ 下没有回放文件")

    if quick:
        record("CLI tournament", True, "quick 模式跳过", skipped=True)
    else:
        cfg = OUT / "tournament.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(
            "strategies:\n"
            "  - {id: hold_center, display_name: A}\n"
            "  - {id: keep_distance, display_name: B}\n"
            "  - {id: pid_chaser, display_name: C}\n"
            "arena_ids: [square_3m]\n"
            "seeds_per_pair: 1\n"
            "sensors: [ideal]\n"
            "rules: official_corrected\n"
            "spawn: symmetric\n"
            "max_workers: 2\n",
            encoding="utf-8")
        tdir = OUT / "tournament"
        code, out = cli(["tournament", "--config", str(cfg), "--out", str(tdir)], timeout=900)
        ok = code == 0 and check_file(tdir / "result.json", 100)
        record("CLI tournament + 报告", ok and check_file(tdir / "report.html", 1000),
               out.strip().splitlines()[-1] if out.strip() else ("" if ok else out[-800:]))

    if quick:
        record("CLI bugfind", True, "quick 模式跳过", skipped=True)
    else:
        bdir = OUT / "bugfind"
        code, out = cli(["bugfind", "--victim", "hold_center",
                         "--opponents", "keep_distance,pid_chaser", "--seeds", "2",
                         "--out", str(bdir)], timeout=900)
        record("CLI bugfind", code == 0 and check_file(bdir / "bug_report.json", 50),
               out.strip().splitlines()[-1] if out.strip() else "")


# ---------------------------------------------------------------------------
# 阶段 4：Web API 端到端
# ---------------------------------------------------------------------------


def phase_web(quick: bool, screenshots: bool) -> None:
    section("4/6 Web 服务端到端")
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = OUT / "server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(
        [str(PY), "-m", "lite3_arena", "app", "--port", str(port), "--no-browser"],
        cwd=str(ROOT), stdout=log_file, stderr=subprocess.STDOUT, env=env)
    try:
        ok = wait_until(lambda: http("GET", base + "/api/meta", timeout=3)[0] == 200,
                        timeout=60, desc="等待 Web 服务启动")
        record("Web 服务启动", ok, f"{base}")

        meta = get_json(base + "/api/meta")
        record("GET /api/meta", isinstance(meta, dict) and "strategies" in meta,
               f"策略 {len(meta.get('strategies', []))} 个 / 场地 {len(meta.get('arenas', []))} 个")
        n_strat = len(meta.get("strategies", []))
        record("内置策略数量", n_strat >= 14, f"{n_strat}")

        # 场地 CRUD
        try:
            created = post_json(base + "/api/arenas", {
                "name": "验收测试三角场地",
                "polygon": [[-1.0, -0.8], [1.0, -0.8], [0.0, 1.0]],
                "description": "acceptance test",
            })
            aid = created.get("id", "")
            got = get_json(base + f"/api/arenas/{aid}")
            http("DELETE", base + f"/api/arenas/{aid}")
            record("场地 CRUD", bool(aid) and got.get("id") == aid, f"新建 {aid}")
        except Exception as exc:
            record("场地 CRUD", False, str(exc))

        # 实时对局
        body = {
            "arena": {"arena_id": "square_3m"},
            "agents": [
                {"strategy": {"id": "hold_center", "params": {}}, "sensor": "realistic",
                 "display_name": "A"},
                {"strategy": {"id": "keep_distance", "params": {}}, "sensor": "realistic",
                 "display_name": "B"},
            ],
            "rules": {"rounds": 1, "round_seconds": 6.0, "inter_round_seconds": 0.2,
                      "contact_mode": "fault", "boundary_mode": "body",
                      "timeout_outcome": "draw", "sudden_death": False,
                      "max_match_seconds": 60.0},
            "spawn": {"mode": "symmetric", "separation_m": 1.6},
            "seed": 123, "backend": "planar", "speed": 8.0,
        }
        sess = post_json(base + "/api/session", body)
        sid = sess.get("session_id", "")
        record("创建会话", bool(sid), sid)
        if sid:
            post_json(base + f"/api/session/{sid}/control", {"action": "start"})
            snap = get_json(base + f"/api/session/{sid}/state")
            record("开始对局 + 状态", snap.get("status") in ("running", "paused", "match_end"),
                   snap.get("status", ""))

            # SSE 冒烟：对局进行中读取事件
            try:
                sse_ok = _check_sse(base, sid)
                record("SSE 流", sse_ok, "收到 snapshot 事件")
            except Exception as exc:
                record("SSE 流", False, str(exc))

            # 暂停 / 单步
            post_json(base + f"/api/session/{sid}/control", {"action": "pause"})
            snap = get_json(base + f"/api/session/{sid}/state")
            record("暂停", snap.get("status") == "paused", snap.get("status", ""))
            post_json(base + f"/api/session/{sid}/control", {"action": "resume"})

            def finished():
                st = get_json(base + f"/api/session/{sid}/state")
                return st.get("finished") or st.get("status") == "match_end"

            ok = wait_until(finished, timeout=120, interval=0.3, desc="等待比赛结束")
            record("对局跑完", ok)
            result = get_json(base + f"/api/session/{sid}/result")
            record("比赛结果", isinstance(result, dict) and "rounds" in result,
                   f"比分 {result.get('score')}")
            replay = get_json(base + f"/api/session/{sid}/replay")
            record("回放数据", isinstance(replay, dict) and len(replay.get("frames", [])) > 0,
                   f"{len(replay.get('frames', []))} 帧")

            exp = post_json(base + f"/api/session/{sid}/export", {"format": "json"})
            url = exp.get("url", "")
            code, _, _ = http("GET", base + url) if url else (0, {}, b"")
            record("导出文件下载", code == 200, url)

        # 静态页面 / 安全
        code, _, raw = http("GET", base + "/")
        record("首页 HTML", code == 200 and b"<html" in raw.lower(),
               f"HTTP {code}, {len(raw)} B")
        code, _, _ = http("GET", base + "/static/../lite3_arena/cli.py")
        record("静态目录穿越防护", code in (400, 403, 404), f"HTTP {code}")

        # 3D 资产经 HTTP 可达
        try:
            c1, _, r1 = http("GET", base + "/static/models/lite3/model.json")
            c2, _, r2 = http("GET", base + "/static/models/lite3/meshes/torso.stl")
            c3, _, r3 = http("GET", base + "/static/js/lib/three.module.js")
            record("HTTP 3D 资产", c1 == 200 and len(r1) > 5000 and c2 == 200
                   and len(r2) > 500000 and c3 == 200 and len(r3) > 300000,
                   f"model={len(r1)}B torso={len(r2)}B three={len(r3)}B")
        except Exception as exc:
            record("HTTP 3D 资产", False, str(exc))

        # 锦标赛异步任务
        if quick:
            record("Web 锦标赛任务", True, "quick 模式跳过", skipped=True)
        else:
            try:
                t = post_json(base + "/api/tournament", {
                    "strategies": [{"id": "hold_center"}, {"id": "keep_distance"}],
                    "seeds_per_pair": 1, "arena_ids": ["square_3m"],
                    "sensors": ["ideal"], "rules": "official_corrected",
                    "spawn": "symmetric", "max_workers": 2, "save_replays": False,
                }, timeout=60)
                tid = t.get("tournament_id", "")
                record("创建锦标赛任务", bool(tid), tid)

                def t_done():
                    st = get_json(base + f"/api/tournament/{tid}")
                    return st.get("status") in ("done", "error", "cancelled")

                wait_until(t_done, timeout=600, interval=0.5, desc="等待锦标赛")
                st = get_json(base + f"/api/tournament/{tid}")
                record("锦标赛完成", st.get("status") == "done",
                       json.dumps(st.get("progress", {}), ensure_ascii=False))
                code, _, raw = http("GET", base + f"/api/tournament/{tid}/report")
                record("锦标赛报告", code == 200 and b"<html" in raw.lower(),
                       f"HTTP {code}, {len(raw)} B")
            except Exception as exc:
                record("Web 锦标赛任务", False, str(exc))

        if screenshots:
            _take_screenshots(base)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()
        log_file.close()


def _check_sse(base: str, sid: str, timeout: float = 8.0) -> bool:
    req = urllib.request.Request(base + f"/api/session/{sid}/stream",
                                 headers={"Accept": "text/event-stream"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        t0 = time.time()
        buf = b""
        while time.time() - t0 < timeout:
            chunk = r.readline()
            if not chunk:
                break
            buf += chunk
            if b"event:" in buf and b"data:" in buf:
                return True
    return False


def _take_screenshots(base: str) -> None:
    section("5/6 浏览器截图（Edge headless）")
    if not EDGE.exists():
        record("Edge 截图", True, "未找到 Edge，跳过", skipped=True)
        return
    outdir = OUT / "images"
    outdir.mkdir(parents=True, exist_ok=True)
    views = {
        "accept_match.png": "/?mock=1#match",
        "accept_arena.png": "/?mock=1#arena",
        "accept_strategy.png": "/?mock=1#strategy",
        "accept_tournament.png": "/?mock=1#tournament",
        "accept_replay.png": "/?mock=1#replay",
        # 3D 视角（v1.1）：mock 模式自动开一局 + 直接进 3D
        "accept_3d_match.png": "/?mock=1&view3d=1#match",
        "accept_3d_replay.png": "/?mock=1&view3d=1#replay",
    }
    for name, route in views.items():
        path = outdir / name
        code, out = run([str(EDGE), "--headless=new", "--disable-gpu", "--no-sandbox",
                         "--hide-scrollbars", f"--window-size=1600,1000",
                         "--virtual-time-budget=20000",
                         f"--screenshot={path}", base + route], timeout=180)
        ok = path.exists() and path.stat().st_size > 8000
        record(f"截图 {name}", ok, f"{path.stat().st_size} B" if path.exists() else out[-300:])
    # 真实后端 3D：页面有常驻 SSE + rAF，`--virtual-time-budget` 会挂起，改用 CDP（Node 内置 WebSocket）
    path = outdir / "accept_3d_real.png"
    cdp = ROOT / "scripts" / "cdp_screenshot.mjs"
    if shutil.which("node") and cdp.exists():
        code, out = run(["node", str(cdp), "--url",
                         base + "/?view3d=1&autostart=1#match",
                         "--out", str(path), "--wait", "9000"], timeout=180)
        ok = path.exists() and path.stat().st_size > 8000
        no_js_error = '"consoleErrors": []' in out and '"exceptions": []' in out
        record("截图 accept_3d_real.png（CDP + 0 JS error）", bool(ok and no_js_error),
               f"{path.stat().st_size} B；consoleErrors/exceptions=[]"
               if (ok and no_js_error) else out[-500:])
    else:
        record("截图 accept_3d_real.png（CDP）", True, "未安装 node / 缺 CDP 脚本，跳过", skipped=True)


# ---------------------------------------------------------------------------
# 阶段 5：MuJoCo（可选）
# ---------------------------------------------------------------------------


def phase_mujoco(skip: bool) -> None:
    section("5/6 MuJoCo 可选后端")
    if skip:
        record("MuJoCo 后端", True, "按参数跳过", skipped=True)
        return
    code, out = run([str(PY), "-c",
                     "from lite3_arena.mujoco.backend import MuJoCoDynamics; print('ok')"], timeout=120)
    if code != 0:
        record("MuJoCo 后端导入", True, "不可用（可选功能，平台自动降级）", skipped=True)
        return
    record("MuJoCo 后端导入", True, "ok")
    calib = ROOT / "data" / "mujoco_calibration.json"
    code, out = cli(["mujoco", "calibrate"], timeout=900)
    record("MuJoCo 标定", code == 0 and check_file(calib, 20),
           out.strip().splitlines()[-1] if out.strip() else "")
    gif = ROOT / "results" / "mujoco_render" / "showcase.gif"
    code, out = cli(["mujoco", "render"], timeout=600)
    record("MuJoCo 3D 物理渲染导出（GIF）", code == 0 and check_file(gif, 100_000),
           f"{gif.stat().st_size} B" if gif.exists() else (out.strip().splitlines()[-1] if out.strip() else ""))


# ---------------------------------------------------------------------------
# 汇总
# ---------------------------------------------------------------------------


def summary() -> int:
    section("验收汇总")
    passed = sum(1 for c in CHECKS if c["status"] == "PASS")
    failed = [c for c in CHECKS if c["status"] == "FAIL"]
    skipped = sum(1 for c in CHECKS if c["status"] == "SKIP")
    for c in CHECKS:
        if c["status"] != "PASS":
            print(f"  [{c['status']}] {c['name']}: {c['detail']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "acceptance.json").write_text(json.dumps(
        {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": CHECKS,
         "passed": passed, "failed": len(failed), "skipped": skipped},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  通过 {passed} 项，失败 {len(failed)} 项，跳过 {skipped} 项")
    print(f"  明细: {OUT / 'acceptance.json'}")
    return 0 if not failed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="lite3-arena 端到端验收")
    parser.add_argument("--skip-tests", action="store_true", help="跳过 pytest")
    parser.add_argument("--skip-web", action="store_true", help="跳过 Web 端到端")
    parser.add_argument("--skip-mujoco", action="store_true", help="跳过 MuJoCo 标定")
    parser.add_argument("--screenshots", action="store_true", help="额外做浏览器截图")
    parser.add_argument("--quick", action="store_true", help="跳过耗时的锦标赛/bugfind")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        phase_env()
        phase_pytest(args.skip_tests)
        phase_cli(args.quick)
        if args.skip_web:
            record("Web 端到端", True, "按参数跳过", skipped=True)
        else:
            phase_web(args.quick, args.screenshots)
        phase_mujoco(args.skip_mujoco)
    except Exception:  # pragma: no cover - 兜底
        record("验收脚本异常", False, traceback.format_exc()[-2000:])
    return summary()


if __name__ == "__main__":
    sys.exit(main())

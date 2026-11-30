"""锦标赛 / 缺陷搜索异步任务测试。

用**假 CLI 脚本**（不 import 项目包）验证 Web 端的子进程管理：创建、进度轮询、
结果/报告/导出、取消、错误传播、CLI 未就绪降级；另有一条真实 CLI 的端到端测试
（CLI/ANALYSIS 就绪后自动运行，否则跳过）。
"""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from lite3_arena.web.server import close_server, create_server
from lite3_arena.web.sessions import CoreDeps
from lite3_arena.web.tournaments import (
    WEB_MATCH_LIMIT,
    TaskManager,
    _web_result,
    build_cli_argv,
)

# ---------------------------------------------------------------------------
# 假 CLI 脚本（独立进程，只用标准库）
# ---------------------------------------------------------------------------

FAKE_CLI_SCRIPT = r'''
"""假 CLI：供 Web 层测试使用，故意不依赖 lite3_arena 包。"""
import argparse
import json
import pathlib
import sys
import time


def write_progress(path, done, total, status="running", error=None):
    if not path:
        return
    try:
        pathlib.Path(path).write_text(
            json.dumps({"done": int(done), "total": int(total),
                        "status": status, "error": error}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind")
    parser.add_argument("--config", default="")
    parser.add_argument("--victim", default="")
    parser.add_argument("--opponents", default="")
    parser.add_argument("--seeds", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--save-replays", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--progress-file", default="")
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {}
    if args.config and pathlib.Path(args.config).is_file():
        cfg = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    if args.kind == "bugfind":
        bug_cfg = out / "bugfind_config.json"
        if bug_cfg.is_file():
            cfg = json.loads(bug_cfg.read_text(encoding="utf-8"))

    slow = bool(cfg.get("_fake_slow"))
    fail = bool(cfg.get("_fake_fail"))
    total = int(cfg.get("_fake_total", 3))

    for i in range(1, total + 1):
        write_progress(args.progress_file, i, total)
        if slow and i == 1:
            time.sleep(30)
        time.sleep(0.02)

    if fail:
        write_progress(args.progress_file, 1, total, "error", "假 CLI 故意失败")
        print("假 CLI 失败（预期）", file=sys.stderr)
        return 1

    replay_id = "fake_" + out.name + "_r1"
    replays = out / "replays"
    replays.mkdir(parents=True, exist_ok=True)
    replay_payload = {"schema_version": "lite3arena.replay.v1", "replay_id": replay_id,
                      "frames": [], "fps": 30}
    (replays / (replay_id + ".json")).write_text(
        json.dumps(replay_payload, ensure_ascii=False), encoding="utf-8")

    if args.kind == "tournament":
        result = {
            "schema_version": "lite3arena.tournament.v1",
            "config": cfg,
            "matches": [{"index": 0, "strategy_a": "a", "strategy_b": "b",
                         "score": [1, 0], "winner": 0,
                         "replay_id": replay_id,
                         "replay_path": "replays/" + replay_id + ".json"}],
            "ratings": {"a": {"elo": 1210.0}, "b": {"elo": 1190.0}},
            "matrix": {},
            "per_strategy": {},
            "replay_ids": [replay_id],
            "elapsed_s": 0.1,
            "out_dir": str(out),
        }
        (out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")
        (out / "report.html").write_text(
            "<!doctype html><html><body><h1>假锦标赛报告</h1></body></html>",
            encoding="utf-8")
        (out / "matches.csv").write_text("a,b,winner\n", encoding="utf-8")
    elif args.kind == "training":
        result = {
            "schema_version": "lite3arena.training.v1",
            "config": cfg,
            "trainers": cfg.get("trainers", []),
            "trainees": cfg.get("trainees", []),
            "matches": [],
            "per_trainee": {},
            "per_trainer": {},
            "matrix": {},
            "self_play": {},
            "rankings": [],
            "replay_ids": [replay_id],
            "elapsed_s": 0.1,
            "out_dir": str(out),
            "training_id": out.name,
            "total_matches": total,
            "scored_matches": max(0, total - 1),
            "self_matches": 1,
        }
        (out / "result.json").write_text(
            json.dumps(result, ensure_ascii=False), encoding="utf-8")
        (out / "report.html").write_text(
            "<!doctype html><html><body><h1>假训练赛报告</h1></body></html>",
            encoding="utf-8")
        (out / "matches.csv").write_text("a,b,winner\n", encoding="utf-8")
    else:
        report = {"schema_version": "lite3arena.bugreport.v1",
                  "victim": cfg.get("victim"), "worst": [],
                  "replay_ids": [replay_id],
                  "replay_paths": ["replays/" + replay_id + ".json"],
                  "worst_matches": [{"replay_id": replay_id}]}
        (out / "bug_report.json").write_text(
            json.dumps(report, ensure_ascii=False), encoding="utf-8")
        (out / "report.html").write_text(
            "<!doctype html><html><body><h1>假缺陷搜索报告</h1></body></html>",
            encoding="utf-8")

    write_progress(args.progress_file, total, total, "done", None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


# ---------------------------------------------------------------------------
# HTTP 客户端 / 夹具
# ---------------------------------------------------------------------------


class Client:
    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"
        self.port = port

    def request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        timeout: float = 30.0,
        raw: bool = False,
    ) -> tuple[int, Any, Any]:
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + path, data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
                content_type = resp.headers.get("Content-Type", "")
                disposition = resp.headers.get("Content-Disposition", "")
                if raw:
                    return resp.status, {"content_type": content_type,
                                         "disposition": disposition}, body
                return resp.status, {"content_type": content_type,
                                     "disposition": disposition}, _parse(body)
        except urllib.error.HTTPError as exc:
            body = exc.read()
            return exc.code, {"content_type": exc.headers.get("Content-Type", "")}, _parse(body)

    def get(self, path: str, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, payload: Any = None, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("POST", path, payload=payload, **kwargs)


def _parse(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return raw.decode("utf-8", "replace")


def _wait_ready(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health", timeout=0.5
            ) as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.02)
    raise RuntimeError("测试服务器未就绪")


def make_fake_builder(script: Path):
    def builder(kind: str, body: dict[str, Any], config_path: Path,
                out_dir: Path, progress_path: Path) -> list[str]:
        real = build_cli_argv(kind, body, config_path, out_dir, progress_path)
        return [sys.executable, str(script), kind] + real[4:]

    return builder


@pytest.fixture()
def env(tmp_path):
    script = tmp_path / "fake_cli.py"
    script.write_text(FAKE_CLI_SCRIPT, encoding="utf-8")
    from lite3_arena import PROJECT_ROOT

    manager = TaskManager(
        PROJECT_ROOT,
        results_dir=tmp_path / "results",
        cli_argv_builder=make_fake_builder(script),
    )
    server, port = create_server(
        port=0,
        deps=CoreDeps(),
        static_dir=tmp_path / "nostatic",
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
        task_manager=manager,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _wait_ready(port)
    yield Client(port), server, tmp_path
    close_server(server)


def _poll_tournament(client: Client, task_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        status, _headers, data = client.get(f"/api/tournament/{task_id}")
        assert status == 200, data
        last = data
        if data["status"] != "running":
            return data
        time.sleep(0.05)
    raise AssertionError(f"锦标赛任务未在 {timeout}s 内结束，最后一次: {last}")


def _poll_bugfind(client: Client, task_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        status, _headers, data = client.get(f"/api/bugfind/{task_id}")
        assert status == 200, data
        last = data
        if data["status"] != "running":
            return data
        time.sleep(0.05)
    raise AssertionError(f"缺陷搜索任务未在 {timeout}s 内结束，最后一次: {last}")


# ---------------------------------------------------------------------------
# 锦标赛
# ---------------------------------------------------------------------------


def test_tournament_lifecycle(env):
    client, _server, _tmp = env
    body = {
        "strategies": [{"id": "hold_center", "params": {"aggression": 0.5}},
                       {"id": "keep_distance", "display_name": "B"}],
        "seeds_per_pair": 2,
        "arena_ids": ["square_3m"],
        "rules": {"rounds": 1, "round_seconds": 5.0},
        "sensor": "realistic",
        "max_workers": 1,
        "save_replays": False,
        "seed_base": 1000,
    }
    status, _headers, created = client.post("/api/tournament", body)
    assert status == 200
    assert set(created.keys()) == {"tournament_id"}
    task_id = created["tournament_id"]
    assert task_id.startswith("t_")

    final = _poll_tournament(client, task_id)
    assert set(final.keys()) == {
        "tournament_id", "status", "progress", "result", "report_url", "error"
    }
    assert final["tournament_id"] == task_id
    assert final["status"] == "done"
    assert final["error"] is None
    assert final["progress"]["total"] > 0
    assert final["progress"]["done"] == final["progress"]["total"]
    assert final["report_url"] == f"/api/tournament/{task_id}/report"
    result = final["result"]
    assert result and result["schema_version"] == "lite3arena.tournament.v1"
    assert result["ratings"]

    # 报告 HTML
    status, headers, raw = client.get(final["report_url"], raw=True)
    assert status == 200
    assert "text/html" in headers["content_type"]
    text = raw.decode("utf-8", "replace")
    assert "假锦标赛报告" in text

    # JSON 导出
    status, headers, raw = client.get(f"/api/tournament/{task_id}/export?format=json",
                                      raw=True)
    assert status == 200
    assert "application/json" in headers["content_type"]
    assert "attachment" in headers["disposition"]
    assert json.loads(raw.decode("utf-8"))["schema_version"].startswith("lite3arena")

    # CSV 导出
    status, headers, raw = client.get(f"/api/tournament/{task_id}/export?format=csv",
                                      raw=True)
    assert status == 200
    assert "text/csv" in headers["content_type"]
    assert b"a,b,winner" in raw

    # 非法导出格式
    status, _headers, data = client.get(f"/api/tournament/{task_id}/export?format=pdf")
    assert status == 400 and data["error"]["code"] == "bad_request"

    # 取消已完成任务：幂等
    status, _headers, data = client.post(f"/api/tournament/{task_id}/cancel")
    assert status == 200 and data["ok"] is True


def test_task_replays_reachable(env):
    """锦标赛/缺陷搜索保存的回放必须能通过统一 URL 或任务 URL 载入。"""
    client, _server, _tmp = env
    body = {"strategies": ["a", "b"], "seeds_per_pair": 1, "save_replays": True}
    task_id = client.post("/api/tournament", body)[2]["tournament_id"]
    final = _poll_tournament(client, task_id)
    assert final["status"] == "done"
    replay_id = final["result"]["matches"][0]["replay_id"]
    assert replay_id

    # 1) 契约统一 URL（前端现在就用它）
    status, headers, data = client.get(f"/replays/{replay_id}.json")
    assert status == 200, data
    assert "application/json" in headers.get("content_type", "")
    assert data["replay_id"] == replay_id
    # 省略 .json 也可
    assert client.get(f"/replays/{replay_id}")[0] == 200

    # 2) 任务作用域 URL（更明确，也可用）
    status, _headers, data = client.get(
        f"/api/tournament/{task_id}/replays/{replay_id}.json"
    )
    assert status == 200
    assert data["replay_id"] == replay_id

    # 3) /api/meta 的 replays 列表应包含任务保存的回放
    _status, _headers, meta = client.get("/api/meta")
    assert replay_id in {item["replay_id"] for item in meta["replays"]}

    # 4) 回放路径同样防穿越
    for attack in (
        f"/api/tournament/{task_id}/replays/..%2f..%2ftournament_config.json",
        f"/api/tournament/{task_id}/replays/%2e%2e%2fresult.json",
        f"/api/tournament/{task_id}/replays/..%5c..%5cresult.json",
    ):
        status, _headers, data = client.get(attack)
        assert status == 404, f"{attack} 应被阻断，实际 {status}"
        assert data["error"]["code"] == "not_found"

    # 5) 缺陷搜索保存的回放同样可达
    bug_body = {"victim": "hold_center", "opponents": ["keep_distance"], "seeds": 1}
    bug_id = client.post("/api/bugfind", bug_body)[2]["bugfind_id"]
    bug_final = _poll_bugfind(client, bug_id)
    assert bug_final["status"] == "done"
    bug_replay_id = bug_final["report"]["replay_ids"][0]
    status, _headers, data = client.get(f"/replays/{bug_replay_id}.json")
    assert status == 200, data
    assert client.get(f"/api/bugfind/{bug_id}/replays/{bug_replay_id}.json")[0] == 200
    assert client.get(f"/api/bugfind/{bug_id}/replays/nope.json")[0] == 404


def test_tournament_bad_bodies(env):
    client, _server, _tmp = env
    bad_bodies: list[Any] = [
        {},
        {"strategies": []},
        {"strategies": [{"id": "a"}]},  # 至少要 2 个
        {"strategies": ["a", "a"]},  # 重复 id
        {"strategies": ["a", "b"], "seeds_per_pair": 0},
        {"strategies": ["a", "b"], "seeds_per_pair": "x"},
        {"strategies": ["a", "b"], "arena_ids": "square_3m"},
        {"strategies": ["a", "b"], "arena_mode": "bad-mode"},
        {"strategies": ["a", "b"], "max_workers": 999},
        {"strategies": [1, 2]},
    ]
    for body in bad_bodies:
        status, _headers, data = client.post("/api/tournament", body)
        assert status == 400, f"{body} 应返回 400，实际 {status} {data}"
        assert data["error"]["code"] == "bad_request"


def test_tournament_cancel(env):
    client, _server, _tmp = env
    body = {"strategies": ["a", "b"], "seeds_per_pair": 1,
            "_fake_total": 5, "_fake_slow": True}
    status, _headers, created = client.post("/api/tournament", body)
    assert status == 200
    task_id = created["tournament_id"]
    # 等假 CLI 写出第一帧进度
    deadline = time.time() + 10.0
    while time.time() < deadline:
        _status, _headers, data = client.get(f"/api/tournament/{task_id}")
        if data["progress"]["done"] >= 1:
            break
        time.sleep(0.05)
    status, _headers, data = client.post(f"/api/tournament/{task_id}/cancel")
    assert status == 200 and data["ok"] is True
    assert data["status"] in ("cancelled", "running")
    final = _poll_tournament(client, task_id, timeout=10.0)
    assert final["status"] == "cancelled"
    assert final["result"] is None
    status, _headers, data = client.get(f"/api/tournament/{task_id}/report")
    assert status == 409 and data["error"]["code"] == "conflict"


def test_tournament_error_propagation(env):
    client, _server, _tmp = env
    body = {"strategies": ["a", "b"], "seeds_per_pair": 1, "_fake_fail": True}
    task_id = client.post("/api/tournament", body)[2]["tournament_id"]
    final = _poll_tournament(client, task_id, timeout=20.0)
    assert final["status"] == "error"
    assert final["error"] and "假 CLI 故意失败" in final["error"]
    assert final["result"] is None
    status, _headers, data = client.get(f"/api/tournament/{task_id}/report")
    assert status == 409


def test_tournament_not_found(env):
    client, _server, _tmp = env
    status, _headers, data = client.get("/api/tournament/nope")
    assert status == 404 and data["error"]["code"] == "not_found"
    status, _headers, data = client.post("/api/tournament/nope/cancel")
    assert status == 404


def test_cli_unavailable_returns_503(tmp_path):
    server, port = create_server(
        port=0,
        deps=CoreDeps(),
        static_dir=tmp_path / "nostatic",
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
        task_manager=TaskManager(root=tmp_path / "empty-root"),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _wait_ready(port)
        client = Client(port)
        status, _headers, data = client.post(
            "/api/tournament", {"strategies": ["a", "b"]}
        )
        assert status == 503
        assert data["error"]["code"] == "unavailable"
        assert "CLI" in data["error"]["message"]
        status, _headers, data = client.post(
            "/api/bugfind", {"victim": "hold_center"}
        )
        assert status == 503 and data["error"]["code"] == "unavailable"
    finally:
        close_server(server)


# ---------------------------------------------------------------------------
# 缺陷搜索
# ---------------------------------------------------------------------------


def test_bugfind_lifecycle(env):
    client, _server, _tmp = env
    body = {"victim": {"id": "hold_center", "params": {"aggression": 0.3}},
            "opponents": ["keep_distance", {"id": "orbit"}],
            "seeds": 2, "max_workers": 1}
    status, _headers, created = client.post("/api/bugfind", body)
    assert status == 200
    assert set(created.keys()) == {"bugfind_id"}
    task_id = created["bugfind_id"]
    assert task_id.startswith("b_")

    final = _poll_bugfind(client, task_id)
    assert set(final.keys()) == {
        "bugfind_id", "status", "progress", "report", "report_url", "error"
    }
    assert final["status"] == "done"
    assert final["error"] is None
    assert final["report"] and final["report"]["schema_version"].startswith("lite3arena")
    assert final["report_url"] == f"/api/bugfind/{task_id}/report"

    status, headers, raw = client.get(final["report_url"], raw=True)
    assert status == 200
    assert "text/html" in headers["content_type"]
    assert "假缺陷搜索报告" in raw.decode("utf-8", "replace")

    assert client.get("/api/tournament/" + task_id)[0] == 404
    assert client.get("/api/bugfind/nope")[0] == 404


def test_bugfind_bad_bodies(env):
    client, _server, _tmp = env
    for body in (
        {},
        {"victim": ""},
        {"victim": 123},
        {"victim": "hold_center", "opponents": "keep_distance"},
        {"victim": "hold_center", "seeds": 0},
        {"victim": "hold_center", "seeds": "many"},
    ):
        status, _headers, data = client.post("/api/bugfind", body)
        assert status == 400, f"{body} 应返回 400，实际 {status} {data}"
        assert data["error"]["code"] == "bad_request"


# ---------------------------------------------------------------------------
# 真实 CLI 端到端（CLI/ANALYSIS/STRATEGIES 就绪后运行）
# ---------------------------------------------------------------------------


def _real_cli_ready() -> bool:
    from lite3_arena import PROJECT_ROOT

    if not (PROJECT_ROOT / "lite3_arena" / "cli.py").is_file():
        return False
    if importlib.util.find_spec("lite3_arena.analysis.tournament") is None:
        return False
    try:
        from lite3_arena.strategies.base import list_strategies

        ids = {cls.id for cls in list_strategies()}
    except Exception:  # noqa: BLE001
        return False
    return {"hold_center", "keep_distance"} <= ids


@pytest.mark.skipif(not _real_cli_ready(), reason="真实 CLI / ANALYSIS / 策略库尚未就绪")
def test_real_cli_tournament_end_to_end(tmp_path):
    manager = TaskManager(results_dir=tmp_path / "results")
    server, port = create_server(
        port=0,
        static_dir=tmp_path / "nostatic",
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
        task_manager=manager,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _wait_ready(port, timeout=20.0)
        client = Client(port)
        body = {
            "strategies": ["hold_center", "keep_distance"],
            "seeds_per_pair": 1,
            "arena_ids": ["square_3m"],
            "rules": {"rounds": 1, "round_seconds": 3.0},
            "max_workers": 2,
            "seed_base": 3,
            "save_replays": True,
        }
        status, _headers, created = client.post("/api/tournament", body)
        assert status == 200, created
        task_id = created["tournament_id"]
        final = _poll_tournament(client, task_id, timeout=180.0)
        assert final["status"] == "done", final["error"]
        result = final["result"]
        assert result is not None
        assert isinstance(result.get("matches"), list) and result["matches"]
        assert result.get("ratings")
        status, headers, raw = client.get(f"/api/tournament/{task_id}/report", raw=True)
        assert status == 200
        assert "text/html" in headers["content_type"]
        assert len(raw) > 100
        status, _headers, raw = client.get(
            f"/api/tournament/{task_id}/export?format=csv", raw=True
        )
        assert status == 200 and len(raw) > 0
        # save_replays=true：每场回放可通过统一 URL 与任务 URL 载入
        replay_id = result["matches"][0].get("replay_id")
        if replay_id:
            status, _headers, replay = client.get(f"/replays/{replay_id}.json")
            assert status == 200, replay
            assert isinstance(replay.get("frames"), list) and replay["frames"]
            status, _headers, _replay = client.get(
                f"/api/tournament/{task_id}/replays/{replay_id}.json"
            )
            assert status == 200
    finally:
        close_server(server)


@pytest.mark.skipif(not _real_cli_ready(), reason="真实 CLI / ANALYSIS / 策略库尚未就绪")
def test_real_cli_tournament_with_plugin_strategy(tmp_path):
    """Web 锦标赛选择插件策略（example_shadow）时端到端可用（回归 2026-11-22 报错）。"""
    from lite3_arena import PROJECT_ROOT

    if not (PROJECT_ROOT / "plugins" / "strategies" / "example_strategy.py").is_file():
        pytest.skip("示例插件不存在")
    manager = TaskManager(results_dir=tmp_path / "results")
    server, port = create_server(
        port=0,
        static_dir=tmp_path / "nostatic",
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
        task_manager=manager,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        _wait_ready(port, timeout=20.0)
        client = Client(port)
        body = {
            "strategies": ["example_shadow", "hold_center"],
            "seeds_per_pair": 1,
            "arena_ids": ["square_3m"],
            "rules": {"rounds": 1, "round_seconds": 3.0},
            "max_workers": 1,
            "seed_base": 3,
        }
        status, _headers, created = client.post("/api/tournament", body)
        assert status == 200, created
        task_id = created["tournament_id"]
        final = _poll_tournament(client, task_id, timeout=120.0)
        assert final["status"] == "done", final["error"]
        result = final["result"]
        assert result is not None and result.get("matches")
        ratings = result.get("ratings") or {}
        match_ids = {str(m.get("a_id", "")) for m in result["matches"]} | {
            str(m.get("b_id", "")) for m in result["matches"]
        }
        assert "example_shadow" in ratings or "example_shadow" in match_ids
    finally:
        close_server(server)


def test_bugfind_cli_argv_has_separate_sensor_flags(tmp_path: Path):
    """Web 请求的 victim_sensor / opponent_sensor 必须落到 CLI 参数，不能丢。"""
    from lite3_arena.web.tournaments import _normalize_bugfind_body

    body = {
        "victim": "hold_center",
        "opponents": ["keep_distance"],
        "seeds": 1,
        "victim_sensor": "ideal",
        "opponent_sensor": "harsh",
        "arena_ids": ["square_3m"],
        "spawn_modes": ["symmetric"],
    }
    config = _normalize_bugfind_body(body)
    argv = build_cli_argv(
        "bugfind", config, tmp_path / "bugfind_config.json",
        tmp_path, tmp_path / "progress.json",
    )
    assert "--victim-sensor" in argv
    assert argv[argv.index("--victim-sensor") + 1] == "ideal"
    assert "--opponent-sensor" in argv
    assert argv[argv.index("--opponent-sensor") + 1] == "harsh"
    assert argv[argv.index("--arenas") + 1] == "square_3m"
    assert argv[argv.index("--spawn-modes") + 1] == "symmetric"
    with pytest.raises(Exception):
        _normalize_bugfind_body({"victim": "a", "opponents": ["b"], "victim_sensor": 1})


def _poll_training(client: Client, task_id: str, timeout: float = 20.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        status, _headers, data = client.get(f"/api/training/{task_id}")
        assert status == 200, data
        last = data
        if data["status"] != "running":
            return data
        time.sleep(0.05)
    raise AssertionError(f"训练赛任务未在 {timeout}s 内结束，最后一次: {last}")


def test_training_lifecycle(env):
    client, _server, tmp = env
    body = {
        "trainers": ["hold_center", "orbit"],
        "trainees": ["keep_distance"],
        "seeds_per_pair": 2,
        "max_workers": 1,
        "arena_ids": ["square_3m"],
    }
    status, _headers, created = client.post("/api/training", body)
    assert status == 200
    assert set(created.keys()) == {"training_id"}
    task_id = created["training_id"]
    assert task_id.startswith("r_")

    final = _poll_training(client, task_id)
    assert set(final.keys()) == {
        "training_id", "status", "progress", "result", "report_url", "error"
    }
    assert final["status"] == "done"
    assert final["progress"]["total"] >= 1
    assert final["result"]["schema_version"] == "lite3arena.training.v1"
    assert final["report_url"] == f"/api/training/{task_id}/report"

    status, _headers, raw = client.get(final["report_url"], raw=True)
    assert status == 200
    assert "假训练赛报告" in raw.decode("utf-8")
    assert client.get(f"/api/training/{task_id}/export?format=json")[0] == 200
    assert client.get(f"/api/training/{task_id}/export?format=csv")[0] == 200
    assert (tmp / "results" / task_id / "training_config.json").is_file()

    # 训练者/被训练者重叠 / 空列表必须在 API 层拦住
    for bad in (
        {"trainers": [], "trainees": ["a"]},
        {"trainers": ["a"], "trainees": []},
        {"trainers": ["a"], "trainees": ["a"]},
        {"trainers": "a", "trainees": ["b"]},
        {"trainers": ["a"], "trainees": ["b"], "seeds_per_pair": 0},
        {"trainers": ["a"], "trainees": ["b"], "max_workers": 999},
    ):
        status, _headers, data = client.post("/api/training", bad)
        assert status == 400, f"{bad} 应返回 400，实际 {status} {data}"
        assert data["error"]["code"] == "bad_request"


def test_web_result_trims_huge_match_lists():
    matches = [{"index": i} for i in range(WEB_MATCH_LIMIT + 1)]
    trimmed = _web_result({"matches": matches, "ratings": {"a": {}}})
    assert trimmed["matches"] == []
    assert trimmed["matches_count"] == WEB_MATCH_LIMIT + 1
    assert trimmed["matches_truncated"] is True
    assert trimmed["ratings"] == {"a": {}}

    small = {"matches": [{"index": 0}], "ratings": {"a": {}}}
    assert _web_result(small) is small


def test_historical_done_task_is_recovered_from_disk(tmp_path: Path):
    results = tmp_path / "results"
    task_id = "t_20260101_000000_abcdef"
    out = results / task_id
    out.mkdir(parents=True)
    (out / "progress.json").write_text(json.dumps(
        {"done": 3, "total": 3, "status": "done", "error": None}), encoding="utf-8")
    payload = {
        "schema_version": "lite3arena.tournament.v1",
        "config": {"tournament_id": task_id, "strategies": [], "total_matches": 3},
        "matches": [{"index": 1}, {"index": 2}, {"index": 3}],
        "ratings": {"a": {"elo": 1200.0, "matches": 3}},
        "matrix": {},
        "per_strategy": {},
        "replay_ids": [],
        "elapsed_s": 1.5,
    }
    (out / "result.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    (out / "report.html").write_text("<!DOCTYPE html><html>历史报告</html>", encoding="utf-8")

    manager = TaskManager(results_dir=results)
    try:
        task = manager.get(task_id)
        assert task.status == "done" and task.kind == "tournament"
        status = manager.status_dict(task)
        assert status["tournament_id"] == task_id
        assert len(status["result"]["matches"]) == 3
        assert manager.report_file(task_id).read_text(encoding="utf-8") == "<!DOCTYPE html><html>历史报告</html>"
        assert manager.export_file(task_id, "json") == out / "result.json"
    finally:
        manager.close()


def test_task_history_lists_completed_runs(tmp_path: Path):
    results = tmp_path / "results"
    done = results / "t_20260101_000000_done"
    running = results / "t_20260101_000001_running"
    for out, status in ((done, "done"), (running, "running")):
        out.mkdir(parents=True)
        (out / "progress.json").write_text(json.dumps(
            {"done": 3, "total": 3, "status": status}), encoding="utf-8")
    (done / "tournament_config.json").write_text(json.dumps({
        "strategies": [{"id": "a", "display_name": "陪练A"},
                       {"id": "b", "display_name": "陪练B"}],
        "rules": {"rounds": 5},
    }, ensure_ascii=False), encoding="utf-8")
    manager = TaskManager(results_dir=results)
    try:
        tasks = manager.history("tournament")
        assert [t["task_id"] for t in tasks] == ["t_20260101_000000_done"]
        assert tasks[0]["strategy_count"] == 2
        assert tasks[0]["strategy_names"] == ["陪练A", "陪练B"]
        assert tasks[0]["rounds"] == 5
        assert tasks[0]["done"] == 3
    finally:
        manager.close()

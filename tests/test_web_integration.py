"""Web 后端与真实 CORE/STRATEGIES/REPLAY 的集成测试。

这些测试需要 ``lite3_arena.core.match/arenas/profiles/replay`` 与内置策略库就绪；
未就绪时自动跳过（Web 传输层/会话层逻辑已由 mock 引擎测试覆盖）。

覆盖：真实引擎实时对局（加速到 8x）、暂停/单步、真人输入、SSE 真实快照、
result/replay 形状、JSON/GIF/HTML 导出与下载、真实场地 CRUD、并发会话、MuJoCo 降级。
"""
from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from lite3_arena.web.server import close_server, create_server

# ---------------------------------------------------------------------------
# 就绪判断
# ---------------------------------------------------------------------------


def _real_ready() -> bool:
    try:
        import lite3_arena.core.arenas  # noqa: F401
        import lite3_arena.core.match  # noqa: F401
        import lite3_arena.core.profiles  # noqa: F401
        import lite3_arena.core.replay  # noqa: F401
        from lite3_arena.strategies.base import list_strategies
    except Exception:  # noqa: BLE001
        return False
    ids = {cls.id for cls in list_strategies()}
    return {"hold_center", "keep_distance"} <= ids


pytestmark = pytest.mark.skipif(
    not _real_ready(), reason="真实 CORE/STRATEGIES/REPLAY 尚未就绪"
)


# ---------------------------------------------------------------------------
# HTTP 客户端 / 服务器夹具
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
        timeout: float = 60.0,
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
                headers = dict(resp.headers)
                if raw:
                    return resp.status, headers, body
                return resp.status, headers, _parse(body)
        except urllib.error.HTTPError as exc:
            body = exc.read()
            return exc.code, dict(exc.headers), _parse(body)

    def get(self, path: str, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, payload: Any = None, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("POST", path, payload=payload, **kwargs)

    def delete(self, path: str, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("DELETE", path, **kwargs)


def _parse(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return raw.decode("utf-8", "replace")


def _wait_ready(port: int, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health", timeout=0.5
            ) as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.03)
    raise RuntimeError("真实依赖环境下测试服务器未就绪")


@pytest.fixture()
def env(tmp_path):
    # 注意：不覆盖 replays_dir —— 会话回放由 core.replay.save_replay_auto 写入
    # results/replays/，/replays 路由必须指向同一目录才能验证真实下载链路。
    server, port = create_server(
        port=0,
        static_dir=tmp_path / "nostatic",
        exports_dir=tmp_path / "exports",
        docs_dir=tmp_path / "docs",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _wait_ready(port)
    yield Client(port), server, tmp_path
    close_server(server)


def _session_body(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "arena": {"arena_id": "square_3m"},
        "agents": [
            {"strategy": "hold_center", "sensor": "ideal", "display_name": "A"},
            {"strategy": "keep_distance", "sensor": "ideal", "display_name": "B"},
        ],
        "rules": {"rounds": 1, "round_seconds": 2.0, "inter_round_seconds": 0.0},
        "spawn": "symmetric",
        "seed": 42,
        "backend": "planar",
        "speed": 8.0,
    }
    body.update(overrides)
    return body


def _wait_finished(client: Client, session_id: str, timeout: float = 60.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last: dict[str, Any] = {}
    while time.time() < deadline:
        status, _headers, state = client.get(f"/api/session/{session_id}/state")
        assert status == 200, state
        last = state
        if state["finished"]:
            return state
        time.sleep(0.05)
    raise AssertionError(f"真实对局未在 {timeout}s 内结束: {last.get('status')}")


# ---------------------------------------------------------------------------
# /api/meta 真实数据
# ---------------------------------------------------------------------------


def test_meta_real(env):
    client, _server, _tmp = env
    status, _headers, meta = client.get("/api/meta")
    assert status == 200
    assert set(meta.keys()) == {
        "version", "project_root", "strategies", "arenas", "presets", "backends", "replays"
    }
    assert len(meta["arenas"]) >= 8
    arena_ids = {a["id"] for a in meta["arenas"]}
    assert "square_3m" in arena_ids
    strategy_ids = {s["id"] for s in meta["strategies"]}
    assert {"hold_center", "keep_distance", "human"} <= strategy_ids
    assert len(meta["strategies"]) >= 14
    for item in meta["strategies"]:
        assert {"id", "name", "params"} <= set(item.keys())
    presets = meta["presets"]
    assert set(presets.keys()) >= {"robots", "sensors", "rules", "spawns"}
    assert {s["id"] for s in presets["sensors"]} >= {"ideal", "realistic", "harsh"}
    assert meta["backends"]["planar"] is True
    assert isinstance(meta["replays"], list)


# ---------------------------------------------------------------------------
# 真实场地 CRUD
# ---------------------------------------------------------------------------


def test_arenas_crud_real(env):
    client, _server, _tmp = env
    polygon = [[-1.0, 0.0], [0.0, -1.2], [1.3, 0.0], [0.0, 1.1]]
    status, _headers, saved = client.post(
        "/api/arenas",
        {"name": "集成测试菱形", "polygon": polygon, "description": "pytest",
         "tags": ["test"]},
    )
    assert status == 200, saved
    arena_id = saved["id"]
    assert arena_id.startswith("user_")
    try:
        status, _headers, one = client.get(f"/api/arenas/{arena_id}")
        assert status == 200
        assert one["name"] == "集成测试菱形"
        assert math.isclose(one["polygon"][0][0], -1.0, abs_tol=1e-9)
        _status, _headers, listing = client.get("/api/arenas")
        assert arena_id in {a["id"] for a in listing["arenas"]}
        # 预设场地不可删
        status, _headers, data = client.delete("/api/arenas/square_3m")
        assert status == 409 and data["error"]["code"] == "conflict"
    finally:
        status, _headers, data = client.delete(f"/api/arenas/{arena_id}")
        assert status == 200, data
    status, _headers, data = client.get(f"/api/arenas/{arena_id}")
    assert status == 404 and data["error"]["code"] == "not_found"


# ---------------------------------------------------------------------------
# 真实实时对局
# ---------------------------------------------------------------------------


def test_real_session_full_flow(env):
    client, server, _tmp = env
    status, _headers, created = client.post("/api/session", _session_body())
    assert status == 200, created
    assert created["status"] == "ready"
    session_id = created["session_id"]
    assert created["config"]["arena"]["id"] == "square_3m"

    status, _headers, info = client.get(f"/api/session/{session_id}")
    assert status == 200
    assert info["status"] == "ready"
    assert info["human"] is False
    assert info["snapshot"] is not None
    assert "square_3m" == info["config"]["arena"]["id"]

    t0 = time.time()
    status, _headers, result = client.post(
        f"/api/session/{session_id}/control", {"action": "start"}
    )
    assert status == 200 and result["status"] == "running"
    state = _wait_finished(client, session_id)
    elapsed = time.time() - t0
    assert state["status"] == "match_end"
    assert elapsed < 30.0, f"8x 加速下短对局不应耗时 {elapsed:.1f}s"

    status, _headers, match_result = client.get(f"/api/session/{session_id}/result")
    assert status == 200
    assert match_result["schema_version"] == "lite3arena.match.v1"
    assert len(match_result["rounds"]) == 1
    assert set(match_result.keys()) >= {"config", "rounds", "score", "winner", "stats"}
    assert len(match_result["stats"]) > 0

    status, _headers, replay = client.get(f"/api/session/{session_id}/replay")
    assert status == 200
    assert replay["schema_version"] == "lite3arena.replay.v1"
    assert isinstance(replay["frames"], list) and replay["frames"]
    assert replay["fps"] >= 1
    assert replay["result"]["score"] == match_result["score"]
    frame = replay["frames"][0]
    assert {"t", "dogs", "believed", "events"} <= set(frame.keys())
    replay_id = replay["replay_id"]
    assert replay_id

    # 回放文件可下载
    status, _headers, downloaded = client.get(f"/replays/{replay_id}.json")
    assert status == 200
    assert downloaded["replay_id"] == replay_id

    # JSON 导出 + 下载
    status, _headers, exported = client.post(
        f"/api/session/{session_id}/export", {"format": "json"}
    )
    assert status == 200, exported
    assert exported["ok"] is True and exported["url"].startswith("/exports/")
    status, headers, raw = client.get(exported["url"], raw=True)
    assert status == 200
    assert "application/json" in headers.get("Content-Type", "")
    payload = json.loads(raw.decode("utf-8"))
    assert payload["schema_version"] == "lite3arena.replay.v1"
    assert Path(exported["path"]).is_file()


def test_real_session_pause_step_reset(env):
    client, *_ = env
    body = _session_body(rules={"rounds": 1, "round_seconds": 30.0,
                                "inter_round_seconds": 0.0}, speed=1.0)
    session_id = client.post("/api/session", body)[2]["session_id"]
    client.post(f"/api/session/{session_id}/control", {"action": "start"})
    time.sleep(0.2)
    status, _headers, data = client.post(
        f"/api/session/{session_id}/control", {"action": "pause"}
    )
    assert status == 200 and data["status"] == "paused"
    _status, _headers, state = client.get(f"/api/session/{session_id}/state")
    t1 = state["snapshot"]["t"]
    assert t1 > 0
    time.sleep(0.2)
    _status, _headers, state = client.get(f"/api/session/{session_id}/state")
    assert abs(state["snapshot"]["t"] - t1) < 0.05, "暂停后仿真时间不应前进"

    status, _headers, data = client.post(
        f"/api/session/{session_id}/control", {"action": "step", "value": 5}
    )
    assert status == 200 and data["status"] == "paused"
    _status, _headers, state = client.get(f"/api/session/{session_id}/state")
    assert state["snapshot"]["t"] > t1

    status, _headers, data = client.post(
        f"/api/session/{session_id}/control", {"action": "reset"}
    )
    assert status == 200 and data["status"] == "ready"
    _status, _headers, state = client.get(f"/api/session/{session_id}/state")
    assert state["snapshot"]["t"] < 0.1


def test_real_sse_snapshot_stream(env):
    client, *_ = env
    body = _session_body(rules={"rounds": 1, "round_seconds": 30.0,
                                "inter_round_seconds": 0.0}, speed=2.0)
    session_id = client.post("/api/session", body)[2]["session_id"]

    events: list[tuple[str, str]] = []
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            url = client.base + f"/api/session/{session_id}/stream"
            with urllib.request.urlopen(url, timeout=20) as resp:
                event = None
                snapshots = 0
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    text = line.decode("utf-8").rstrip("\r\n")
                    if text.startswith("event: "):
                        event = text[len("event: "):]
                    elif text.startswith("data: "):
                        events.append((event or "", text[len("data: "):]))
                        if event == "snapshot":
                            snapshots += 1
                            if snapshots >= 12:
                                break
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    time.sleep(0.2)
    client.post(f"/api/session/{session_id}/control", {"action": "start"})
    thread.join(timeout=20)
    client.post(f"/api/session/{session_id}/control", {"action": "pause"})
    assert not errors, f"SSE 读取失败: {errors}"
    names = [name for name, _ in events]
    assert "hello" in names
    assert names.count("snapshot") >= 10
    snapshots = [json.loads(data) for name, data in events if name == "snapshot"]
    last = snapshots[-1]
    assert {"t", "status", "dogs", "scores", "believed"} <= set(last.keys())
    assert len(last["dogs"]) == 2
    for dog in last["dogs"]:
        assert len(dog["pos"]) == 2
        assert math.isfinite(dog["pos"][0])


def test_real_human_input(env):
    client, server, _tmp = env
    body = _session_body(
        agents=[
            {"strategy": "human", "sensor": "ideal", "display_name": "真人"},
            {"strategy": "keep_distance", "sensor": "ideal", "display_name": "B"},
        ],
        rules={"rounds": 1, "round_seconds": 30.0, "inter_round_seconds": 0.0},
        speed=1.0,
    )
    session_id = client.post("/api/session", body)[2]["session_id"]
    status, _headers, info = client.get(f"/api/session/{session_id}")
    assert status == 200 and info["human"] is True
    status, _headers, data = client.post(
        f"/api/session/{session_id}/input", {"vx": 0.4, "vy": 0.0, "wz": 0.1}
    )
    assert status == 200 and data == {"ok": True}
    client.post(f"/api/session/{session_id}/control", {"action": "start"})
    time.sleep(0.3)
    client.post(f"/api/session/{session_id}/input", {"vx": -0.2, "vy": 0.1, "wz": -0.2})
    time.sleep(0.1)
    _status, _headers, info = client.get(f"/api/session/{session_id}")
    assert info["status"] in ("running", "paused")
    assert info["human"] is True
    client.post(f"/api/session/{session_id}/control", {"action": "pause"})


def test_real_mujoco_backend(env):
    client, *_ = env
    _status, _headers, meta = client.get("/api/meta")
    body = _session_body(backend="mujoco")
    status, _headers, data = client.post("/api/session", body)
    if meta["backends"]["mujoco"]:
        assert status == 200, data
        session_id = data["session_id"]
        _s, _h, info = client.get(f"/api/session/{session_id}")
        assert info["config"]["backend"] == "mujoco"
    else:
        assert status == 400, data
        assert data["error"]["code"] == "bad_request"
        assert "MuJoCo" in data["error"]["message"] or "mujoco" in data["error"]["message"]


def test_two_real_sessions_concurrently(env):
    client, *_ = env
    body = _session_body(rules={"rounds": 1, "round_seconds": 1.0,
                                "inter_round_seconds": 0.0}, speed=8.0)
    sid_a = client.post("/api/session", body)[2]["session_id"]
    sid_b = client.post("/api/session", body)[2]["session_id"]
    assert client.post(f"/api/session/{sid_a}/control", {"action": "start"})[0] == 200
    assert client.post(f"/api/session/{sid_b}/control", {"action": "start"})[0] == 200
    state_a = _wait_finished(client, sid_a, timeout=60)
    state_b = _wait_finished(client, sid_b, timeout=60)
    assert state_a["status"] == state_b["status"] == "match_end"
    _s, _h, result_a = client.get(f"/api/session/{sid_a}/result")
    _s, _h, result_b = client.get(f"/api/session/{sid_b}/result")
    assert result_a["config"]["seed"] == result_b["config"]["seed"] == 42


def test_real_export_gif_and_html(env):
    client, _server, _tmp = env
    body = _session_body(rules={"rounds": 1, "round_seconds": 1.0,
                                "inter_round_seconds": 0.0}, speed=8.0)
    session_id = client.post("/api/session", body)[2]["session_id"]
    client.post(f"/api/session/{session_id}/control", {"action": "start"})
    _wait_finished(client, session_id, timeout=60)

    status, _headers, exported = client.post(
        f"/api/session/{session_id}/export", {"format": "gif"}
    )
    assert status == 200, exported
    status, headers, raw = client.get(exported["url"], raw=True)
    assert status == 200
    assert "image/gif" in headers.get("Content-Type", "")
    assert raw[:3] == b"GIF"

    status, _headers, exported = client.post(
        f"/api/session/{session_id}/export", {"format": "html"}
    )
    assert status == 200, exported
    status, headers, raw = client.get(exported["url"], raw=True)
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    assert b"<html" in raw.lower()

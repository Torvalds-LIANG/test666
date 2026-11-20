"""Web 传输层测试（不依赖真实物理引擎）。

覆盖：``/api/meta`` 形状、静态文件/MIME/缓存/HEAD、错误 JSON 格式、路径穿越防护、
场地 CRUD（假场地库）、并发请求、端口自动递增、文档路由、优雅关闭。
"""
from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import quote

import pytest

from lite3_arena.core.types import ArenaSpec, RobotProfile, RulesConfig, SensorProfile, SpawnConfig
from lite3_arena.web.server import close_server, create_server
from lite3_arena.web.sessions import CoreDeps

SQUARE = ArenaSpec(
    id="test_square",
    name="测试方形",
    polygon=((-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)),
)


# ---------------------------------------------------------------------------
# 假 CORE 依赖（只为传输层测试提供最小命名空间）
# ---------------------------------------------------------------------------


class FakeArenas:
    def __init__(self) -> None:
        self.items: dict[str, ArenaSpec] = {SQUARE.id: SQUARE}

    def list_arenas(self) -> list[ArenaSpec]:
        return list(self.items.values())

    def get_arena(self, arena_id: str) -> ArenaSpec:
        if arena_id not in self.items:
            raise KeyError(arena_id)
        return self.items[arena_id]

    def save_arena(self, spec: ArenaSpec) -> ArenaSpec:
        if not spec.id.startswith("user_"):
            raise ValueError("用户场地 id 必须以 user_ 开头")
        self.items[spec.id] = spec
        return spec

    def delete_arena(self, arena_id: str) -> None:
        if arena_id not in self.items:
            raise KeyError(arena_id)
        if not arena_id.startswith("user_"):
            raise ValueError("仅允许删除用户自定义场地")
        del self.items[arena_id]


class FakeProfiles:
    def presets_meta(self) -> dict[str, Any]:
        return {
            "robots": [RobotProfile().to_dict()],
            "sensors": [SensorProfile().to_dict()],
            "rules": [RulesConfig().to_dict()],
            "spawns": [SpawnConfig().to_dict()],
        }

    def get_robot(self, value: Any) -> RobotProfile:
        return RobotProfile.from_dict(value) if isinstance(value, dict) else RobotProfile()

    def get_sensor(self, value: Any) -> SensorProfile:
        return SensorProfile.from_dict(value) if isinstance(value, dict) else SensorProfile()

    def get_rules(self, value: Any) -> RulesConfig:
        return RulesConfig.from_dict(value) if isinstance(value, dict) else RulesConfig()

    def get_spawn(self, value: Any) -> SpawnConfig:
        return SpawnConfig.from_dict(value) if isinstance(value, dict) else SpawnConfig()


def make_fake_deps(sessions_ready: bool = False) -> CoreDeps:
    from lite3_arena import strategies as strategies_pkg

    deps = CoreDeps(
        arenas=FakeArenas(),
        profiles=FakeProfiles(),
        strategies=strategies_pkg,
    )
    if sessions_ready:  # pragma: no cover - 本文件不测会话
        deps.match = object()
    return deps


# ---------------------------------------------------------------------------
# 测试 HTTP 客户端 / 服务器夹具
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
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
    ) -> tuple[int, Any, Any]:
        body = data
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + path,
            data=body,
            method=method,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return resp.status, resp.headers, _parse(raw)
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            return exc.code, exc.headers, _parse(raw)

    def get(self, path: str, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, payload: Any = None, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("POST", path, payload=payload, **kwargs)

    def delete(self, path: str) -> tuple[int, Any, Any]:
        return self.request("DELETE", path)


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
        except Exception:  # noqa: BLE001 - 服务尚未 ready
            time.sleep(0.02)
    raise RuntimeError(f"测试服务器未在 {timeout}s 内就绪（端口 {port}）")


def start_server(**kwargs: Any):
    server, port = create_server(port=0, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _wait_ready(port)
    return server, Client(port)


@pytest.fixture()
def static_dir(tmp_path):
    root = tmp_path / "static"
    root.mkdir()
    (root / "index.html").write_text(
        "<!doctype html><html><body><title>Test</title></body></html>", encoding="utf-8"
    )
    (root / "app.js").write_text("console.log('hi');\n", encoding="utf-8")
    (root / "styles.css").write_text("body{color:#fff}\n", encoding="utf-8")
    (root / "js").mkdir()
    (root / "js" / "view.js").write_text("export const x = 1;\n", encoding="utf-8")
    (root / "js" / "app.js").write_text("export const app = 1;\n", encoding="utf-8")
    return root


@pytest.fixture()
def env(tmp_path, static_dir):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "WebAPI说明.md").write_text("# Web API\n", encoding="utf-8")
    server, client = start_server(
        deps=make_fake_deps(),
        static_dir=static_dir,
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=docs,
    )
    yield client, server, tmp_path
    close_server(server)


# ---------------------------------------------------------------------------
# /api/meta
# ---------------------------------------------------------------------------


def test_health_and_meta_shape(env):
    client, _server, _tmp = env
    status, _headers, data = client.get("/api/health")
    assert status == 200
    assert data["ok"] is True
    assert data["api_version"] == "1"

    status, headers, meta = client.get("/api/meta")
    assert status == 200
    assert headers.get_content_type() == "application/json"
    assert set(meta.keys()) == {
        "version", "project_root", "strategies", "arenas", "presets", "backends", "replays"
    }
    assert isinstance(meta["version"], str) and meta["version"]
    assert isinstance(meta["project_root"], str)
    assert isinstance(meta["strategies"], list)
    assert isinstance(meta["arenas"], list) and meta["arenas"][0]["id"] == "test_square"
    assert set(meta["presets"].keys()) >= {"robots", "sensors", "rules", "spawns"}
    assert meta["backends"]["planar"] is True
    assert isinstance(meta["backends"]["mujoco"], bool)
    assert isinstance(meta["backends"]["mujoco_error"], str)
    assert isinstance(meta["replays"], list)


def test_meta_degrades_gracefully_without_core(tmp_path):
    server, client = start_server(
        deps=CoreDeps(),
        static_dir=tmp_path / "nostatic",
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
    )
    try:
        status, _headers, meta = client.get("/api/meta")
        assert status == 200
        assert meta["strategies"] == []
        assert meta["arenas"] == []
        assert meta["backends"]["planar"] is True
        # 核心缺失时相关 API 返回 503 + 中文原因，而不是崩溃
        status, _headers, body = client.get("/api/arenas")
        assert status == 503
        assert body["error"]["code"] == "unavailable"
        assert "CORE" in body["error"]["message"] or "场地" in body["error"]["message"]
        status, _headers, body = client.post(
            "/api/session",
            {"arena": {"arena_id": "test_square"}, "agents": [{"strategy": "hold_center"},
                                                              {"strategy": "keep_distance"}]},
        )
        assert status == 503
        assert body["error"]["code"] == "unavailable"
    finally:
        close_server(server)


# ---------------------------------------------------------------------------
# 静态文件
# ---------------------------------------------------------------------------


def test_root_serves_index(env):
    client, _server, _tmp = env
    status, headers, data = client.get("/")
    assert status == 200
    assert headers.get_content_type() == "text/html"
    assert "no-cache" in headers.get("Cache-Control", "")
    assert "Test" in data


def test_static_files_mime_cache_and_head(env):
    client, _server, _tmp = env
    status, headers, data = client.get("/static/app.js")
    assert status == 200
    assert headers.get_content_type() == "text/javascript"
    assert "max-age=300" in headers.get("Cache-Control", "")
    assert "console.log" in data
    etag = headers.get("ETag")
    assert etag

    # 304（条件请求）
    status, headers, _data = client.get("/static/app.js", headers={"If-None-Match": etag})
    assert status == 304
    assert client.get("/static/styles.css")[1].get_content_type() == "text/css"
    assert client.get("/static/js/view.js")[0] == 200
    # HEAD：有 Content-Length、无 body
    status, headers, data = client.request("HEAD", "/static/app.js")
    assert status == 200
    assert int(headers["Content-Length"]) > 0
    assert data is None or data == ""


def test_static_path_traversal_blocked(env):
    client, _server, _tmp = env
    attacks = [
        "/static/../server.py",
        "/static/..%2f..%2flite3_arena%2fcore%2ftypes.py",
        "/static/%2e%2e/%2e%2e/lite3_arena/web/server.py",
        "/static/..%5c..%5clite3_arena%5cweb%5cserver.py",
        "/static//etc/passwd",
        "/exports/../lite3_arena/web/server.py",
        "/replays/../lite3_arena/web/server.py",
        "/replays/..%2f..%2fserver.py",
    ]
    for attack in attacks:
        status, _headers, body = client.get(attack)
        assert status == 404, f"{attack} 应被阻断，实际 {status}"
        assert isinstance(body, dict) and body["error"]["code"] == "not_found"


def test_root_relative_static_fallback(env):
    """前端 index.html 用相对路径引用资源时，浏览器请求根路径也必须能取到。"""
    client, _server, _tmp = env
    cases = [
        ("/styles.css", "text/css", "body{"),
        ("/app.js", "text/javascript", "console.log"),
        ("/js/app.js", "text/javascript", "export const app"),
        ("/js/view.js", "text/javascript", "export const"),
    ]
    for path, content_type, needle in cases:
        status, headers, data = client.get(path)
        assert status == 200, f"{path} 应 200，实际 {status} {data}"
        assert headers.get_content_type() == content_type
        assert needle in data
        assert "max-age=300" in headers.get("Cache-Control", "")
    # HEAD 同样可用
    status, headers, _data = client.request("HEAD", "/styles.css")
    assert status == 200
    assert int(headers["Content-Length"]) > 0
    # 根路径不存在 → 404 JSON（不能把 index.html 当 JS/CSS 返回）
    status, _headers, body = client.get("/nope.css")
    assert status == 404 and body["error"]["code"] == "not_found"
    status, _headers, body = client.get("/js/nope.js")
    assert status == 404 and body["error"]["code"] == "not_found"
    # 根路径回退也必须防路径穿越
    for attack in (
        "/../lite3_arena/cli.py",
        "/%2e%2e/lite3_arena/cli.py",
        "/..%5clite3_arena%5ccli.py",
        "/js/../../lite3_arena/web/server.py",
    ):
        status, _headers, body = client.get(attack)
        assert status == 404, f"{attack} 应被阻断，实际 {status}"
        assert body["error"]["code"] == "not_found"


def test_static_missing_returns_503(tmp_path):
    server, client = start_server(
        deps=make_fake_deps(),
        static_dir=tmp_path / "no-such-static",
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
    )
    try:
        status, _headers, body = client.get("/")
        assert status == 503
        assert body["error"]["code"] == "unavailable"
        assert "前端" in body["error"]["message"]
        status, _headers, body = client.get("/static/app.js")
        assert status == 503
        assert body["error"]["code"] == "unavailable"
    finally:
        close_server(server)


# ---------------------------------------------------------------------------
# 错误格式 / 方法
# ---------------------------------------------------------------------------


def test_error_envelope_and_methods(env):
    client, _server, _tmp = env
    status, _headers, body = client.get("/api/does-not-exist")
    assert status == 404
    assert body == {"error": {"code": "not_found", "message": body["error"]["message"]}}

    status, headers, body = client.delete("/api/meta")
    assert status == 405
    assert body["error"]["code"] == "bad_request"
    assert "GET" in headers.get("Allow", "")

    status, _headers, body = client.get("/no-such-page")
    assert status == 404
    assert body["error"]["code"] == "not_found"

    # 非法 JSON
    status, _headers, body = client.post("/api/arenas", data=b"{not json")
    assert status == 400
    assert body["error"]["code"] == "bad_request"
    assert "JSON" in body["error"]["message"]

    # 空请求体
    status, _headers, body = client.post("/api/arenas")
    assert status == 400
    assert body["error"]["code"] == "bad_request"

    # 顶层不是 object
    status, _headers, body = client.post("/api/arenas", payload=[1, 2, 3])
    assert status == 400
    assert body["error"]["code"] == "bad_request"


# ---------------------------------------------------------------------------
# 场地 CRUD（假场地库）
# ---------------------------------------------------------------------------


def test_arenas_crud(env):
    client, _server, _tmp = env
    status, _headers, data = client.get("/api/arenas")
    assert status == 200
    assert [a["id"] for a in data["arenas"]] == ["test_square"]

    status, _headers, arena = client.get("/api/arenas/test_square")
    assert status == 200
    assert arena["id"] == "test_square"

    status, _headers, body = client.get("/api/arenas/not-exists")
    assert status == 404 and body["error"]["code"] == "not_found"

    polygon = [[-1.0, -1.0], [1.0, -1.0], [1.2, 0.2], [0.0, 1.5], [-1.2, 0.2]]
    status, _headers, saved = client.post(
        "/api/arenas",
        {"name": "自定义五边形", "polygon": polygon, "description": "单测", "tags": ["custom"]},
    )
    assert status == 200
    assert saved["id"].startswith("user_")
    assert saved["name"] == "自定义五边形"
    assert len(saved["polygon"]) == 5
    assert saved["description"] == "单测"

    # 列表包含新场地
    status, _headers, data = client.get("/api/arenas")
    assert saved["id"] in [a["id"] for a in data["arenas"]]

    # 删除预设场地 → 409
    status, _headers, body = client.delete("/api/arenas/test_square")
    assert status == 409 and body["error"]["code"] == "conflict"

    # 删除自定义场地 → ok
    status, _headers, body = client.delete(f"/api/arenas/{saved['id']}")
    assert status == 200 and body == {"ok": True}
    assert client.get(f"/api/arenas/{saved['id']}")[0] == 404

    # 编辑保存（同一 user_ id 覆盖）
    status, _headers, saved2 = client.post(
        "/api/arenas", {"id": "user_deadbeef", "name": "新", "polygon": polygon}
    )
    assert status == 200 and saved2["id"].startswith("user_")


def test_arena_create_validation(env):
    client, _server, _tmp = env
    cases = [
        {},
        {"name": "", "polygon": [[0, 0], [1, 0], [1, 1]]},
        {"name": "x", "polygon": [[0, 0], [1, 0]]},
        {"name": "x", "polygon": [[0, 0], [1, "a"], [1, 1], [0, 0.5]]},
        {"name": "x", "polygon": [[0, 0], [1, 1], [1, -1], [-1, 1]]},  # 自交（蝴蝶结）
        {"name": "x", "polygon": [[0, 0], [1, 0], [1, 1], [0, 0.5]], "tags": "no"},
        {"name": "x", "polygon": [[0, 0], [1, 0], [1, 1], [0, 0.5]], "description": 5},
    ]
    for payload in cases:
        status, _headers, body = client.post("/api/arenas", payload)
        assert status == 400, f"{payload} 应被拒绝，实际 {status} {body}"
        assert body["error"]["code"] == "bad_request"


# ---------------------------------------------------------------------------
# 文档 / 并发 / 端口
# ---------------------------------------------------------------------------


def test_docs_route(env):
    client, _server, _tmp = env
    status, headers, data = client.get("/docs/" + quote("WebAPI说明.md"))
    assert status == 200
    assert headers.get_content_type() == "text/markdown"
    assert "Web API" in data
    # 只允许 docs 目录内的 .md，且防穿越
    assert client.get("/docs/../DESIGN.md")[0] == 404
    assert client.get("/docs/" + quote("WebAPI说明.md") + "/../../README.md")[0] == 404
    assert client.get("/docs/README.txt")[0] == 404


def test_concurrent_requests(env):
    client, _server, _tmp = env
    results: list[int] = []
    lock = threading.Lock()

    def worker() -> None:
        status, _headers, data = client.get("/api/meta")
        with lock:
            results.append(status if isinstance(data, dict) else -1)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
    assert len(results) == 20
    assert all(status == 200 for status in results)


def _hold_free_port() -> tuple[socket.socket, int, int]:
    """占用一个端口并确认它的下一个端口空闲，返回 (占位 socket, 占用端口, 期望端口)。"""
    for base in range(23500, 24000):
        holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            holder.bind(("127.0.0.1", base))
        except OSError:
            holder.close()
            continue
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", base + 1))
        except OSError:
            probe.close()
            holder.close()
            continue
        probe.close()
        return holder, base, base + 1
    pytest.skip("找不到连续两个空闲端口")


def test_port_auto_increment(tmp_path, static_dir):
    blocker, busy_port, expected_port = _hold_free_port()
    try:
        server, actual = create_server(
            port=busy_port,
            deps=make_fake_deps(),
            static_dir=static_dir,
            exports_dir=tmp_path / "exports",
            replays_dir=tmp_path / "replays",
            docs_dir=tmp_path / "docs",
        )
        try:
            assert actual != busy_port
            assert busy_port < actual <= busy_port + 10
        finally:
            close_server(server)
    finally:
        blocker.close()


def test_close_server_idempotent(tmp_path, static_dir):
    server, _client = start_server(
        deps=make_fake_deps(),
        static_dir=static_dir,
        exports_dir=tmp_path / "exports",
        replays_dir=tmp_path / "replays",
        docs_dir=tmp_path / "docs",
    )
    close_server(server)
    close_server(server)  # 重复关闭不应抛异常/挂起

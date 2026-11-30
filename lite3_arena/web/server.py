"""Lite3 对抗策略仿真平台 · 本地 Web HTTP/SSE 服务（纯标准库）。

启动::

    python -m lite3_arena app [--host 127.0.0.1] [--port 8765] [--no-browser]

或::

    from lite3_arena.web.server import serve
    serve(host="127.0.0.1", port=8765, open_browser=True)

测试::

    from lite3_arena.web.server import create_server, close_server
    server, port = create_server(port=0)   # 随机端口
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ...
    close_server(server)

HTTP API 契约见 ``docs/DESIGN.md`` §10.2/§10.2.1（冻结）与 ``docs/WebAPI说明.md``。
错误响应统一为 ``{"error":{"code","message"}}``，其中
``code ∈ bad_request|not_found|conflict|internal|unavailable``。

本模块只依赖标准库 + 项目内 ``lite3_arena`` 包；CORE/ANALYSIS 模块通过
:mod:`lite3_arena.web.sessions` / :mod:`lite3_arena.web.tournaments` 惰性导入，
缺失时相关 API 返回 503 并给出中文原因，**不会导致服务无法启动**。
"""
from __future__ import annotations

import email.utils
import json
import logging
import mimetypes
import os
import queue
import socket
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, unquote, urlsplit

from lite3_arena import DOCS_DIR, PROJECT_ROOT, RESULTS_DIR, __version__
from lite3_arena.web.sessions import (
    HEARTBEAT_S,
    MAX_SESSIONS,
    SPEED_MAX,
    SPEED_MIN,
    SSE_QUEUE_SIZE,
    BackendUnavailableError,
    ConfigError,
    CoreDeps,
    CoreUnavailableError,
    MatchSession,
    SessionExportError,
    SessionLimitError,
    SessionManager,
    SessionStateError,
    WebSessionError,
    load_plugin_strategies,
    resolve_core_deps,
)
from lite3_arena.web.tournaments import TaskError, TaskManager

__all__ = [
    "ApiError",
    "WebApp",
    "ArenaHTTPServer",
    "create_server",
    "close_server",
    "serve",
    "DEFAULT_PORT",
    "PORT_CANDIDATE_COUNT",
]

_LOG = logging.getLogger("lite3_arena.web")

#: 默认端口；被占用时自动 +1 尝试
DEFAULT_PORT = 8765
#: 端口自动递增尝试次数（8765..8775）
PORT_CANDIDATE_COUNT = 11
#: 请求体上限（配置 JSON 很小；8 MB 足够）
MAX_BODY_BYTES = 8 * 1024 * 1024
#: 冻结错误码集合（DESIGN §10.2.1）
ERROR_CODES = frozenset({"bad_request", "not_found", "conflict", "internal", "unavailable"})
#: Web API 版本（与 app 版本独立，便于前端兼容判断）
WEB_API_VERSION = "1"

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".gz": "application/gzip",
}


# ---------------------------------------------------------------------------
# 错误
# ---------------------------------------------------------------------------


class ApiError(Exception):
    """带 HTTP 状态与冻结错误码的业务异常。"""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = code if code in ERROR_CODES else (
            "internal" if status >= 500 else "bad_request"
        )
        self.message = str(message)
        self.headers = dict(headers or {})

    def payload(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message}}


def _map_session_error(exc: BaseException) -> ApiError:
    if isinstance(exc, ConfigError):
        return ApiError(400, "bad_request", str(exc))
    if isinstance(exc, BackendUnavailableError):
        return ApiError(400, "bad_request", str(exc))
    if isinstance(exc, SessionStateError):
        return ApiError(409, "conflict", str(exc))
    if isinstance(exc, SessionLimitError):
        return ApiError(503, "unavailable", str(exc))
    if isinstance(exc, (CoreUnavailableError, SessionExportError)):
        return ApiError(503, "unavailable", str(exc))
    return ApiError(500, "internal", f"{type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# 安全路径拼接 / 小工具
# ---------------------------------------------------------------------------


def _safe_join(root: Path, rel: str) -> Path | None:
    """把相对路径安全地拼到 ``root`` 下；检测路径穿越（``..``/绝对路径/盘符）。

    返回 ``None`` 表示路径非法（调用方应返回 404/403，避免泄漏目录结构）。
    """
    text = str(rel).replace("\\", "/").strip()
    if not text or "\x00" in text or text.startswith("/"):
        return None
    parts: list[str] = []
    for part in text.split("/"):
        if part in ("", "."):
            continue
        if part == ".." or ":" in part:
            return None
        parts.append(part)
    if not parts:
        return None
    try:
        root_resolved = root.resolve(strict=False)
        target = root_resolved.joinpath(*parts).resolve(strict=False)
        target.relative_to(root_resolved)
    except (OSError, ValueError):
        return None
    return target


def _content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".gz" and path.name.lower().endswith(".json.gz"):
        return "application/gzip"
    if suffix in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[suffix]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _iso(ts: float | None) -> str:
    if not ts:
        return ""
    try:
        return time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(ts))
    except Exception:  # pragma: no cover
        return ""


def _print(text: str = "") -> None:
    try:
        print(text)
    except UnicodeEncodeError:  # pragma: no cover - 极端终端编码
        print(text.encode("utf-8", "replace").decode("utf-8", "replace"))


def _json_bytes(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# MuJoCo 可用性探测（缓存，避免每次 /api/meta 都 import mujoco）
# ---------------------------------------------------------------------------

_mujoco_status: tuple[bool, str] | None = None
_mujoco_lock = threading.Lock()


def detect_mujoco(root: Path | None = None) -> tuple[bool, str]:
    """返回 ``(available, error_message)``。"""
    global _mujoco_status
    with _mujoco_lock:
        if _mujoco_status is not None:
            return _mujoco_status
        project_root = Path(root) if root is not None else PROJECT_ROOT
        backend_file = project_root / "lite3_arena" / "mujoco" / "backend.py"
        try:
            import mujoco  # noqa: F401  # 可选依赖
        except Exception as exc:  # noqa: BLE001
            _mujoco_status = (
                False,
                "未安装 mujoco（可选依赖；pip install mujoco 后可用）: "
                f"{type(exc).__name__}: {exc}",
            )
            return _mujoco_status
        if not backend_file.is_file():
            _mujoco_status = (False, "缺少 MuJoCo 后端实现 lite3_arena/mujoco/backend.py")
            return _mujoco_status
        try:
            import importlib

            importlib.import_module("lite3_arena.mujoco.backend")
        except Exception as exc:  # noqa: BLE001
            _mujoco_status = (
                False,
                f"MuJoCo 后端导入失败: {type(exc).__name__}: {exc}",
            )
            return _mujoco_status
        _mujoco_status = (True, "")
        return _mujoco_status


# ---------------------------------------------------------------------------
# Web 应用（路由处理逻辑与 HTTP 传输解耦，便于测试）
# ---------------------------------------------------------------------------


class WebApp:
    """Web 服务应用对象：持有依赖、会话管理器、任务管理器与静态目录。"""

    def __init__(
        self,
        *,
        root: str | Path | None = None,
        deps: CoreDeps | None = None,
        static_dir: str | Path | None = None,
        exports_dir: str | Path | None = None,
        replays_dir: str | Path | None = None,
        docs_dir: str | Path | None = None,
        task_manager: TaskManager | None = None,
        cli_argv_builder: Callable[..., list[str]] | None = None,
        max_sessions: int = MAX_SESSIONS,
        finished_ttl: float | None = None,
    ) -> None:
        self.root = Path(root) if root is not None else PROJECT_ROOT
        self.deps: CoreDeps = deps if deps is not None else resolve_core_deps()
        self.static_dir = (
            Path(static_dir) if static_dir is not None
            else Path(__file__).resolve().parent / "static"
        )
        self.exports_dir = (
            Path(exports_dir) if exports_dir is not None
            else self.root / "exports"
        )
        self._replays_dir_override = Path(replays_dir) if replays_dir is not None else None
        self.docs_dir = Path(docs_dir) if docs_dir is not None else self.root / "docs"
        self.sessions = SessionManager(
            self.deps,
            exports_dir=self.exports_dir,
            max_sessions=max_sessions,
            **({} if finished_ttl is None else {"finished_ttl": float(finished_ttl)}),
        )
        if task_manager is not None:
            self.tasks = task_manager
        else:
            self.tasks = TaskManager(self.root, cli_argv_builder=cli_argv_builder)
        self.plugin_info = load_plugin_strategies(self.deps)
        self.started_at = time.time()
        self._mujoco = detect_mujoco(self.root)

    # -- 路径/能力 ---------------------------------------------------------

    @property
    def replays_dir(self) -> Path:
        if self._replays_dir_override is not None:
            return self._replays_dir_override
        return self.deps.replays_dir()

    def static_ready(self) -> bool:
        return (self.static_dir / "index.html").is_file()

    @property
    def mujoco_available(self) -> bool:
        return bool(self._mujoco[0])

    @property
    def mujoco_error(self) -> str:
        return self._mujoco[1] or ""

    # -- /api/meta --------------------------------------------------------

    def meta(self) -> dict[str, Any]:
        """``GET /api/meta`` 响应体（形状冻结，见 DESIGN §10.2.1）。"""
        strategies: list[Any] = []
        if self.deps.strategies is not None:
            try:
                classes = self.deps.strategies.list_strategies()
                strategies = [self.deps.strategies.strategy_meta(c) for c in classes]
            except Exception:  # noqa: BLE001 - 元数据失败不应 500
                _LOG.exception("读取策略元数据失败")
                strategies = []

        arenas: list[Any] = []
        if self.deps.arenas is not None:
            try:
                arenas = [a.to_dict() for a in self.deps.arenas.list_arenas()]
            except Exception:  # noqa: BLE001
                _LOG.exception("读取场地列表失败")
                arenas = []

        presets: dict[str, Any] = {"robots": [], "sensors": [], "rules": [], "spawns": []}
        if self.deps.profiles is not None:
            try:
                meta = self.deps.profiles.presets_meta()
                if isinstance(meta, dict):
                    presets = meta
            except Exception:  # noqa: BLE001
                _LOG.exception("读取预设档案失败")

        mujoco_ok, mujoco_error = self._mujoco
        return {
            "version": __version__,
            "project_root": str(self.root),
            "strategies": strategies,
            "arenas": arenas,
            "presets": presets,
            "backends": {
                "planar": True,
                "mujoco": bool(mujoco_ok),
                "mujoco_error": mujoco_error or "",
            },
            "replays": self._replays_meta(),
        }

    def _replays_meta(self) -> list[dict[str, Any]]:
        """扫描回放目录（含锦标赛/缺陷搜索保存的回放），给前端"回放列表"用。"""
        entries: list[tuple[float, dict[str, Any]]] = []
        seen: set[str] = set()
        for directory in self.replay_search_dirs():
            try:
                if not directory.is_dir():
                    continue
                paths = list(directory.glob("*.json"))
            except OSError:  # pragma: no cover
                continue
            for path in paths:
                replay_id = path.stem
                if replay_id in seen:
                    continue
                seen.add(replay_id)
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append(
                    (
                        stat.st_mtime,
                        {
                            "replay_id": replay_id,
                            "created_at": _iso(stat.st_mtime),
                            "path": str(path),
                        },
                    )
                )
        entries.sort(key=lambda item: item[0], reverse=True)
        return [item for _mtime, item in entries[:200]]

    def replay_search_dirs(self) -> list[Path]:
        """回放搜索目录（按优先级）：结果回放目录、任务回放目录、历史任务目录。"""
        dirs: list[Path] = []
        seen: set[str] = set()

        def add(path: Any) -> None:
            try:
                candidate = Path(path)
            except (TypeError, ValueError):
                return
            try:
                key = str(candidate.resolve(strict=False))
            except OSError:  # pragma: no cover
                key = str(candidate)
            if key in seen:
                return
            seen.add(key)
            dirs.append(candidate)

        add(self.replays_dir)
        try:
            for task_dir in self.tasks.replay_dirs():
                add(task_dir)
        except Exception:  # noqa: BLE001 - 任务管理器不可用不应影响回放列表
            pass
        results_root = self.root / "results"
        try:
            if results_root.is_dir():
                for task_dir in results_root.iterdir():
                    if task_dir.is_dir():
                        candidate = task_dir / "replays"
                        if candidate.is_dir():
                            add(candidate)
        except OSError:  # pragma: no cover
            pass
        return dirs

    # -- 关闭 -------------------------------------------------------------

    def close(self) -> None:
        try:
            self.sessions.close()
        except Exception:  # pragma: no cover
            _LOG.warning("关闭会话管理器失败", exc_info=True)
        try:
            self.tasks.close()
        except Exception:  # pragma: no cover
            _LOG.warning("关闭任务管理器失败", exc_info=True)


# ---------------------------------------------------------------------------
# HTTP 服务器
# ---------------------------------------------------------------------------


class ArenaHTTPServer(ThreadingHTTPServer):
    """多线程 HTTP 服务器；``app`` 属性供 handler 访问。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        app: WebApp,
    ) -> None:
        self.app = app
        self._started_serving = False
        super().__init__(server_address, handler_class)

    def server_bind(self) -> None:  # pragma: no cover - 简单覆盖
        # 跳过 HTTPServer.server_bind 里的 socket.getfqdn（Windows 上可能卡数百 ms）
        import socketserver

        socketserver.TCPServer.server_bind(self)
        self.server_name = "lite3-arena"
        self.server_port = self.server_address[1]

    def serve_forever(self, poll_interval: float = 0.25) -> None:
        self._started_serving = True
        try:
            super().serve_forever(poll_interval=poll_interval)
        finally:
            self._started_serving = False


def _candidate_ports(port: int) -> list[int]:
    """生成候选端口：0 = 随机端口；默认 8765..8775 自动 +1。"""
    if port == 0:
        return [0]
    start = int(port)
    if start < 0 or start > 65535:
        raise ValueError(f"端口非法: {port}")
    if start <= 65535 - (PORT_CANDIDATE_COUNT - 1):
        return [start + i for i in range(PORT_CANDIDATE_COUNT)]
    return [65535]


def create_server(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    *,
    open_browser: bool = False,
    deps: CoreDeps | None = None,
    app: WebApp | None = None,
    static_dir: str | Path | None = None,
    exports_dir: str | Path | None = None,
    replays_dir: str | Path | None = None,
    docs_dir: str | Path | None = None,
    cli_argv_builder: Callable[..., list[str]] | None = None,
    task_manager: TaskManager | None = None,
    max_sessions: int = MAX_SESSIONS,
    finished_ttl: float | None = None,
) -> tuple[ArenaHTTPServer, int]:
    """创建（未启动的）HTTP 服务器与 **实际绑定的端口**。

    ``port=0`` → 让操作系统分配随机端口（测试用）。
    默认端口被占用时自动 +1 尝试（8765..8775）；全部占用则抛 :class:`OSError`。
    """
    if app is None:
        app = WebApp(
            deps=deps,
            static_dir=static_dir,
            exports_dir=exports_dir,
            replays_dir=replays_dir,
            docs_dir=docs_dir,
            task_manager=task_manager,
            cli_argv_builder=cli_argv_builder,
            max_sessions=max_sessions,
            finished_ttl=finished_ttl,
        )
    candidates = _candidate_ports(int(port))
    last_error: OSError | None = None
    for candidate in candidates:
        try:
            server = ArenaHTTPServer((host, candidate), RequestHandler, app)
        except OSError as exc:
            last_error = exc
            continue
        actual = int(server.server_address[1])
        _LOG.info("HTTP 服务已绑定 %s:%s（请求端口 %s）", host, actual, port)
        return server, actual
    message = (
        f"无法绑定端口（尝试 {candidates[0]}..{candidates[-1]}）：{last_error}"
        if len(candidates) > 1
        else f"无法绑定端口 {candidates[0]}：{last_error}"
    )
    raise OSError(message)


def close_server(server: ArenaHTTPServer) -> None:
    """优雅关闭服务器（停止接受请求 → 关闭会话/子进程任务）。

    注意：``ThreadingHTTPServer.shutdown()`` 只有在 ``serve_forever()`` 正在运行时才能
    调用（否则会永久阻塞等待一个永远不会 set 的 Event）。因此这里根据
    ``_started_serving`` 标记决定是否调用。
    """
    if getattr(server, "_started_serving", False):
        try:
            server.shutdown()
        except Exception:  # pragma: no cover - 可能已在退出流程
            pass
    try:
        server.server_close()
    except Exception:  # pragma: no cover
        _LOG.warning("关闭 HTTP socket 失败", exc_info=True)
    app = getattr(server, "app", None)
    if app is not None:
        try:
            app.close()
        except Exception:  # pragma: no cover
            _LOG.warning("关闭 Web 应用失败", exc_info=True)


def _setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def serve(
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
) -> int:
    """启动 Web 服务（阻塞直到 Ctrl+C / 服务器关闭）。返回进程退出码。"""
    _setup_logging()
    try:
        server, actual_port = create_server(host, port, open_browser=open_browser)
    except OSError as exc:
        _print(f"[错误] {exc}")
        return 2
    app = server.app
    if host in ("0.0.0.0", "::"):
        display_host = "127.0.0.1"
    else:
        display_host = host
    url = f"http://{display_host}:{actual_port}/"
    _print("=" * 64)
    _print(f"  Lite3 对抗策略仿真平台  v{__version__}  ·  Web 服务")
    _print(f"  地址: {url}")
    try:
        n_strategies = len(app.deps.strategies.list_strategies()) if app.deps.strategies else 0
    except Exception:  # pragma: no cover
        n_strategies = 0
    try:
        n_arenas = len(app.deps.arenas.list_arenas()) if app.deps.arenas else 0
    except Exception:  # pragma: no cover
        n_arenas = 0
    _print(f"  策略: {n_strategies} 个    场地: {n_arenas} 个    "
           f"回放: {len(app._replays_meta())} 个")
    _print(f"  CLI 工具: {'就绪' if app.tasks.cli_ready() else '未就绪（锦标赛不可用）'}"
           f"    MuJoCo: {'可用' if app.mujoco_available else '不可用'}")
    if not app.static_ready():
        _print("  [提示] 前端静态资源尚未就绪（缺少 lite3_arena/web/static/index.html），"
               "浏览器打开 / 会返回 503 提示。")
    if not app.deps.sessions_ready:
        missing = ", ".join(app.deps.missing()) or "核心模块"
        _print(f"  [警告] 实时对局不可用：缺少 {missing}（详见日志）")
    errors = app.deps.errors
    if errors:
        for name, err in errors.items():
            _print(f"  [警告] 依赖 {name} 导入失败: {err}")
    if app.plugin_info.get("errors"):
        _print(f"  [警告] {len(app.plugin_info['errors'])} 个策略插件加载失败（详见日志）")
    _print("  Ctrl+C 退出")
    _print("=" * 64)

    _LOG.info("Web 服务启动: %s", url)
    if open_browser:
        timer = threading.Timer(0.5, _open_browser_safe, args=(url,))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:  # pragma: no cover - 交互式退出
        _print("\n[退出] 收到 Ctrl+C，正在关闭 ...")
    finally:
        close_server(server)
        _LOG.info("Web 服务已关闭")
    return 0


def _open_browser_safe(url: str) -> None:  # pragma: no cover - 依赖桌面环境
    try:
        webbrowser.open(url)
    except Exception:
        _LOG.warning("自动打开浏览器失败，请手动访问 %s", url)


# ---------------------------------------------------------------------------
# 请求处理
# ---------------------------------------------------------------------------


class RequestHandler(BaseHTTPRequestHandler):
    """极简路由：``/api/*`` JSON + SSE；``/``/``/static/*`` 静态；``/replays``/``/exports`` 下载。"""

    server_version = f"Lite3Arena/{__version__}"
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # -- 通用 -------------------------------------------------------------

    @property
    def app(self) -> WebApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # 默认访问日志太吵；统一在 _dispatch 里按需记录
        _LOG.debug("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch("DELETE")

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch("PUT")

    def do_OPTIONS(self) -> None:  # noqa: N802
        # 本地同源应用不需要 CORS；统一返回 405 + 错误 JSON
        self._dispatch("OPTIONS")

    def _dispatch(self, method: str) -> None:
        started = time.perf_counter()
        self._head = method == "HEAD"
        self._responded = False
        self._status = 0
        self._sse = False
        try:
            self._route(method)
        except ApiError as exc:
            self._status = exc.status
            if not self._responded:
                self._send_json(exc.status, exc.payload(), exc.headers)
        except WebSessionError as exc:
            error = _map_session_error(exc)
            self._status = error.status
            if not self._responded:
                self._send_json(error.status, error.payload(), error.headers)
        except TaskError as exc:
            self._status = exc.status
            if not self._responded:
                code = exc.code if exc.code in ERROR_CODES else "internal"
                self._send_json(exc.status, {"error": {"code": code, "message": exc.message}})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self._status = self._status or 499
            self.close_connection = True
        except (ConnectionError, socket.timeout, TimeoutError):
            self._status = self._status or 499
            self.close_connection = True
        except Exception:  # noqa: BLE001 - 服务器兜底，绝不泄漏堆栈给客户端
            _LOG.exception("处理请求失败: %s %s", method, self.path)
            self._status = 500
            if not self._responded:
                try:
                    self._send_json(
                        500, {"error": {"code": "internal", "message": "服务器内部错误"}}
                    )
                except Exception:  # pragma: no cover - 连接可能已断
                    pass
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            path = getattr(self, "path", "")
            if path.startswith("/api/") and "/stream" not in path:
                _LOG.info("%s %s -> %s (%.1f ms)", method, path, self._status or "?",
                          duration_ms)
            elif path.startswith("/api/") and "/stream" in path:
                _LOG.debug("%s %s -> %s (%.1f ms)", method, path, self._status or "?",
                           duration_ms)
            else:
                _LOG.debug("%s %s -> %s (%.1f ms)", method, path, self._status or "?",
                           duration_ms)

    # -- 路由 -------------------------------------------------------------

    def _route(self, method: str) -> None:
        parsed = urlsplit(self.path)
        path = unquote(parsed.path or "/")
        if "\x00" in path:
            raise ApiError(404, "not_found", "非法路径")
        segments = [s for s in path.split("/") if s]
        if not segments:
            if method in ("GET", "HEAD"):
                return self._serve_index()
            raise self._method_not_allowed(("GET", "HEAD"), method)

        first = segments[0]
        if first == "api":
            return self._route_api(method, segments[1:], parsed.query)
        if first == "static":
            if method not in ("GET", "HEAD"):
                raise self._method_not_allowed(("GET", "HEAD"), method)
            rel = "/".join(segments[1:])
            return self._serve_static(rel)
        if first == "exports":
            if method not in ("GET", "HEAD"):
                raise self._method_not_allowed(("GET", "HEAD"), method)
            return self._serve_exports("/".join(segments[1:]))
        if first == "replays":
            if method not in ("GET", "HEAD"):
                raise self._method_not_allowed(("GET", "HEAD"), method)
            return self._serve_replay("/".join(segments[1:]))
        if first == "docs":
            if method not in ("GET", "HEAD"):
                raise self._method_not_allowed(("GET", "HEAD"), method)
            return self._serve_doc("/".join(segments[1:]))
        # 根路径静态资源回退：前端 index.html 可能用相对路径引用
        # ``styles.css`` / ``app.js`` / ``js/*.js``（浏览器会请求 ``/styles.css``），
        # 命中 static_dir 中的真实文件就按正确 MIME 返回，否则 404。
        if method in ("GET", "HEAD"):
            return self._serve_root_static(segments)
        raise ApiError(404, "not_found", f"未知路径: {path}")

    def _route_api(self, method: str, segments: list[str], query: str) -> None:
        eff = "GET" if method == "HEAD" else method
        if not segments:
            raise ApiError(404, "not_found", "未知 API 路径")
        head = segments[0]

        if head == "meta" and len(segments) == 1:
            self._require(eff, ("GET",), method)
            return self._send_json(200, self.app.meta())

        if head == "health" and len(segments) == 1:
            self._require(eff, ("GET",), method)
            return self._send_json(
                200,
                {
                    "ok": True,
                    "version": __version__,
                    "api_version": WEB_API_VERSION,
                    "uptime_s": round(time.time() - self.app.started_at, 1),
                    "sessions_ready": self.app.deps.sessions_ready,
                },
            )

        if head == "arenas":
            if len(segments) == 1:
                if eff == "GET":
                    return self._api_arenas_list()
                if eff == "POST":
                    return self._api_arena_create()
                raise self._method_not_allowed(("GET", "POST", "HEAD"), method)
            if len(segments) == 2:
                arena_id = segments[1]
                if eff == "GET":
                    return self._api_arena_get(arena_id)
                if eff == "DELETE":
                    return self._api_arena_delete(arena_id)
                raise self._method_not_allowed(("GET", "DELETE", "HEAD"), method)
            raise ApiError(404, "not_found", "未知场地路径")

        if head == "session":
            if len(segments) == 1:
                self._require(eff, ("POST",), method)
                return self._api_session_create()
            return self._route_session(eff, method, segments[1:], query)

        if head == "tournament":
            return self._route_tournament(eff, method, segments[1:], query)

        if head == "training":
            return self._route_training(eff, method, segments[1:], query)

        if head == "bugfind":
            return self._route_bugfind(eff, method, segments[1:])

        raise ApiError(404, "not_found", f"未知 API 路径: /api/{'/'.join(segments)}")

    def _route_session(self, eff: str, method: str, segments: list[str], query: str) -> None:
        if not segments:
            raise ApiError(404, "not_found", "缺少会话 id")
        session_id = segments[0]
        if not session_id or "/" in session_id:
            raise ApiError(404, "not_found", "非法会话 id")
        if len(segments) == 1:
            self._require(eff, ("GET",), method)
            return self._api_session_info(session_id)
        if len(segments) != 2:
            raise ApiError(404, "not_found", "未知会话子路径")
        action = segments[1]
        if action == "stream":
            if self._head:
                raise self._method_not_allowed(("GET",), method)
            self._require(eff, ("GET",), method)
            return self._api_session_stream(session_id)
        if action == "state":
            self._require(eff, ("GET",), method)
            return self._api_session_state(session_id)
        if action == "replay":
            self._require(eff, ("GET",), method)
            return self._api_session_replay(session_id)
        if action == "result":
            self._require(eff, ("GET",), method)
            return self._api_session_result(session_id)
        if action == "control":
            self._require(eff, ("POST",), method)
            return self._api_session_control(session_id)
        if action == "input":
            self._require(eff, ("POST",), method)
            return self._api_session_input(session_id)
        if action == "export":
            self._require(eff, ("POST",), method)
            return self._api_session_export(session_id)
        raise ApiError(404, "not_found", f"未知会话操作: {action}")

    def _route_tournament(self, eff: str, method: str, segments: list[str], query: str) -> None:
        if not segments:
            self._require(eff, ("POST",), method)
            return self._api_tournament_create()
        if segments == ["history"]:
            self._require(eff, ("GET",), method)
            return self._api_tournament_history(query)
        task_id = segments[0]
        if len(segments) == 1:
            self._require(eff, ("GET",), method)
            return self._api_tournament_get(task_id)
        if len(segments) == 2:
            action = segments[1]
            if action == "cancel":
                self._require(eff, ("POST",), method)
                return self._api_tournament_cancel(task_id)
            if action == "report":
                self._require(eff, ("GET",), method)
                return self._api_task_report(task_id, kind="tournament")
            if action == "export":
                self._require(eff, ("GET",), method)
                return self._api_tournament_export(task_id, query)
        if len(segments) == 3 and segments[1] == "replays":
            self._require(eff, ("GET",), method)
            return self._api_task_replay(task_id, "tournament", segments[2])
        raise ApiError(404, "not_found", "未知锦标赛子路径")

    def _route_training(self, eff: str, method: str, segments: list[str], query: str) -> None:
        if not segments:
            self._require(eff, ("POST",), method)
            return self._api_training_create()
        task_id = segments[0]
        if len(segments) == 1:
            self._require(eff, ("GET",), method)
            return self._api_training_get(task_id)
        if len(segments) == 2:
            action = segments[1]
            if action == "cancel":
                self._require(eff, ("POST",), method)
                return self._api_training_cancel(task_id)
            if action == "report":
                self._require(eff, ("GET",), method)
                return self._api_task_report(task_id, kind="training")
            if action == "export":
                self._require(eff, ("GET",), method)
                return self._api_training_export(task_id, query)
        if len(segments) == 3 and segments[1] == "replays":
            self._require(eff, ("GET",), method)
            return self._api_task_replay(task_id, "training", segments[2])
        raise ApiError(404, "not_found", "未知训练赛子路径")

    def _route_bugfind(self, eff: str, method: str, segments: list[str]) -> None:
        if not segments:
            self._require(eff, ("POST",), method)
            return self._api_bugfind_create()
        task_id = segments[0]
        if len(segments) == 1:
            self._require(eff, ("GET",), method)
            return self._api_bugfind_get(task_id)
        if len(segments) == 2 and segments[1] == "report":
            self._require(eff, ("GET",), method)
            return self._api_task_report(task_id, kind="bugfind")
        if len(segments) == 3 and segments[1] == "replays":
            self._require(eff, ("GET",), method)
            return self._api_task_replay(task_id, "bugfind", segments[2])
        raise ApiError(404, "not_found", "未知缺陷搜索子路径")

    # -- 方法/请求工具 -----------------------------------------------------

    def _require(self, effective: str, allowed: tuple[str, ...], actual: str) -> None:
        if effective not in allowed:
            raise self._method_not_allowed(allowed, actual)

    def _method_not_allowed(self, allowed: tuple[str, ...], actual: str) -> ApiError:
        allow = ", ".join(a for a in allowed if a != "HEAD")
        if "GET" in allowed:
            allow = allow + ", HEAD" if allow else "HEAD"
        return ApiError(
            405,
            "bad_request",
            f"HTTP 方法 {actual} 不被支持（允许: {allow}）",
            headers={"Allow": allow},
        )

    def _read_json(self, *, required: bool = True) -> Any:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            if required:
                raise ApiError(400, "bad_request", "缺少请求体（Content-Length）")
            return {}
        try:
            length = int(length_header)
        except ValueError:
            raise ApiError(400, "bad_request", "Content-Length 非法") from None
        if length < 0 or length > MAX_BODY_BYTES:
            raise ApiError(400, "bad_request", f"请求体过大（上限 {MAX_BODY_BYTES} 字节）")
        if length == 0:
            if required:
                raise ApiError(400, "bad_request", "请求体为空")
            return {}
        raw = self.rfile.read(length)
        if not raw:
            if required:
                raise ApiError(400, "bad_request", "请求体为空")
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(400, "bad_request", f"请求体不是合法 UTF-8 JSON: {exc}") from None

    def _query_args(self, query: str) -> dict[str, str]:
        try:
            parsed = parse_qs(query, keep_blank_values=True)
        except Exception:  # pragma: no cover
            return {}
        return {k: v[-1] for k, v in parsed.items() if v}

    # -- 响应发送 ---------------------------------------------------------

    def _common_headers(self, extra: dict[str, str] | None = None) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)

    def _send_json(
        self,
        status: int,
        data: Any,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = _json_bytes(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._common_headers(extra_headers)
        self.end_headers()
        self._responded = True
        self._status = status
        if not self._head:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

    def _send_file(
        self,
        path: Path,
        *,
        content_type: str | None = None,
        cache: str = "no-store",
        download_name: str | None = None,
        inline: bool = True,
    ) -> None:
        try:
            stat = path.stat()
        except OSError:
            raise ApiError(404, "not_found", "文件不存在") from None
        etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self._responded = True
            self._status = 304
            return
        ctype = content_type or _content_type(path)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(stat.st_size))
        self.send_header("Cache-Control", cache)
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", email.utils.formatdate(stat.st_mtime, usegmt=True))
        if download_name:
            disposition = "attachment" if not inline else "inline"
            ascii_name = download_name.encode("ascii", "replace").decode("ascii").replace('"', "")
            quoted = quote(download_name, safe="")
            self.send_header(
                "Content-Disposition",
                f'{disposition}; filename="{ascii_name}"; filename*=UTF-8\'\'{quoted}',
            )
        self._common_headers()
        self.end_headers()
        self._responded = True
        self._status = 200
        if self._head:
            return
        try:
            with open(path, "rb") as fh:
                while True:
                    chunk = fh.read(64 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    # -- 静态/文件 --------------------------------------------------------

    def _serve_index(self) -> None:
        index = self.app.static_dir / "index.html"
        if not index.is_file():
            raise ApiError(
                503,
                "unavailable",
                "前端静态资源尚未就绪：缺少 lite3_arena/web/static/index.html"
                "（该目录由前端模块提供；请等待前端构建完成或检查安装是否完整）",
            )
        return self._send_file(index, cache="no-cache", inline=True)

    def _serve_static(self, rel: str) -> None:
        if not self.app.static_dir.is_dir():
            raise ApiError(
                503,
                "unavailable",
                "前端静态资源目录 lite3_arena/web/static/ 不存在"
                "（由前端模块提供，请等待前端构建完成）",
            )
        rel = rel.strip("/")
        if not rel:
            index = self.app.static_dir / "index.html"
            if not index.is_file():
                raise ApiError(404, "not_found", "静态资源不存在: /static/index.html")
            return self._send_file(index, cache="no-cache", inline=True)
        target = _safe_join(self.app.static_dir, rel)
        if target is None:
            raise ApiError(404, "not_found", "非法静态资源路径")
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            raise ApiError(404, "not_found", f"静态资源不存在: /static/{rel}")
        # index.html 不缓存，其余资源短缓存（前端迭代友好）
        cache = "no-cache" if target.name == "index.html" else "public, max-age=300"
        return self._send_file(target, cache=cache, inline=True)

    def _serve_root_static(self, segments: list[str]) -> None:
        """根路径静态资源回退（``/styles.css``、``/app.js``、``/js/*.js`` 等）。

        前端 ``index.html`` 若用相对路径引用资源，浏览器会请求根路径而非 ``/static/*``；
        这里在**通过路径穿越校验**后从 ``static_dir`` 提供真实存在的文件，否则 404。
        """
        if not self.app.static_dir.is_dir():
            raise ApiError(404, "not_found", "未知路径")
        rel = "/".join(segments)
        target = _safe_join(self.app.static_dir, rel)
        if target is None:
            raise ApiError(404, "not_found", "非法静态资源路径")
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            raise ApiError(404, "not_found", f"未知路径: /{rel}")
        cache = "no-cache" if target.name == "index.html" else "public, max-age=300"
        return self._send_file(target, cache=cache, inline=True)

    def _serve_exports(self, rel: str) -> None:
        rel = rel.strip("/")
        if not rel or "/" in rel:
            raise ApiError(404, "not_found", "导出文件不存在")
        target = _safe_join(self.app.exports_dir, rel)
        if target is None or not target.is_file():
            raise ApiError(404, "not_found", f"导出文件不存在: {rel}")
        return self._send_file(
            target, cache="no-store", download_name=rel, inline=False
        )

    def _serve_replay(self, rel: str) -> None:
        rel = rel.strip("/")
        if not rel or "/" in rel:
            raise ApiError(404, "not_found", "回放文件不存在")
        names = [rel] if rel.endswith((".json", ".json.gz")) else [rel + ".json", rel]
        # 搜索顺序：results/replays → 当前任务回放目录 → 历史任务回放目录
        for directory in self.app.replay_search_dirs():
            for name in names:
                target = _safe_join(directory, name)
                if target is not None and target.is_file():
                    return self._send_file(
                        target,
                        content_type="application/json; charset=utf-8"
                        if target.name.endswith(".json") else None,
                        cache="no-store",
                        download_name=target.name,
                        inline=True,
                    )
        raise ApiError(404, "not_found", f"回放文件不存在: {rel}")

    def _serve_doc(self, rel: str) -> None:
        rel = rel.strip("/")
        if not rel.endswith(".md") or "/" in rel:
            raise ApiError(404, "not_found", "文档不存在（仅支持 /docs/<name>.md）")
        target = _safe_join(self.app.docs_dir, rel)
        if target is None or not target.is_file():
            raise ApiError(404, "not_found", f"文档不存在: {rel}")
        return self._send_file(
            target, content_type="text/markdown; charset=utf-8", cache="no-cache"
        )

    # -- 场地 API ---------------------------------------------------------

    def _require_arenas(self) -> Any:
        if not self.app.deps.arenas_ready:
            error = self.app.deps.errors.get("arenas", "lite3_arena.core.arenas 未就绪")
            raise ApiError(
                503, "unavailable", f"场地库不可用（CORE 模块尚未就绪）: {error}"
            )
        return self.app.deps.arenas

    def _api_arenas_list(self) -> None:
        arenas = self._require_arenas()
        items = [arena.to_dict() for arena in arenas.list_arenas()]
        return self._send_json(200, {"arenas": items})

    def _api_arena_get(self, arena_id: str) -> None:
        arenas = self._require_arenas()
        try:
            arena = arenas.get_arena(arena_id)
        except KeyError:
            raise ApiError(404, "not_found", f"场地不存在: {arena_id}") from None
        return self._send_json(200, arena.to_dict())

    def _api_arena_create(self) -> None:
        from lite3_arena.core.types import ArenaSpec

        arenas = self._require_arenas()
        body = self._read_json()
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "请求体必须是 JSON object")

        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ApiError(400, "bad_request", "request.name 必须是非空字符串")
        name = name.strip()[:80]

        polygon_raw = body.get("polygon")
        if not isinstance(polygon_raw, list):
            raise ApiError(400, "bad_request", "request.polygon 必须是 [[x,y], ...] 数组")
        if not (3 <= len(polygon_raw) <= 64):
            raise ApiError(400, "bad_request", "request.polygon 顶点数需在 [3, 64]")
        polygon: list[tuple[float, float]] = []
        for idx, point in enumerate(polygon_raw):
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                raise ApiError(400, "bad_request", f"request.polygon[{idx}] 必须是 [x, y]")
            try:
                x = float(point[0])
                y = float(point[1])
            except (TypeError, ValueError):
                raise ApiError(
                    400, "bad_request", f"request.polygon[{idx}] 坐标必须是数字"
                ) from None
            if not (abs(x) <= 1e4 and abs(y) <= 1e4):
                raise ApiError(400, "bad_request", f"request.polygon[{idx}] 坐标超出范围（|坐标|<=1e4）")
            polygon.append((x, y))
        if _polygon_self_intersects(polygon):
            raise ApiError(400, "bad_request", "request.polygon 不能自交（必须是简单多边形）")

        description = body.get("description", "")
        if description is None:
            description = ""
        if not isinstance(description, str):
            raise ApiError(400, "bad_request", "request.description 必须是字符串")
        tags_raw = body.get("tags", [])
        if tags_raw is None:
            tags_raw = []
        if not isinstance(tags_raw, list) or any(not isinstance(t, str) for t in tags_raw):
            raise ApiError(400, "bad_request", "request.tags 必须是字符串数组")
        tags = tuple(t.strip() for t in tags_raw if t.strip())[:16]

        save = getattr(arenas, "save_arena", None)
        if not callable(save):
            raise ApiError(503, "unavailable", "场地库不支持保存（core.arenas.save_arena 缺失）")

        # 场地 id：服务端生成 user_<hash8>；若显式传入已有 user_ id 则视为"编辑保存"
        arena_id = self._generate_arena_id(name, polygon)
        requested_id = body.get("id")
        if isinstance(requested_id, str) and requested_id.startswith("user_"):
            try:
                existing = arenas.get_arena(requested_id)
            except KeyError:
                existing = None
            if existing is not None:
                arena_id = requested_id
        try:
            spec = ArenaSpec(
                id=arena_id,
                name=name,
                polygon=tuple(polygon),
                description=description,
                tags=tags,
            )
        except (ValueError, TypeError) as exc:
            raise ApiError(400, "bad_request", f"场地非法: {exc}") from None
        try:
            saved = save(spec)
        except ValueError as exc:
            raise ApiError(400, "bad_request", f"场地保存失败: {exc}") from None
        except OSError as exc:
            raise ApiError(500, "internal", f"场地保存失败（磁盘写入错误）: {exc}") from None
        if not isinstance(saved, ArenaSpec):
            saved = spec
        _LOG.info("保存自定义场地 %s（%s，%d 顶点）", saved.id, saved.name, len(saved.polygon))
        return self._send_json(200, saved.to_dict())

    def _generate_arena_id(self, name: str, polygon: list[tuple[float, float]]) -> str:
        import hashlib

        canonical = json.dumps(
            {"name": name, "polygon": [[round(x, 6), round(y, 6)] for x, y in polygon]},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:8]
        return f"user_{digest}"

    def _api_arena_delete(self, arena_id: str) -> None:
        arenas = self._require_arenas()
        if not arena_id.startswith("user_"):
            raise ApiError(
                409, "conflict", "仅允许删除用户自定义场地（id 需以 user_ 为前缀）"
            )
        delete = getattr(arenas, "delete_arena", None)
        if not callable(delete):
            raise ApiError(503, "unavailable", "场地库不支持删除（core.arenas.delete_arena 缺失）")
        try:
            delete(arena_id)
        except KeyError:
            raise ApiError(404, "not_found", f"场地不存在: {arena_id}") from None
        except PermissionError as exc:
            raise ApiError(409, "conflict", str(exc)) from None
        except ValueError as exc:
            raise ApiError(409, "conflict", f"不能删除该场地: {exc}") from None
        except OSError as exc:
            raise ApiError(500, "internal", f"删除场地失败: {exc}") from None
        _LOG.info("删除自定义场地 %s", arena_id)
        return self._send_json(200, {"ok": True})

    # -- 会话 API ---------------------------------------------------------

    def _get_session(self, session_id: str) -> MatchSession:
        try:
            return self.app.sessions.get(session_id)
        except KeyError:
            raise ApiError(
                404, "not_found", f"会话不存在或已过期: {session_id}"
            ) from None

    def _api_session_create(self) -> None:
        body = self._read_json()
        session = self.app.sessions.create(body)
        _LOG.info("创建会话 %s (%s)", session.id, session.config.label)
        return self._send_json(
            200,
            {
                "session_id": session.id,
                "config": session.config.to_dict(),
                "status": "ready",
            },
        )

    def _api_session_info(self, session_id: str) -> None:
        session = self._get_session(session_id)
        return self._send_json(200, session.info_dict())

    def _api_session_state(self, session_id: str) -> None:
        session = self._get_session(session_id)
        return self._send_json(200, session.state_dict())

    def _api_session_control(self, session_id: str) -> None:
        session = self._get_session(session_id)
        body = self._read_json()
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "请求体必须是 JSON object")
        action = body.get("action")
        if not isinstance(action, str) or not action.strip():
            raise ApiError(400, "bad_request", "request.action 必须是非空字符串")
        action = action.strip().lower()
        value = body.get("value")
        result: dict[str, Any]
        if action == "start":
            result = session.start()
        elif action == "pause":
            result = session.pause()
        elif action == "resume":
            result = session.resume()
        elif action == "step":
            count = 1
            if isinstance(value, dict):
                count = int(value.get("count", 1) or 1)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                count = int(value)
            result = session.step(count)
        elif action == "reset":
            result = session.reset()
        elif action == "speed":
            result = session.set_speed(value)
        elif action == "seed":
            if value is None:
                raise ApiError(400, "bad_request", "action=seed 需要 value 为整数种子")
            result = session.set_seed(value)
        elif action == "human":
            if not isinstance(value, dict):
                raise ApiError(
                    400, "bad_request", "action=human 需要 value 为 {vx, vy, wz} 对象"
                )
            return self._send_json(200, session.set_input(
                value.get("vx", 0.0), value.get("vy", 0.0), value.get("wz", 0.0)
            ))
        else:
            raise ApiError(
                400, "bad_request",
                f"未知 action: {action!r}（可选 start/pause/resume/step/reset/speed/seed/human）",
            )
        return self._send_json(200, result)

    def _api_session_input(self, session_id: str) -> None:
        session = self._get_session(session_id)
        body = self._read_json()
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "请求体必须是 JSON object")
        return self._send_json(
            200,
            session.set_input(
                body.get("vx", 0.0), body.get("vy", 0.0), body.get("wz", 0.0)
            ),
        )

    def _api_session_result(self, session_id: str) -> None:
        session = self._get_session(session_id)
        return self._send_json(200, session.result_dict())

    def _api_session_replay(self, session_id: str) -> None:
        session = self._get_session(session_id)
        return self._send_json(200, session.replay_dict())

    def _api_session_export(self, session_id: str) -> None:
        session = self._get_session(session_id)
        body = self._read_json()
        if not isinstance(body, dict):
            raise ApiError(400, "bad_request", "请求体必须是 JSON object")
        data = session.export(body.get("format"))
        return self._send_json(200, data)

    # -- SSE --------------------------------------------------------------

    def _api_session_stream(self, session_id: str) -> None:
        session = self._get_session(session_id)
        subscription = session.subscribe(maxsize=SSE_QUEUE_SIZE)
        self._responded = True
        self._status = 200
        self._sse = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True
            self.wfile.flush()
            _LOG.info("SSE 连接建立: 会话 %s（当前订阅者 %d）",
                      session.id, session.subscriber_count)
            self._sse_write("hello", {
                "session_id": session.id,
                "config": session.config.to_dict(),
            })
            state = session.state_dict()
            snapshot = state.get("snapshot")
            if snapshot is not None:
                self._sse_write("snapshot", snapshot)
            last_ping = time.monotonic()
            while True:
                item = subscription.get(1.0)
                if item is not None:
                    event, data = item
                    self._sse_write(event, data)
                    continue
                if subscription.closed:
                    break
                now = time.monotonic()
                if now - last_ping >= HEARTBEAT_S:
                    self._sse_write("ping", {})
                    last_ping = now
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass
        finally:
            try:
                session.unsubscribe(subscription)
            except Exception:  # pragma: no cover
                pass
            self.close_connection = True
            _LOG.info("SSE 连接关闭: 会话 %s（丢弃帧 %d）", session.id,
                      getattr(subscription, "dropped", 0))

    def _sse_write(self, event: str, data: Any) -> None:
        payload = _json_bytes(data).decode("utf-8")
        chunk = f"event: {event}\ndata: {payload}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    # -- 锦标赛 API -------------------------------------------------------

    def _api_tournament_create(self) -> None:
        body = self._read_json()
        task = self.app.tasks.create("tournament", body)
        _LOG.info("创建锦标赛任务 %s", task.id)
        return self._send_json(200, {"tournament_id": task.id})

    def _get_tournament(self, task_id: str) -> Any:
        try:
            return self.app.tasks.get_typed(task_id, "tournament")
        except KeyError:
            raise ApiError(404, "not_found", f"锦标赛任务不存在: {task_id}") from None

    def _api_tournament_get(self, task_id: str) -> None:
        task = self._get_tournament(task_id)
        return self._send_json(200, self.app.tasks.status_dict(task))

    def _api_tournament_history(self, query: str) -> None:
        args = self._query_args(query)
        try:
            limit = int(args.get("limit") or 20)
        except (TypeError, ValueError):
            limit = 20
        limit = max(1, min(100, limit))
        return self._send_json(200, {"tasks": self.app.tasks.history("tournament", limit)})

    def _api_tournament_cancel(self, task_id: str) -> None:
        self._get_tournament(task_id)
        task = self.app.tasks.cancel(task_id)
        return self._send_json(200, {"ok": True, "status": task.status})

    def _api_tournament_export(self, task_id: str, query: str) -> None:
        self._get_tournament(task_id)
        args = self._query_args(query)
        fmt = (args.get("format") or "json").strip().lower()
        path = self.app.tasks.export_file(task_id, fmt)
        suffix = path.suffix.lower() or ".dat"
        download_name = f"{task_id}{suffix}"
        content_type = {
            ".json": "application/json; charset=utf-8",
            ".csv": "text/csv; charset=utf-8",
        }.get(suffix)
        return self._send_file(
            path,
            content_type=content_type,
            cache="no-store",
            download_name=download_name,
            inline=False,
        )

    # -- 训练赛 API -------------------------------------------------------

    def _api_training_create(self) -> None:
        body = self._read_json()
        task = self.app.tasks.create("training", body)
        _LOG.info("创建训练赛任务 %s", task.id)
        return self._send_json(200, {"training_id": task.id})

    def _get_training(self, task_id: str) -> Any:
        try:
            return self.app.tasks.get_typed(task_id, "training")
        except KeyError:
            raise ApiError(404, "not_found", f"训练赛任务不存在: {task_id}") from None

    def _api_training_get(self, task_id: str) -> None:
        task = self._get_training(task_id)
        return self._send_json(200, self.app.tasks.status_dict(task))

    def _api_training_cancel(self, task_id: str) -> None:
        self._get_training(task_id)
        task = self.app.tasks.cancel(task_id)
        return self._send_json(200, {"ok": True, "status": task.status})

    def _api_training_export(self, task_id: str, query: str) -> None:
        self._get_training(task_id)
        args = self._query_args(query)
        fmt = (args.get("format") or "json").strip().lower()
        path = self.app.tasks.export_file(task_id, fmt)
        suffix = path.suffix.lower() or ".dat"
        content_type = {
            ".json": "application/json; charset=utf-8",
            ".csv": "text/csv; charset=utf-8",
        }.get(suffix)
        return self._send_file(
            path,
            content_type=content_type,
            cache="no-store",
            download_name=f"{task_id}{suffix}",
            inline=False,
        )

    # -- 缺陷搜索 API -----------------------------------------------------

    def _api_bugfind_create(self) -> None:
        body = self._read_json()
        task = self.app.tasks.create("bugfind", body)
        _LOG.info("创建缺陷搜索任务 %s", task.id)
        return self._send_json(200, {"bugfind_id": task.id})

    def _get_bugfind(self, task_id: str) -> Any:
        try:
            return self.app.tasks.get_typed(task_id, "bugfind")
        except KeyError:
            raise ApiError(404, "not_found", f"缺陷搜索任务不存在: {task_id}") from None

    def _api_bugfind_get(self, task_id: str) -> None:
        task = self._get_bugfind(task_id)
        return self._send_json(200, self.app.tasks.status_dict(task))

    # -- 任务报告 ---------------------------------------------------------

    def _api_task_report(self, task_id: str, *, kind: str) -> None:
        if kind == "tournament":
            self._get_tournament(task_id)
        elif kind == "training":
            self._get_training(task_id)
        else:
            self._get_bugfind(task_id)
        path = self.app.tasks.report_file(task_id)
        return self._send_file(
            path,
            content_type="text/html; charset=utf-8",
            cache="no-store",
            download_name=f"{task_id}_report.html",
            inline=True,
        )

    def _api_task_replay(self, task_id: str, kind: str, filename: str) -> None:
        """锦标赛/缺陷搜索在 ``<out_dir>/replays/`` 下保存的某场回放。"""
        if kind == "tournament":
            task = self._get_tournament(task_id)
        elif kind == "training":
            task = self._get_training(task_id)
        else:
            task = self._get_bugfind(task_id)
        out_dir = getattr(task, "out_dir", None)
        if out_dir is None:
            raise ApiError(404, "not_found", f"任务没有输出目录: {task_id}")
        names = [filename] if filename.endswith((".json", ".json.gz")) else [filename + ".json", filename]
        for name in names:
            target = _safe_join(Path(out_dir) / "replays", name)
            if target is not None and target.is_file():
                return self._send_file(
                    target,
                    content_type="application/json; charset=utf-8"
                    if target.name.endswith(".json") else None,
                    cache="no-store",
                    download_name=target.name,
                    inline=True,
                )
        raise ApiError(404, "not_found", f"回放不存在: {filename}")


# ---------------------------------------------------------------------------
# 几何校验小工具（前端也可做，但服务端必须兜底）
# ---------------------------------------------------------------------------


def _polygon_self_intersects(polygon: list[tuple[float, float]]) -> bool:
    """判断简单多边形是否自交（相邻边共享端点不算）。"""
    n = len(polygon)
    if n < 4:
        return False

    def orient(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def on_segment(a: tuple[float, float], b: tuple[float, float],
                   p: tuple[float, float]) -> bool:
        return (
            min(a[0], b[0]) - 1e-12 <= p[0] <= max(a[0], b[0]) + 1e-12
            and min(a[1], b[1]) - 1e-12 <= p[1] <= max(a[1], b[1]) + 1e-12
        )

    def segments_intersect(
        p1: tuple[float, float], p2: tuple[float, float],
        p3: tuple[float, float], p4: tuple[float, float],
    ) -> bool:
        d1 = orient(p3, p4, p1)
        d2 = orient(p3, p4, p2)
        d3 = orient(p1, p2, p3)
        d4 = orient(p1, p2, p4)
        if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
            (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
        ):
            return True
        if abs(d1) <= 1e-12 and on_segment(p3, p4, p1):
            return True
        if abs(d2) <= 1e-12 and on_segment(p3, p4, p2):
            return True
        if abs(d3) <= 1e-12 and on_segment(p1, p2, p3):
            return True
        if abs(d4) <= 1e-12 and on_segment(p1, p2, p4):
            return True
        return False

    for i in range(n):
        a1, a2 = polygon[i], polygon[(i + 1) % n]
        for j in range(i + 1, n):
            if i == j or (i + 1) % n == j or (j + 1) % n == i:
                continue  # 相邻边共享端点
            b1, b2 = polygon[j], polygon[(j + 1) % n]
            if segments_intersect(a1, a2, b1, b2):
                return True
    return False

"""Lite3 对抗策略仿真平台 · 本地 Web 后端（纯标准库）。

- :mod:`lite3_arena.web.server`  —— HTTP 入口 / 路由 / 静态文件 / SSE（``create_server``、``serve``）
- :mod:`lite3_arena.web.sessions` —— 实时对局会话（``SessionManager`` / ``MatchSession``）
- :mod:`lite3_arena.web.tournaments` —— 锦标赛 / 缺陷搜索异步任务（子进程 CLI）

启动::

    python -m lite3_arena app [--host 127.0.0.1] [--port 8765] [--no-browser]

或::

    from lite3_arena.web import serve
    serve()
"""
from __future__ import annotations

from lite3_arena.web.server import (
    DEFAULT_PORT,
    ApiError,
    ArenaHTTPServer,
    RequestHandler,
    WebApp,
    close_server,
    create_server,
    serve,
)

__all__ = [
    "serve",
    "create_server",
    "close_server",
    "WebApp",
    "ArenaHTTPServer",
    "RequestHandler",
    "ApiError",
    "DEFAULT_PORT",
]

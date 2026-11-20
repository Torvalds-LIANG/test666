"""前端静态资源与截图冒烟测试（WEB-FE scope）。

不启动浏览器，验证：
- 静态文件齐全，index.html 使用 /static/* 绝对路径且无外部 CDN；
- ES Module 相对导入目标都存在；
- 所有 JS 通过 ``node --check`` 语法检查（无 node 时跳过）；
- 源码中不使用 ``console.error``（前端约定：可恢复问题用 ``console.warn``）；
- docs/images 下每个视图截图存在、PNG 尺寸 ≤1920 宽且文件 ≤500KB；
- 界面使用说明.md 存在且引用了截图；
- 用标准库 HTTP 服务做一次静态资源冒烟。
"""
from __future__ import annotations

import functools
import http.server
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "lite3_arena" / "web" / "static"
IMAGES = ROOT / "docs" / "images"
DOC = ROOT / "docs" / "界面使用说明.md"

VIEW_MODULES = ["match", "arena", "lab", "tournament", "replay", "bugfind"]
REQUIRED_FILES = [
    "index.html",
    "styles.css",
    "app.js",
    "js/geometry.js",
    "js/ui.js",
    "js/state.js",
    "js/mock.js",
    "js/api.js",
    "js/renderer.js",
    "js/widgets.js",
    *[f"js/views/{name}.js" for name in VIEW_MODULES],
]
SCREENSHOT_NAMES = [
    "ui_match.png",
    "ui_arena.png",
    "ui_lab.png",
    "ui_tournament.png",
    "ui_replay.png",
    "ui_bugfind.png",
]
ALL_JS = None  # 延迟收集


def all_js_files() -> list[Path]:
    return sorted(p for p in STATIC.rglob("*.js") if p.is_file())


# ---------------------------------------------------------------------------
# 静态文件与引用
# ---------------------------------------------------------------------------


def test_static_files_exist():
    missing = [name for name in REQUIRED_FILES if not (STATIC / name).is_file()]
    assert not missing, f"缺少前端文件: {missing}"
    # 主入口大小合理（非空壳）
    assert (STATIC / "app.js").stat().st_size > 3000
    assert (STATIC / "styles.css").stat().st_size > 20000
    for path in all_js_files():
        assert path.stat().st_size > 200, f"JS 文件为空: {path}"


def test_index_uses_absolute_static_paths_without_cdn():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert 'href="/static/styles.css"' in html
    assert 'src="/static/app.js"' in html
    # 不能引用外部资源（http/https 协议、协议相对 //cdn）
    assert not re.search(r'(?:src|href)\s*=\s*["\']https?://', html, re.IGNORECASE)
    assert not re.search(r'(?:src|href)\s*=\s*["\']//', html, re.IGNORECASE)
    assert "<script" in html and "type=\"module\"" in html


def test_css_has_no_external_dependencies():
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    assert "@import" not in css
    assert "url(http" not in css.lower()
    assert "fonts.googleapis.com" not in css
    # 深色主题关键变量
    assert "--bg:" in css and "--accent:" in css
    # devicePixelRatio 适配由 JS 完成，确认 canvas 尺寸样式存在
    assert "canvas" in css


def test_es_module_imports_resolve():
    import_re = re.compile(r"""(?:from\s+|import\()\s*['"]([^'"]+)['"]""")
    checked = 0
    for path in all_js_files():
        text = path.read_text(encoding="utf-8")
        for spec in import_re.findall(text):
            if not spec.startswith("."):
                raise AssertionError(f"{path.name} 使用了非相对导入: {spec}")
            target = (path.parent / spec).resolve()
            assert target.is_file(), f"{path} 导入目标不存在: {spec}"
            checked += 1
    assert checked >= 30, f"相对导入数量异常: {checked}"


def test_no_console_error_in_source():
    for path in all_js_files():
        text = path.read_text(encoding="utf-8")
        assert "console.error(" not in text, f"{path.name} 使用了 console.error（约定用 console.warn）"


def test_api_paths_match_frozen_contract():
    api = (STATIC / "js" / "api.js").read_text(encoding="utf-8")
    required = [
        "/api/meta",
        "/api/arenas",
        "/api/session",
        "/api/session/",
        "/stream",
        "/control",
        "/input",
        "/replay",
        "/result",
        "/export",
        "/api/tournament",
        "/api/bugfind",
        "/replays/",
        "/state",
    ]
    missing = [item for item in required if item not in api]
    assert not missing, f"api.js 缺少契约路径: {missing}"


# ---------------------------------------------------------------------------
# JS 语法（node --check）
# ---------------------------------------------------------------------------


def test_js_syntax_with_node():
    node = shutil.which("node")
    if not node:
        import pytest

        pytest.skip("node 不在 PATH，跳过 JS 语法检查")
    with tempfile.TemporaryDirectory() as tmp:
        for index, path in enumerate(all_js_files()):
            target = Path(tmp) / f"{index}_{path.stem}.mjs"
            shutil.copyfile(path, target)
            result = subprocess.run(
                [node, "--check", str(target)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert result.returncode == 0, f"JS 语法错误: {path}\n{result.stderr}"


# ---------------------------------------------------------------------------
# 截图规格
# ---------------------------------------------------------------------------


def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as fh:
        header = fh.read(24)
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"不是 PNG 文件: {path}"
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def test_screenshots_exist_and_within_limits():
    missing = [name for name in SCREENSHOT_NAMES if not (IMAGES / name).is_file()]
    assert not missing, f"缺少界面截图: {missing}"
    shots = sorted(IMAGES.glob("ui_*.png"))
    assert len(shots) >= 5, f"截图数量不足: {len(shots)}"
    for path in shots:
        width, height = _png_size(path)
        size = path.stat().st_size
        assert width <= 1920, f"{path.name} 宽度 {width} > 1920"
        assert height <= 1200, f"{path.name} 高度 {height} 异常"
        assert width >= 1280, f"{path.name} 宽度 {width} 过小，疑似空白截图"
        assert size <= 500 * 1024, f"{path.name} 体积 {size / 1024:.0f}KB > 500KB"
        # 非空白：压缩后仍有足够体积（纯色截图会非常小）
        assert size > 30 * 1024, f"{path.name} 疑似空白截图（{size / 1024:.0f}KB）"


def test_docs_references_screenshots():
    assert DOC.is_file(), "缺少 docs/界面使用说明.md"
    text = DOC.read_text(encoding="utf-8")
    for name in SCREENSHOT_NAMES:
        assert f"images/{name}" in text, f"使用说明未引用截图 {name}"
    for keyword in ["对战", "场地", "策略实验室", "锦标赛", "回放", "缺陷搜索", "Mock"]:
        assert keyword in text, f"使用说明缺少章节关键词: {keyword}"


# ---------------------------------------------------------------------------
# 静态 HTTP 冒烟（标准库，不启动浏览器）
# ---------------------------------------------------------------------------


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003 - 保持静默
        pass


def test_static_http_smoke():
    """以 lite3_arena/web 为根起临时 HTTP 服务，验证 /static/* 资源可访问。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    handler = functools.partial(_QuietHandler, directory=str(STATIC.parent))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}/static"
    try:
        cases = {
            "/index.html": ("text/html",),
            "/styles.css": ("text/css",),
            "/app.js": ("javascript",),
            "/js/ui.js": ("javascript",),
            "/js/views/match.js": ("javascript",),
            "/js/views/tournament.js": ("javascript",),
        }
        for rel, expected_types in cases.items():
            with urllib.request.urlopen(base + rel, timeout=10) as resp:
                body = resp.read()
                assert resp.status == 200, f"{rel} HTTP {resp.status}"
                content_type = resp.headers.get("Content-Type", "")
                assert any(t in content_type for t in expected_types), f"{rel}: {content_type}"
                assert len(body) > 200, f"{rel} 内容为空"

        # 不存在的资源应 404（页面按预期报 404 而非 200 假数据）
        try:
            urllib.request.urlopen(base + "/js/not-exists.js", timeout=10)  # noqa: B310
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
        else:  # pragma: no cover
            raise AssertionError("不存在的资源应返回 404")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

"""前端静态资源与截图冒烟测试（WEB-FE scope）。

不启动浏览器，验证：
- 静态文件齐全，index.html 使用 /static/* 绝对路径且无外部 CDN；
- ES Module 相对导入目标都存在；
- 所有 JS 通过 ``node --check`` 语法检查（无 node 时跳过）；
- 源码中不使用 ``console.error``（前端约定：可恢复问题用 ``console.warn``）；
- docs/images 下每个视图截图存在、PNG 尺寸 ≤1920 宽且文件 ≤500KB；
- 界面使用说明.md 存在且引用了截图；
- 策略描述完整显示 / 多参数策略实验室布局的 CSS 与渲染逻辑约束；
- 用标准库 HTTP 服务做一次静态资源冒烟。
"""
from __future__ import annotations

import functools
import http.server
import json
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

VIEW_MODULES = ["match", "arena", "lab", "tournament", "training", "replay", "bugfind"]
THREE_PATH = STATIC / "js" / "lib" / "three.module.js"
THREE_LICENSE = STATIC / "js" / "lib" / "THREE_LICENSE.txt"
FK_PATH = STATIC / "js" / "fk.js"
STL_PATH = STATIC / "js" / "stl.js"
MODEL3D_PATH = STATIC / "js" / "model3d.js"
RENDERER3D_PATH = STATIC / "js" / "renderer3d.js"
MODEL_DIR = STATIC / "models" / "lite3"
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
    "js/fk.js",
    "js/stl.js",
    "js/model3d.js",
    "js/renderer3d.js",
    "js/lib/three.module.js",
    "js/lib/THREE_LICENSE.txt",
    "models/lite3/model.json",
    "models/lite3/meshes/torso.stl",
    "models/lite3/meshes/hip.stl",
    "models/lite3/meshes/thigh.stl",
    "models/lite3/meshes/shank.stl",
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
SCREENSHOT_3D = [
    "ui_3d_mock.png",
    "ui_3d_real.png",
    "ui_3d_replay.png",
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
    # 第三方库（js/lib/，如 three.module.js）内部允许 console.error；自有代码必须用 console.warn
    vendor = STATIC / "js" / "lib"
    for path in all_js_files():
        if vendor in path.parents:
            continue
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
        "/api/training",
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
# 3D 资产 / 模块 / 视图集成
# ---------------------------------------------------------------------------


def test_3d_assets_exist_and_model_valid():
    assert THREE_PATH.is_file() and THREE_PATH.stat().st_size > 300_000, "缺少离线 three.js"
    assert THREE_LICENSE.is_file() and "MIT" in THREE_LICENSE.read_text(encoding="utf-8")
    for path in (FK_PATH, STL_PATH, MODEL3D_PATH, RENDERER3D_PATH):
        assert path.is_file() and path.stat().st_size > 1_000, f"缺少 3D 模块: {path.name}"
    model = json.loads((MODEL_DIR / "model.json").read_text(encoding="utf-8"))
    assert model["schema"] == "lite3arena.web3d.model.v1"
    assert len(model["joint_order"]) == 12
    assert [leg["id"] for leg in model["legs"]] == ["FL", "FR", "HL", "HR"]
    assert 0.25 < model["stand_height_m"] < 0.45
    assert model["foot_radius_m"] > 0
    for info in model["meshes"].values():
        path = MODEL_DIR / info["file"]
        assert path.is_file() and path.stat().st_size == info["bytes"], info["file"]


def test_3d_modules_offline_and_paths_relative():
    model3d = MODEL3D_PATH.read_text(encoding="utf-8")
    renderer3d = RENDERER3D_PATH.read_text(encoding="utf-8")
    # 模型目录必须相对本模块解析（import.meta.url），不能硬编码项目绝对路径
    assert "../models/lite3/" in model3d
    assert "import.meta.url" in model3d
    assert "C:/" not in model3d and "C:\\" not in model3d
    # 3D 模块使用离线 three.js，不允许 CDN
    assert "from './lib/three.module.js'" in renderer3d
    assert "from './lib/three.module.js'" in model3d
    for text, name in ((model3d, "model3d.js"), (renderer3d, "renderer3d.js")):
        lowered = text.lower()
        for bad in ("cdn.jsdelivr", "unpkg.com", "cdnjs.cloudflare", "https://threejs.org"):
            assert bad not in lowered, f"{name} 含外链 {bad}"
        assert "console.error(" not in text, f"{name} 使用 console.error"


def test_3d_view_integration_and_toggles():
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    for token in (".canvas-3d", ".r3d-toolbar", ".r3d-dog-label", ".r3d-hint", ".view-mode-toggle", ".r3d-label-name"):
        assert token in css, f"3D 样式缺少 {token}"
    match_js = (STATIC / "js" / "views" / "match.js").read_text(encoding="utf-8")
    replay_js = (STATIC / "js" / "views" / "replay.js").read_text(encoding="utf-8")
    for src, name in ((match_js, "match.js"), (replay_js, "replay.js")):
        assert "Renderer3D" in src, f"{name} 未接入 Renderer3D"
        assert "3D 视角" in src and "2D 俯视" in src, f"{name} 缺少 2D/3D 切换"
        assert "canvas-3d" in src
        assert "dispose3d" in src, f"{name} 离开视图时未释放 3D 资源"
    # URL 直达参数 & localStorage 记忆
    state_js = (STATIC / "js" / "state.js").read_text(encoding="utf-8")
    assert "view3d" in state_js and "autostart" in state_js
    assert "lite3arena.viewMode.v1" in state_js
    # 对战页真实后端无会话时支持 ?autostart=1（headless 截图）
    assert "wantsAutostart" in match_js
    # 首页声明 3D 能力并预加载模型清单
    index = (STATIC / "index.html").read_text(encoding="utf-8")
    assert "lite3-arena-3d" in index
    assert "/static/models/lite3/model.json" in index
    # 3D 相机预设 & 后端徽标
    for token in ("overview", "top", "followA", "followB", "MuJoCo 物理关节", "运动学演示"):
        assert token in (match_js + replay_js) or token in (STATIC / "js" / "renderer3d.js").read_text(encoding="utf-8"), token


def test_3d_screenshots_exist():
    missing = [name for name in SCREENSHOT_3D if not (IMAGES / name).is_file()]
    assert not missing, f"缺少 3D 截图: {missing}"
    for name in SCREENSHOT_3D:
        path = IMAGES / name
        width, height = _png_size(path)
        size = path.stat().st_size
        assert width <= 1920 and width >= 1280, f"{name} 尺寸异常 {width}x{height}"
        assert size <= 500 * 1024, f"{name} 体积 {size / 1024:.0f}KB > 500KB"
        assert size > 40 * 1024, f"{name} 疑似黑屏/空白（{size / 1024:.0f}KB）"


# ---------------------------------------------------------------------------
# 备赛版 UI 优化：策略描述完整显示 / 多参数策略布局
# ---------------------------------------------------------------------------


def _css_rule_block(css: str, selector: str) -> str:
    match = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", css)
    assert match, f"styles.css 缺少规则块: {selector}"
    return match.group(1)


def test_strategy_descriptions_display_in_full():
    """策略卡片/实验室说明完整多行显示；锦标赛结果与对阵详情有描述回退逻辑。"""
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    pick = _css_rule_block(css, ".strategy-pick-desc")
    assert "white-space: normal" in pick, "锦标赛策略描述必须正常换行"
    assert "text-overflow: ellipsis" not in pick, "策略描述不能省略号截断"
    assert "overflow: hidden" not in pick, "策略描述不能 hidden 裁切"
    lab_desc = _css_rule_block(css, ".strategy-desc p")
    assert "white-space: normal" in lab_desc or "overflow-wrap" in lab_desc

    tournament_js = (STATIC / "js" / "views" / "tournament.js").read_text(encoding="utf-8")
    assert "ratingDescription" in tournament_js, "缺少 ratings description 回退实现"
    assert "result.config.strategies" in tournament_js, "缺少 config.strategies 描述回退"
    assert "strategy-desc-line" in tournament_js, "Elo 排名表未渲染策略描述"
    assert "pair-team-desc" in tournament_js, "对阵详情未渲染双方描述"
    assert "strategy.desc" not in tournament_js  # 防止误用不存在的字段

    lab_js = (STATIC / "js" / "views" / "lab.js").read_text(encoding="utf-8")
    assert "manyParams" in lab_js and "paramCount >= 12" in lab_js

    doc = DOC.read_text(encoding="utf-8")
    assert "两列紧凑" in doc and "ratings[key].description" in doc


def test_lab_layout_handles_many_params_without_overlap():
    """策略实验室行高/滚动修复：多参数卡片不被规则说明遮挡，整页可纵向滚动。"""
    css = (STATIC / "styles.css").read_text(encoding="utf-8")
    view_lab = _css_rule_block(css, ".view-lab")
    assert "max-content max-content" in view_lab, "策略实验室行高应使用 max-content 避免被压缩"
    assert "align-content: start" in view_lab, "策略实验室应对齐到顶部并允许纵向滚动"
    assert "overflow-y: auto" in view_lab
    assert '[data-many-params="1"]' in css, "缺少多参数策略两列布局样式"
    assert "grid-template-columns: repeat(2" in css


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
    for name in SCREENSHOT_3D:
        assert f"images/{name}" in text, f"使用说明未引用 3D 截图 {name}"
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

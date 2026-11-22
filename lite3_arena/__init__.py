"""lite3_arena — Lite3 机器狗对抗策略仿真平台。

项目根目录常量与包级导出。

目录约定（见 docs/DESIGN.md）：
    PROJECT_ROOT/  = 本文件上两级目录
    data/arenas/   = 场地 JSON
    data/scenarios/= 实验场景 YAML
    results/       = 锦标赛/回放/报告输出
    plugins/strategies/ = 用户策略插件
    assets/        = Lite3 MJCF 等资产
"""
from __future__ import annotations

from pathlib import Path

__version__ = "1.3.0"
__all__ = [
    "__version__",
    "PROJECT_ROOT",
    "DATA_DIR",
    "ARENA_DIR",
    "SCENARIO_DIR",
    "RESULTS_DIR",
    "PLUGINS_DIR",
    "ASSETS_DIR",
    "DOCS_DIR",
]

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ARENA_DIR: Path = DATA_DIR / "arenas"
SCENARIO_DIR: Path = DATA_DIR / "scenarios"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
PLUGINS_DIR: Path = PROJECT_ROOT / "plugins"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DOCS_DIR: Path = PROJECT_ROOT / "docs"


def ensure_runtime_dirs() -> None:
    """确保运行期输出目录存在（import 时不做 IO）。"""
    for d in (ARENA_DIR, SCENARIO_DIR, RESULTS_DIR, PLUGINS_DIR / "strategies"):
        d.mkdir(parents=True, exist_ok=True)

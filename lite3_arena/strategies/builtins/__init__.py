"""内置策略包：导入本包即完成 14 个内置策略的 ``@register_strategy`` 注册。

``lite3_arena.strategies.base.ensure_builtins_loaded()`` 会在第一次需要时
导入本模块；因此这里**不能在导入期依赖 core 引擎**（只准依赖 numpy /
types / base），否则 CLI/Web 的 ``list strategies`` 会失败。

新增内置策略的步骤：
1. 在本目录新建 ``<strategy_id>.py``，写 ``@register_strategy`` 类；
2. 在下面 import 一行；
3. 跑 ``pytest tests/test_strategies_*.py``（注册数量/元数据完整性测试会提示漏改）。
"""
from __future__ import annotations

from . import (  # noqa: F401 - 导入即触发注册
    bulldoze,
    edge_guard,
    feint_bait,
    fsm_bait,
    herd_edge,
    hold_center,
    human,
    keep_distance,
    mirror,
    orbit,
    panic_evader,
    pid_chaser,
    random_walk,
    tail_chase,
)
from .bulldoze import Bulldoze
from .edge_guard import EdgeGuard
from .feint_bait import FeintBait
from .fsm_bait import FsmBait
from .herd_edge import HerdEdge
from .hold_center import HoldCenter
from .human import HumanControl
from .keep_distance import KeepDistance
from .mirror import Mirror
from .orbit import Orbit
from .panic_evader import PanicEvader
from .pid_chaser import PidChaser
from .random_walk import RandomWalk
from .tail_chase import TailChase

__all__ = [
    "Bulldoze",
    "EdgeGuard",
    "FeintBait",
    "FsmBait",
    "HerdEdge",
    "HoldCenter",
    "HumanControl",
    "KeepDistance",
    "Mirror",
    "Orbit",
    "PanicEvader",
    "PidChaser",
    "RandomWalk",
    "TailChase",
]

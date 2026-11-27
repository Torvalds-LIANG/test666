"""内置策略包：导入本包即完成全部 ``@register_strategy`` 注册。

``lite3_arena.strategies.base.ensure_builtins_loaded()`` 会在第一次需要时
导入本模块；因此这里**不能在导入期依赖 core 引擎**（只准依赖 numpy /
types / base），否则 CLI/Web 的 ``list strategies`` 会失败。

新增内置策略的步骤：
1. 在本目录新建 ``<strategy_id>.py``，写 ``@register_strategy`` 类；
2. 在下面 import 一行；
3. 跑 ``pytest tests/test_strategies_*.py``（注册数量/元数据完整性测试会提示漏改）。

除 v1.3 契约固定的 14 个内置策略外，本目录还收录了 Game2 备赛中
Kimi / Qoder 两个 agent 产出的全部可用策略（``kimi_*`` / ``qoder_*``），
使它们在 Web/CLI 的策略列表里直接作为预设可选。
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
    kimi_guard,
    learned_game2_herd,
    learned_game2_herd_v2,
    mirror,
    orbit,
    panic_evader,
    pid_chaser,
    qoder_adapt,
    qoder_adapt_balanced,
    qoder_adapt_grad,
    qoder_adapt_hyst,
    qoder_adapt_safe,
    qoder_herd,
    qoder_herd2,
    qoder_herd3,
    qoder_hybrid,
    qoder_patient,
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
from .kimi_guard import KimiAdaptCounter, KimiGuard, KimiPincer
from .learned_game2_herd import LearnedGame2Herd
from .learned_game2_herd_v2 import LearnedGame2HerdV2
from .mirror import Mirror
from .orbit import Orbit
from .panic_evader import PanicEvader
from .pid_chaser import PidChaser
from .qoder_adapt import QoderAdapt
from .qoder_adapt_balanced import QoderAdaptBalanced
from .qoder_adapt_grad import QoderAdaptGrad
from .qoder_adapt_hyst import QoderAdaptHyst
from .qoder_adapt_safe import QoderAdaptSafe
from .qoder_herd import QoderHerd
from .qoder_herd2 import QoderHerd2
from .qoder_herd3 import QoderHerd3
from .qoder_hybrid import QoderHybrid
from .qoder_patient import QoderPatient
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
    "LearnedGame2Herd",
    "LearnedGame2HerdV2",
    "KimiAdaptCounter",
    "KimiGuard",
    "KimiPincer",
    "Mirror",
    "Orbit",
    "PanicEvader",
    "PidChaser",
    "QoderAdapt",
    "QoderAdaptBalanced",
    "QoderAdaptGrad",
    "QoderAdaptHyst",
    "QoderAdaptSafe",
    "QoderHerd",
    "QoderHerd2",
    "QoderHerd3",
    "QoderHybrid",
    "QoderPatient",
    "RandomWalk",
    "TailChase",
]

"""确定性随机数流（DESIGN §9）。

设计原则
--------
- 一场比赛的全部随机性只由 :class:`~lite3_arena.core.types.MatchConfig` 的
  ``seed`` 决定；同 seed + 同配置 + 同环境版本 ⇒ 完全一致的结果。
- **随机流按用途分离**，避免某处多消耗一个随机数导致另一处行为漂移：

  ==========  ==========================================
  spawn       出生点采样（每回合一个子流）
  sensor      每只狗、每回合独立的感知噪声子流
  proc        物理后端的过程噪声（每回合一个子流）
  strategy    策略内部 RNG 的派生种子（通过 MatchContext.seed）
  ==========  ==========================================

- 每次派生都用 ``numpy.random.SeedSequence``，标签经 :func:`stable_int`
  转成稳定整数，因此与调用顺序无关、与平台/哈希随机化无关。
- 策略作者应使用 ``lite3_arena.strategies.base.make_rng(ctx.seed)``；
  直接使用全局 ``random`` / ``np.random`` 不保证可复现（文档已说明）。

本模块只依赖 numpy。
"""
from __future__ import annotations

import zlib
from typing import Final

import numpy as np

__all__ = [
    "SEED_MASK",
    "normalize_seed",
    "stable_int",
    "derive_rng",
    "MatchRandom",
]

#: 把任意整数 seed 截断到非负 63 位，兼容负值/超大值。
SEED_MASK: Final[int] = (1 << 63) - 1


def normalize_seed(seed: int) -> int:
    """把 seed 归一化为 ``[0, 2**63)`` 内的非负整数。"""
    return int(seed) & SEED_MASK


def stable_int(*parts: int | str) -> int:
    """把整数/字符串标签组合成一个稳定的 32 位整数哈希。

    与 Python 内置 ``hash()`` 不同：跨进程、跨运行、跨平台结果一致
    （``hash()`` 对字符串受 PYTHONHASHSEED 影响，禁止用于确定性命名的种子）。
    """
    h = 2166136261  # FNV-1a 32 位偏移基数
    for part in parts:
        if isinstance(part, str):
            value = zlib.crc32(part.encode("utf-8"))
        else:
            value = int(part) & 0xFFFFFFFF
        h = ((h ^ value) * 16777619) & 0xFFFFFFFF
    return h


def derive_rng(seed: int, *tags: int | str) -> np.random.Generator:
    """从 ``seed`` + ``tags`` 派生独立的 numpy Generator（同参数必得同序列）。"""
    ss = np.random.SeedSequence([normalize_seed(seed), stable_int(*tags)])
    return np.random.default_rng(ss)


class MatchRandom:
    """一场对局的随机流工厂（无内部可变状态，派生顺序不影响结果）。

    典型用法（MatchEngine 内部）::

        rngs = MatchRandom(config.seed)
        spawn_rng = rngs.spawn_rng(round_index=0)
        sensor0 = rngs.sensor_rng(dog_id=0, round_index=0)
        proc = rngs.proc_rng(round_index=0)
    """

    def __init__(self, seed: int) -> None:
        self.seed: int = normalize_seed(seed)

    # ---- 物理/流程随机流 ----
    def spawn_rng(self, round_index: int = 0) -> np.random.Generator:
        """出生点采样随机流（每回合独立）。"""
        return derive_rng(self.seed, "spawn", int(round_index))

    def proc_rng(self, round_index: int = 0) -> np.random.Generator:
        """物理过程噪声随机流（每回合独立）。"""
        return derive_rng(self.seed, "proc", int(round_index))

    # ---- 感知随机流 ----
    def sensor_rng(self, dog_id: int, round_index: int = 0) -> np.random.Generator:
        """某只狗某回合的感知噪声随机流（两狗互不影响）。"""
        return derive_rng(self.seed, "sensor", int(dog_id), int(round_index))

    # ---- 策略种子 ----
    def strategy_seed(self, dog_id: int, round_index: int = 0) -> int:
        """给策略 ``MatchContext.seed`` 的派生种子。

        两只狗拿到**不同**的种子（避免同策略镜像同步随机数）；
        同一狗不同回合也不同（增加探索多样性）；但同 seed 的全过程可复现。
        """
        return stable_int(self.seed, "strategy", int(dog_id), int(round_index))

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"MatchRandom(seed={self.seed})"

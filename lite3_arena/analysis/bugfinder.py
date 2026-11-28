"""缺陷（bug）搜索：对指定受害策略做"对手池 × 场景变化"的批量扫描。

目标（DESIGN §0.1 第 6 条）：找出某个策略最容易**被卡住/被骗出界/送分/无法取胜**
的对手与场景，并给出可点击回放的报告——服务"卡对方 bug"玩法。

指标语义（重要）
----------------
一场比赛对 victim 只有三种结局：**胜 / 平 / 负**（碰撞回合双方 0 分属于平局，
victim 并未丢分）。“碰撞/超时/出界”是**问题事件**，它们不是"输"，但会降低
未获胜率与期望得分。因此报告主指标是：

- ``not_won_rate``（未获胜率 = 1 - 胜率，主指标）与 ``loss_rate``（输比赛率）；
- ``expected_score``（期望得分：胜=1 / 平=0.5 / 负=0）；
- 单独的问题事件触发率：``self_out_rate``（自己出界）、``collision_rate``（碰撞）、
  ``timeout_draw_rate``（超时平局）、``fell_rate``（摔倒）、``both_out_rate``、
  ``timeout_loss_rate``（超时判负）、``error_rate``（运行错误）。

扫描维度
--------
- **对手池**：``opponents``（空则自动取已注册策略中的前 ``opponent_limit`` 个）；
- **场地**：``arena_ids``（空则默认场地池前 ``arena_limit`` 个）；
- **感知难度**：``sensors``（旧模式：两只狗使用同一档案逐档扫描）；
  ``victim_sensors`` / ``opponent_sensors`` 可**分侧设置**，未设置的一侧沿用
  ``sensors``；两侧都设置时取笛卡尔积（受害者档 × 对手档）；
- **出生模式**：``spawn_modes``（默认 symmetric / near_edge）；
- **规则变体**：``rules_variants``（默认 official_corrected，可加 experiment_push）；
- **种子**：每个"场景组合"跑 ``seeds`` 场，种子由
  ``(seed_base, combo_index, seed_index)`` 稳定派生。

受害策略固定为 A 方（``side=0``），B 方永远是对手——这样"near_edge 把 A 放在
边界附近"等场景语义稳定。取消/异常语义与锦标赛一致。

回放策略（避免大规模搜索磁盘爆）
--------------------------------
默认 ``save_replays=True`` 但只保存**最差的 ``max_replays`` 场**（默认 12）：
两阶段执行——第一阶段跑完全部场景（不录制），分析出最差场次；第二阶段只重跑
这些场次并开启录制，因此回放文件数量有硬上限，与总场次无关。若引擎结果
不确定导致重跑结果与首轮不同，报告中会记录 ``replay_recheck_mismatches``。

输出
----
``find_bugs`` 返回 :class:`BugReport`（``to_dict()`` 可 JSON 化、``summary()`` 返回
中文摘要），并在 ``out_dir`` 写 ``bug_report.json``、``bug_report.html``、
``bug_matches.csv`` 与 ``replays/``。
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from lite3_arena import RESULTS_DIR
from lite3_arena.analysis.strategy_meta import (
    ensure_autonomous,
    enrich_specs,
    spec_extra,
    strategy_meta_map,
)
from lite3_arena.analysis import metrics as _metrics
from lite3_arena.analysis.report import _CSS, _esc, _fmt, _pct
from lite3_arena.analysis.tournament import (
    _coerce_strategy_spec,
    _execute_tasks,
    _match_task,
    _resolve_engine_factory,
    _strategy_keys,
    derive_match_seed,
    resolve_arena_spec,
    resolve_rules_config,
    resolve_sensor_profile,
    resolve_spawn_config,
)
from lite3_arena.core.types import (
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
    StrategySpec,
    to_dict,
)

__all__ = [
    "BugFindConfig",
    "BugReport",
    "find_bugs",
    "write_bug_report",
    "BUGFIND_SCHEMA",
]

ProgressFn = Callable[[int, int], None]
CancelFn = Callable[[], bool]

BUGFIND_SCHEMA = "lite3arena.bugfind.v1"

_ISSUE_LABELS = _metrics.FAILURE_TYPE_LABELS_ZH
_ISSUE_ORDER = _metrics.FAILURE_TYPES

#: 问题事件在"最差场次"排序中的权重。
_ISSUE_WEIGHTS: dict[str, float] = {
    "loss": 0.0,          # 比赛结果本身已单独计权
    "self_out": 4.0,
    "both_out": 3.0,
    "collision": 1.0,
    "fell": 3.0,
    "timeout_loss": 2.0,
    "timeout_draw": 0.5,
    "error": 12.0,
}

#: 比赛结果在"最差场次"排序中的基础权重。
_RESULT_WEIGHTS: dict[str, float] = {"win": 0.0, "draw": 2.0, "loss": 8.0, "error": 12.0}

#: 场景维度 -> (中文维度名)
_DIMENSIONS: tuple[tuple[str, str], ...] = (
    ("opponent", "对手"),
    ("arena", "场地"),
    ("sensor", "感知组合"),
    ("victim_sensor", "受害者感知"),
    ("opponent_sensor", "对手感知"),
    ("spawn", "出生模式"),
    ("rules", "规则变体"),
)

#: 各维度在 match meta 中对应的键。
_DIMENSION_KEYS: dict[str, str] = {
    "opponent": "opponent_key",
    "arena": "arena_id",
    "sensor": "sensor_id",
    "victim_sensor": "victim_sensor_id",
    "opponent_sensor": "opponent_sensor_id",
    "spawn": "spawn_mode",
    "rules": "rules_id",
}


# ===========================================================================
# 数据契约
# ===========================================================================
def _as_sensor_tuple(value: Any) -> tuple[SensorProfile | str, ...]:
    """把单个传感器档案/名称或可迭代对象统一成 tuple。"""
    if value is None or value == ():
        return ()
    if isinstance(value, (str, SensorProfile, Mapping)):
        return (value,)
    return tuple(value)


@dataclass
class BugFindConfig:
    """缺陷搜索配置。

    CLI 至少会构造 ``victim / opponents / seeds / max_workers / out_dir`` 这 5 个字段；
    其余场景维度都有合理默认值，可直接用默认值跑一次完整扫描。
    """

    victim: StrategySpec
    opponents: tuple[StrategySpec, ...] = ()
    seeds: int = 3
    max_workers: int = 0
    out_dir: str = ""
    # ---- 场景维度 ----
    arena_ids: tuple[str, ...] = ()                 # 空 = 默认场地池（取前 arena_limit 个）
    #: 两侧使用同一感知档并逐档扫描（兼容旧配置/CLI）。
    #: 若下面 victim_sensors / opponent_sensors 任一非空，则改走"分侧感知"逻辑。
    sensors: tuple[SensorProfile | str, ...] = ("ideal", "realistic", "harsh")
    #: 受害者（A 方）单独使用的感知档；空 = 沿用 sensors。
    victim_sensors: tuple[SensorProfile | str, ...] = ()
    #: 其他算法（B 方对手）单独使用的感知档；空 = 沿用 sensors。
    opponent_sensors: tuple[SensorProfile | str, ...] = ()
    spawn_modes: tuple[SpawnConfig | str, ...] = ("symmetric", "near_edge")
    rules_variants: tuple[RulesConfig | str, ...] = ("official_corrected",)
    seed_base: int = 5000
    save_replays: bool = True                       # 只保存最差 max_replays 场的回放
    max_replays: int = 12                           # 回放数量硬上限（0 = 不保存回放）
    arena_limit: int = 3
    opponent_limit: int = 3
    # ---- 引擎/扩展 ----
    backend: str = "planar"
    #: 机器人能力档案（预设名），Game2 备赛默认原厂步态档
    robot: str = "lite3_factory"
    engine_factory: str = ""
    plugin_dir: str = ""
    preload_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.victim = _coerce_strategy_spec(self.victim)
        if not isinstance(self.opponents, tuple):
            self.opponents = tuple(self.opponents or ())
        self.opponents = tuple(_coerce_strategy_spec(o) for o in self.opponents)
        if not isinstance(self.arena_ids, tuple):
            self.arena_ids = tuple(self.arena_ids or ())
        self.sensors = _as_sensor_tuple(self.sensors)
        if not self.sensors:
            self.sensors = ("realistic",)
        self.victim_sensors = _as_sensor_tuple(self.victim_sensors)
        self.opponent_sensors = _as_sensor_tuple(self.opponent_sensors)
        if not isinstance(self.spawn_modes, tuple):
            self.spawn_modes = (self.spawn_modes,)
        if not self.spawn_modes:
            self.spawn_modes = ("symmetric",)
        if not isinstance(self.rules_variants, tuple):
            self.rules_variants = (self.rules_variants,)
        if not self.rules_variants:
            self.rules_variants = ("official_corrected",)
        if not isinstance(self.preload_modules, tuple):
            self.preload_modules = tuple(self.preload_modules or ())
        self.seeds = int(self.seeds)
        self.seed_base = int(self.seed_base)
        self.max_workers = int(self.max_workers)
        self.arena_limit = int(self.arena_limit)
        self.opponent_limit = int(self.opponent_limit)
        self.max_replays = max(0, int(self.max_replays))
        self.save_replays = bool(self.save_replays)
        self.out_dir = str(self.out_dir or "")
        if self.seeds < 1:
            raise ValueError("BugFindConfig.seeds 必须 >= 1")
        if self.arena_limit < 1 or self.opponent_limit < 1:
            raise ValueError("arena_limit / opponent_limit 必须 >= 1")

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class BugReport:
    """缺陷搜索结果（中文报告字段 + 结构化数据，可 JSON 化）。"""

    schema_version: str = BUGFIND_SCHEMA
    config: dict = field(default_factory=dict)
    victim: dict = field(default_factory=dict)
    opponents: tuple[dict, ...] = ()
    total_matches: int = 0
    total_planned: int = 0
    # ---- 比赛结果（victim 视角）----
    wins: int = 0
    losses: int = 0
    draws: int = 0
    errors: int = 0
    win_rate: float = 0.0
    loss_rate: float = 0.0
    draw_rate: float = 0.0
    not_won_rate: float = 0.0
    expected_score: float = 0.0
    not_won_matches: int = 0
    loss_matches: int = 0
    draw_matches: int = 0
    # ---- 问题事件（可叠加，按比赛计数）----
    issue_matches: int = 0
    issue_rate: float = 0.0
    failure_type_counts: dict = field(default_factory=dict)
    failure_type_ratios: dict = field(default_factory=dict)
    failure_type_ratios_issue: dict = field(default_factory=dict)
    failure_type_labels: dict = field(default_factory=dict)
    round_outcome_counts: dict = field(default_factory=dict)
    round_outcome_labels: dict = field(default_factory=dict)
    # ---- 排名与明细 ----
    worst_scenarios: tuple[dict, ...] = ()
    worst_matches: tuple[dict, ...] = ()
    scenario_table: tuple[dict, ...] = ()
    by_dimension: dict = field(default_factory=dict)
    matches: tuple[dict, ...] = ()
    # ---- 回放 ----
    replay_ids: tuple[str, ...] = ()
    replays_saved: int = 0
    replay_recheck_mismatches: int = 0
    # ---- 元信息 ----
    elapsed_s: float = 0.0
    out_dir: str = ""
    generated_at: str = ""
    summary_text: str = ""
    notes: tuple[str, ...] = ()
    cancelled: bool = False
    # ---- 兼容字段（旧版 Web/CLI 展示用，含义见 notes）----
    failed_matches: int = 0
    failure_rate: float = 0.0
    clean_matches: int = 0

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)

    def summary(self) -> str:
        """返回中文多行摘要（CLI 可直接打印）。"""
        if self.summary_text:
            return self.summary_text
        return (
            f"【缺陷搜索】受害策略：{self.victim.get('display_name') or self.victim.get('id')}；"
            f"完成 {self.total_matches} 场，未获胜率 {_pct(self.not_won_rate)}，"
            f"期望得分 {_fmt(self.expected_score, 3)}"
        )


@dataclass
class _Scenario:
    """内部使用：一次扫描中的场景组合。"""

    combo_index: int
    opponent: StrategySpec
    arena: ArenaSpec
    victim_sensor: SensorProfile
    opponent_sensor: SensorProfile
    sensor_label: str
    spawn: SpawnConfig
    rules: RulesConfig
    rules_id: str


# ===========================================================================
# 辅助
# ===========================================================================
def _default_out_dir() -> Path:
    base = time.strftime("bugfind_%Y%m%d_%H%M%S")
    candidate = RESULTS_DIR / base
    suffix = 2
    while candidate.exists():
        candidate = RESULTS_DIR / f"{base}_{suffix}"
        suffix += 1
    return candidate


def _result_dir(cfg: BugFindConfig) -> Path:
    target = Path(cfg.out_dir) if cfg.out_dir else _default_out_dir()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _rule_entry(value: RulesConfig | str | Mapping[str, Any]) -> tuple[str, RulesConfig]:
    if isinstance(value, RulesConfig):
        return (str(value.description or "custom"), value)
    if isinstance(value, Mapping):
        rules = RulesConfig.from_dict(dict(value))
        return (str(rules.description or "custom"), rules)
    resolved = resolve_rules_config(value)
    return (str(value), resolved)


def _default_opponents(victim: StrategySpec, limit: int) -> tuple[StrategySpec, ...]:
    specs: list[StrategySpec] = []
    try:
        from lite3_arena.strategies.base import list_strategies

        classes = list_strategies()
    except Exception:  # pragma: no cover - 策略库未就绪
        classes = []
    for cls in classes:
        cls_id = str(getattr(cls, "id", ""))
        if not cls_id or cls_id == victim.id or cls_id == "human":
            continue
        specs.append(StrategySpec(id=cls_id, display_name=str(getattr(cls, "name", "") or cls_id)))
        if len(specs) >= int(limit):
            break
    if not specs:
        raise ValueError("未能自动解析默认对手池（内置策略库可能未就绪）；请显式传入 opponents。")
    return tuple(specs)


def _sensor_id(sensor: SensorProfile) -> str:
    """传感器档案的稳定短 id（自定义档案没有 id 时退回 name）。"""
    return str(getattr(sensor, "id", "") or getattr(sensor, "name", "") or "custom")


def _sensor_pair_label(victim_sensor: SensorProfile, opponent_sensor: SensorProfile) -> str:
    """把分侧感知压成一个组合 label，兼容旧报告里的 sensor 维度。"""
    v = _sensor_id(victim_sensor)
    o = _sensor_id(opponent_sensor)
    return v if v == o else f"{v}→{o}"


def _scene_label(meta: Mapping[str, Any]) -> str:
    victim_sensor = str(meta.get("victim_sensor_id") or meta.get("sensor_id") or "—")
    opponent_sensor = str(meta.get("opponent_sensor_id") or meta.get("sensor_id") or "—")
    if victim_sensor == opponent_sensor:
        sensor_text = victim_sensor
    else:
        sensor_text = f"受害者:{victim_sensor}/对手:{opponent_sensor}"
    return (
        f"对手={meta.get('opponent_name') or meta.get('opponent_key')}"
        f" / 场地={meta.get('arena_id')}"
        f" / 感知={sensor_text}"
        f" / 出生={meta.get('spawn_mode')}"
        f" / 规则={meta.get('rules_id')}"
    )


def _scenarios(cfg: BugFindConfig) -> list[_Scenario]:
    opponents = list(cfg.opponents) or list(_default_opponents(cfg.victim, cfg.opponent_limit))
    if cfg.arena_ids:
        arenas = [resolve_arena_spec(a) for a in cfg.arena_ids]
    else:
        from lite3_arena.analysis.tournament import _default_arena_pool

        arenas = list(_default_arena_pool())[: cfg.arena_limit]
    if not arenas:
        raise ValueError("场地池为空：无法做缺陷搜索")
    legacy_sensors = [resolve_sensor_profile(s) for s in cfg.sensors] or [SensorProfile()]
    if cfg.victim_sensors or cfg.opponent_sensors:
        # 分侧感知：受害者档 × 对手档。只设一侧时，另一侧沿用 legacy sensors。
        victim_sensors = [
            resolve_sensor_profile(s) for s in (cfg.victim_sensors or cfg.sensors)
        ] or [SensorProfile()]
        opponent_sensors = [
            resolve_sensor_profile(s) for s in (cfg.opponent_sensors or cfg.sensors)
        ] or [SensorProfile()]
        sensor_pairs = [
            (victim_sensor, opponent_sensor)
            for victim_sensor in victim_sensors
            for opponent_sensor in opponent_sensors
        ]
    else:
        # 旧行为：两侧使用同一个感知档逐档扫描。
        sensor_pairs = [(sensor, sensor) for sensor in legacy_sensors]
    spawns = [resolve_spawn_config(s) for s in cfg.spawn_modes] or [SpawnConfig()]
    rules_entries = [_rule_entry(r) for r in cfg.rules_variants] or [("official_corrected", RulesConfig())]
    combos: list[_Scenario] = []
    combo_index = 0
    for opponent in opponents:
        for rules_id, rules in rules_entries:
            for arena in arenas:
                for victim_sensor, opponent_sensor in sensor_pairs:
                    for spawn in spawns:
                        combo_index += 1
                        combos.append(
                            _Scenario(
                                combo_index=combo_index,
                                opponent=opponent,
                                arena=arena,
                                victim_sensor=victim_sensor,
                                opponent_sensor=opponent_sensor,
                                sensor_label=_sensor_pair_label(victim_sensor, opponent_sensor),
                                spawn=spawn,
                                rules=rules,
                                rules_id=rules_id,
                            )
                        )
    return combos


# ===========================================================================
# 场景聚合
# ===========================================================================
def _new_bucket(label: str) -> dict[str, Any]:
    return {
        "label": label,
        "matches": 0,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "errors": 0,
        "issue_matches": 0,
        "issue_counts": {t: 0 for t in _ISSUE_ORDER},
        "expected_score_sum": 0.0,
        "score_margin_sum": 0.0,
        "replay_ids": [],
        "replay_paths": [],
        "example_match_index": None,
    }


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    matches = int(bucket["matches"])
    issue_type_counts = {t: int(c) for t, c in bucket["issue_counts"].items() if c}

    def _rate(key: str) -> float:
        count = issue_type_counts.get(key, 0)
        return round(count / matches, 6) if matches else 0.0

    finalized = {
        "label": bucket["label"],
        "matches": matches,
        "wins": bucket["wins"],
        "losses": bucket["losses"],
        "draws": bucket["draws"],
        "errors": bucket["errors"],
        "win_rate": round(bucket["wins"] / matches, 6) if matches else 0.0,
        "loss_rate": round(bucket["losses"] / matches, 6) if matches else 0.0,
        "draw_rate": round(bucket["draws"] / matches, 6) if matches else 0.0,
        "not_won_rate": round((matches - bucket["wins"]) / matches, 6) if matches else 0.0,
        "expected_score": round(bucket["expected_score_sum"] / matches, 6) if matches else 0.0,
        "avg_score_margin": round(bucket["score_margin_sum"] / matches, 6) if matches else 0.0,
        "issue_matches": bucket["issue_matches"],
        "issue_rate": round(bucket["issue_matches"] / matches, 6) if matches else 0.0,
        "issue_type_counts": issue_type_counts,
        "issue_type_labels": {_ISSUE_LABELS[t]: c for t, c in issue_type_counts.items()},
        "issue_type_rates": {t: _rate(t) for t in issue_type_counts},
        "self_out_rate": _rate("self_out"),
        "both_out_rate": _rate("both_out"),
        "collision_rate": _rate("collision"),
        "fell_rate": _rate("fell"),
        "timeout_draw_rate": _rate("timeout_draw"),
        "timeout_loss_rate": _rate("timeout_loss"),
        "loss_event_rate": _rate("loss"),
        "error_rate": _rate("error"),
        "replay_ids": list(bucket["replay_ids"][:3]),
        "replay_paths": list(bucket["replay_paths"][:3]),
        "example_match_index": bucket["example_match_index"],
    }
    if "combo_index" in bucket:
        finalized["combo_index"] = bucket["combo_index"]
        finalized["scene_label"] = bucket["label"]
    if "value" in bucket:
        finalized["value"] = bucket["value"]
    return finalized


def _worst_sort_key(item: Mapping[str, Any]) -> tuple:
    """最差场景排序：期望得分升序 → 输比赛率降序 → 未获胜率降序 → 自己出界率降序。"""
    return (
        float(item.get("expected_score", 0.0)),
        -float(item.get("loss_rate", 0.0)),
        -float(item.get("not_won_rate", 0.0)),
        -float(item.get("self_out_rate", 0.0)),
        -float(item.get("collision_rate", 0.0)),
        int(item.get("combo_index", 0)),
    )


# ===========================================================================
# 结果分析
# ===========================================================================
def _analyse(
    *,
    cfg: BugFindConfig,
    matches: Sequence[dict[str, Any]],
    metas: Sequence[Mapping[str, Any]],
    victim: StrategySpec,
    combos: Sequence[_Scenario],
    elapsed_s: float,
    cancelled: bool,
    planned: int,
    out_dir: Path,
) -> BugReport:
    total = len(matches)
    wins = losses = draws = errors = 0
    expected_scores: list[float] = []
    issue_matches = 0
    issue_counts = {t: 0 for t in _ISSUE_ORDER}
    round_counts: dict[str, int] = {}
    scenario_buckets: dict[int, dict[str, Any]] = {}
    dimension_buckets: dict[str, dict[str, dict[str, Any]]] = {dim: {} for dim, _ in _DIMENSIONS}
    match_records: list[dict[str, Any]] = []
    worst_candidates: list[dict[str, Any]] = []

    combo_meta = {c.combo_index: c for c in combos}
    for summary, meta in zip(matches, metas):
        combo = combo_meta.get(int(meta["combo_index"]))
        result_type = _metrics.victim_result(summary, 0)
        expected = _metrics.victim_expected_score(summary, 0)
        issue_types = _metrics.victim_failure_types(summary, 0)
        score = summary.get("score") or [0.0, 0.0]
        try:
            score = [float(score[0]), float(score[1])]
        except (TypeError, ValueError, IndexError):
            score = [0.0, 0.0]
        margin = round(score[0] - score[1], 4)
        winner = summary.get("winner")
        try:
            winner = None if winner is None else int(winner)
        except (TypeError, ValueError):
            winner = None

        if result_type == "win":
            wins += 1
        elif result_type == "loss":
            losses += 1
        elif result_type == "draw":
            draws += 1
        else:
            errors += 1
        if expected is not None:
            expected_scores.append(float(expected))
        if issue_types:
            issue_matches += 1
            for t in issue_types:
                issue_counts[t] += 1
        for round_info in _metrics.normalize_rounds(summary.get("rounds") or (), 0):
            role = round_info["role_outcome"]
            round_counts[role] = round_counts.get(role, 0) + 1

        replay_id = summary.get("replay_id")
        replay_path = summary.get("replay_path")
        record = {
            "index": summary.get("index"),
            "combo_index": meta["combo_index"],
            "opponent_key": meta["opponent_key"],
            "opponent_name": meta["opponent_name"],
            "arena_id": meta["arena_id"],
            "sensor_id": meta["sensor_id"],
            "victim_sensor_id": meta.get("victim_sensor_id", meta["sensor_id"]),
            "opponent_sensor_id": meta.get("opponent_sensor_id", meta["sensor_id"]),
            "spawn_mode": meta["spawn_mode"],
            "rules_id": meta["rules_id"],
            "seed_index": meta.get("seed_index"),
            "seed": summary.get("seed"),
            "score": score,
            "score_margin": margin,
            "winner": winner,
            "result": result_type,
            "victim_won": result_type == "win",
            "not_won": result_type != "win",
            "expected_score": expected,
            "failure_types": issue_types,
            "issue_types": issue_types,
            "failed": bool(issue_types),
            "error": summary.get("error"),
            "round_outcomes": [r["outcome"] for r in _metrics.normalize_rounds(summary.get("rounds") or (), 0)],
            "replay_id": replay_id,
            "replay_path": replay_path,
            "elapsed_s": summary.get("elapsed_s"),
            "scene_label": _scene_label(meta),
        }
        match_records.append(record)

        # 场景组合聚合
        combo_index = int(meta["combo_index"])
        bucket = scenario_buckets.get(combo_index)
        if bucket is None:
            bucket = scenario_buckets[combo_index] = _new_bucket(_scene_label(meta))
            bucket["combo_index"] = combo_index
            for key in ("opponent_key", "opponent_name", "arena_id", "sensor_id",
                        "victim_sensor_id", "opponent_sensor_id", "spawn_mode", "rules_id"):
                bucket[key] = meta[key]
            if combo is not None:
                bucket["rules_id"] = combo.rules_id
        _update_bucket(bucket, result_type, expected, margin, issue_types, record["index"])
        if replay_id and issue_types and len(bucket["replay_ids"]) < 3:
            bucket["replay_ids"].append(str(replay_id))
            if replay_path:
                bucket["replay_paths"].append(str(replay_path))

        # 各维度聚合
        for dim, _label in _DIMENSIONS:
            value = str(meta.get(_DIMENSION_KEYS[dim]) or "—")
            dim_bucket = dimension_buckets[dim].get(value)
            if dim_bucket is None:
                dim_bucket = dimension_buckets[dim][value] = _new_bucket(value)
                dim_bucket["value"] = value
            _update_bucket(dim_bucket, result_type, expected, margin, issue_types, record["index"])

        # 最差场次候选
        if issue_types or result_type in ("loss", "error"):
            severity = _severity(record)
            worst_candidates.append({**record, "severity": severity})

    not_won_matches = total - wins
    expected_score = (sum(expected_scores) / len(expected_scores)) if expected_scores else 0.0
    failure_type_ratios = {
        t: round(c / total, 6) if total else 0.0 for t, c in issue_counts.items()
    }
    failure_type_ratios_issue = {
        t: round(c / issue_matches, 6) if issue_matches else 0.0 for t, c in issue_counts.items()
    }

    scenario_table: list[dict[str, Any]] = [
        _finalize_bucket(bucket) for bucket in scenario_buckets.values()
    ]
    scenario_table.sort(key=_worst_sort_key)
    worst_scenarios = [
        {**item, "rank": rank} for rank, item in enumerate(scenario_table[:10], start=1)
    ]

    by_dimension: dict[str, dict[str, Any]] = {}
    for dim, dim_label in _DIMENSIONS:
        rows = [_finalize_bucket(bucket) for bucket in dimension_buckets[dim].values()]
        rows.sort(key=_worst_sort_key)
        for rank, row in enumerate(rows, start=1):
            row["rank"] = rank
        by_dimension[dim] = {"label": dim_label, "rows": rows}

    worst_candidates.sort(
        key=lambda item: (
            -float(item.get("severity", 0.0)),
            float(item.get("expected_score") if item.get("expected_score") is not None else 0.0),
            int(item.get("index", 0)),
        )
    )
    # 展示与回放都需要"最差场次"；数量取 max(10, max_replays)，保证回放上限可被用满
    worst_matches = worst_candidates[: max(10, int(cfg.max_replays))]

    round_outcome_labels = {
        _metrics.ROLE_OUTCOME_LABELS_ZH.get(k, k): v for k, v in round_counts.items()
    }

    report_meta = strategy_meta_map(cfg.plugin_dir)
    victim_dict = {**to_dict(victim), **spec_extra(report_meta, victim.id)}
    opponent_dicts = [
        {**to_dict(o), **spec_extra(report_meta, o.id)}
        for o in {c.opponent.id: c.opponent for c in combos}.values()
    ]
    report = BugReport(
        schema_version=BUGFIND_SCHEMA,
        config={
            "victim": victim_dict,
            "opponents": opponent_dicts,
            "seeds": cfg.seeds,
            "seed_base": cfg.seed_base,
            "arena_ids": sorted({c.arena.id for c in combos}),
            "sensors": sorted({c.sensor_label for c in combos}),
            "victim_sensors": sorted({_sensor_id(c.victim_sensor) for c in combos}),
            "opponent_sensors": sorted({_sensor_id(c.opponent_sensor) for c in combos}),
            "spawn_modes": sorted({c.spawn.mode for c in combos}),
            "rules_variants": sorted({c.rules_id for c in combos}),
            "max_workers": cfg.max_workers,
            "backend": cfg.backend,
            "engine_factory": cfg.engine_factory,
            "save_replays": cfg.save_replays,
            "max_replays": cfg.max_replays,
            "out_dir": str(out_dir),
            "total_combos": len(combos),
            "total_planned_matches": planned,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        victim=victim_dict,
        opponents=tuple(opponent_dicts),
        total_matches=total,
        total_planned=planned,
        wins=wins,
        losses=losses,
        draws=draws,
        errors=errors,
        win_rate=round(wins / total, 6) if total else 0.0,
        loss_rate=round(losses / total, 6) if total else 0.0,
        draw_rate=round(draws / total, 6) if total else 0.0,
        not_won_rate=round(not_won_matches / total, 6) if total else 0.0,
        expected_score=round(expected_score, 6),
        not_won_matches=not_won_matches,
        loss_matches=losses,
        draw_matches=draws,
        issue_matches=issue_matches,
        issue_rate=round(issue_matches / total, 6) if total else 0.0,
        failure_type_counts={t: c for t, c in issue_counts.items() if c},
        failure_type_ratios={t: v for t, v in failure_type_ratios.items() if issue_counts[t]},
        failure_type_ratios_issue={t: v for t, v in failure_type_ratios_issue.items() if issue_counts[t]},
        failure_type_labels={_ISSUE_LABELS[t]: c for t, c in issue_counts.items() if c},
        round_outcome_counts=round_counts,
        round_outcome_labels=round_outcome_labels,
        worst_scenarios=tuple(worst_scenarios),
        worst_matches=tuple(worst_matches),
        scenario_table=tuple(scenario_table),
        by_dimension=by_dimension,
        matches=tuple(match_records),
        elapsed_s=round(float(elapsed_s), 4),
        out_dir=str(out_dir),
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        cancelled=bool(cancelled),
        failed_matches=not_won_matches,
        failure_rate=round(not_won_matches / total, 6) if total else 0.0,
        clean_matches=wins,
        notes=(
            "受害策略固定为 A 方（side=0），对手为 B 方；每场=胜/平/负三态（碰撞回合双方 0 分属于平局）。",
            "主指标：未获胜率 not_won_rate、期望得分 expected_score（胜=1/平=0.5/负=0）、输比赛率 loss_rate。",
            "问题事件（可叠加，不是'输'）：自己出界 self_out、碰撞 collision、双方同时出界 both_out、"
            "摔倒 fell、超时平局 timeout_draw、超时判负 timeout_loss、运行错误 error；"
            "failure_type_ratios 的分母是全部场次。",
            "最差场景按 expected_score 升序、loss_rate/not_won_rate/self_out_rate 降序排序；"
            "最差场次按结果+问题事件加权排序。",
            "回放：默认只保存最差 max_replays 场（默认 12），与总场次无关，避免大规模搜索磁盘膨胀。",
            "兼容字段：failed_matches = 未获胜场次，failure_rate = 未获胜率，clean_matches = 获胜场次。",
        ),
    )
    report.summary_text = _summary_text(report)
    return report


def _update_bucket(bucket: dict[str, Any], result_type: str, expected: float | None,
                   margin: float, issue_types: Sequence[str], match_index: Any) -> None:
    bucket["matches"] += 1
    if result_type == "win":
        bucket["wins"] += 1
    elif result_type == "loss":
        bucket["losses"] += 1
    elif result_type == "draw":
        bucket["draws"] += 1
    else:
        bucket["errors"] += 1
    if expected is not None:
        bucket["expected_score_sum"] += float(expected)
    bucket["score_margin_sum"] += margin
    if issue_types:
        bucket["issue_matches"] += 1
        if bucket.get("example_match_index") is None:
            bucket["example_match_index"] = match_index
    for t in issue_types:
        bucket["issue_counts"][t] += 1


def _severity(record: Mapping[str, Any]) -> float:
    value = _RESULT_WEIGHTS.get(str(record.get("result")), 0.0)
    for t in record.get("failure_types") or ():
        value += _ISSUE_WEIGHTS.get(str(t), 0.0)
    expected = record.get("expected_score")
    value -= 2.0 * (float(expected) if expected is not None else 0.0)
    return round(value, 4)


def _summary_text(report: BugReport) -> str:
    victim_name = str(report.victim.get("display_name") or report.victim.get("id"))
    lines = [
        f"【缺陷搜索报告】受害策略：{victim_name}（{report.victim.get('id')}）",
        f"计划 {report.total_planned} 场，完成 {report.total_matches} 场"
        + ("（已取消，结果为部分数据）" if report.cancelled else ""),
        f"结果：获胜 {report.wins} 场（胜率 {_pct(report.win_rate)}），"
        f"未获胜 {report.not_won_matches} 场（未获胜率 {_pct(report.not_won_rate)}）；"
        f"其中输比赛 {report.losses} 场、平局 {report.draws} 场、运行错误 {report.errors} 场；"
        f"期望得分 {_fmt(report.expected_score, 3)}（胜=1/平=0.5/负=0）",
    ]
    if report.failure_type_counts:
        parts = [
            f"{label} {report.failure_type_counts.get(key, 0)} 场"
            f"（{_pct(report.failure_type_ratios.get(key))}）"
            for key, label in _ISSUE_LABELS.items()
            if report.failure_type_counts.get(key, 0)
        ]
        lines.append("问题事件（可叠加，分母=全部场次）：" + "、".join(parts))
    if report.worst_scenarios:
        lines.append("最差场景 Top5（按期望得分升序）：")
        for item in report.worst_scenarios[:5]:
            replay = ""
            if item.get("replay_paths"):
                replay = f" 回放: {item['replay_paths'][0]}"
            lines.append(
                f"  {item.get('rank')}. {item.get('scene_label')}："
                f"期望得分 {_fmt(item.get('expected_score'), 3)}，"
                f"未获胜率 {_pct(item.get('not_won_rate'))}，"
                f"输比赛率 {_pct(item.get('loss_rate'))}，"
                f"自己出界率 {_pct(item.get('self_out_rate'))}，"
                f"碰撞率 {_pct(item.get('collision_rate'))}"
                f"（{item.get('matches')} 场）{replay}"
            )
    for dim in ("sensor", "victim_sensor", "opponent_sensor", "spawn"):
        rows = (report.by_dimension.get(dim) or {}).get("rows") or []
        if len(rows) >= 2:
            lines.append(
                f"{report.by_dimension[dim].get('label')}对比（期望得分/未获胜率）："
                + "、".join(
                    f"{row.get('value')} {_fmt(row.get('expected_score'), 3)}/{_pct(row.get('not_won_rate'))}"
                    for row in rows
                )
            )
    if report.replays_saved:
        lines.append(
            f"已保存最差 {report.replays_saved} 场回放"
            f"（上限 max_replays={report.config.get('max_replays')}，目录：{report.out_dir}/replays）"
        )
    else:
        lines.append("未保存回放（save_replays=false / max_replays=0）")
    lines.append(
        "提示：优先看'自己出界率/超时平局率'高的场景（说明边界判断或终局处理有 bug），"
        "再看'输比赛率'高的对手（说明被压制）。"
    )
    return "\n".join(lines)


# ===========================================================================
# 输出
# ===========================================================================
def _dimension_table_html(report: BugReport) -> str:
    sections: list[str] = []
    for dim, payload in report.by_dimension.items():
        rows = payload.get("rows") or []
        if not rows:
            continue
        body = "".join(
            "<tr>"
            f"<td>{_esc(row.get('value'))}</td>"
            f"<td class='num'>{_esc(row.get('matches'))}</td>"
            f"<td class='num'>{_fmt(row.get('expected_score'), 3)}</td>"
            f"<td class='num'>{_pct(row.get('win_rate'))}</td>"
            f"<td class='num'>{_pct(row.get('not_won_rate'))}</td>"
            f"<td class='num'>{_pct(row.get('loss_rate'))}</td>"
            f"<td class='num'>{_pct(row.get('self_out_rate'))}</td>"
            f"<td class='num'>{_pct(row.get('collision_rate'))}</td>"
            f"<td>{_esc('、'.join(row.get('issue_type_labels', {}).keys()))}</td>"
            "</tr>"
            for row in rows
        )
        sections.append(
            f"<section><h2>{_esc(payload.get('label', dim))}维度</h2>"
            "<table class='data'><thead><tr><th>取值</th><th>场次</th><th>期望得分</th>"
            "<th>胜率</th><th>未获胜率</th><th>输比赛率</th><th>自己出界率</th>"
            "<th>碰撞率</th><th>问题事件</th></tr></thead>"
            f"<tbody>{body}</tbody></table></section>"
        )
    return "".join(sections)


def _write_bug_html(report: BugReport, out_path: Path, generated_at: str) -> Path:
    victim_name = str(report.victim.get("display_name") or report.victim.get("id"))

    def _issue_table() -> str:
        rows = []
        for key in _ISSUE_ORDER:
            count = int(report.failure_type_counts.get(key, 0) or 0)
            if not count:
                continue
            rows.append(
                "<tr>"
                f"<td>{_esc(_ISSUE_LABELS.get(key, key))}</td><td><code>{_esc(key)}</code></td>"
                f"<td class='num'>{count}</td>"
                f"<td class='num'>{_pct(report.failure_type_ratios.get(key))}</td>"
                f"<td class='num'>{_pct(report.failure_type_ratios_issue.get(key))}</td>"
                "</tr>"
            )
        return "".join(rows) or "<tr><td colspan='5'>未触发任何问题事件 🎉</td></tr>"

    def _scenario_rows() -> str:
        rows = []
        for item in report.worst_scenarios:
            links = "、".join(
                f'<a href="{_esc(path)}">回放{i + 1}</a>'
                for i, path in enumerate(item.get("replay_paths") or ())
            )
            rows.append(
                "<tr>"
                f"<td class='num'>{_esc(item.get('rank'))}</td>"
                f"<td>{_esc(item.get('scene_label'))}</td>"
                f"<td class='num'>{_esc(item.get('matches'))}</td>"
                f"<td class='num'>{_fmt(item.get('expected_score'), 3)}</td>"
                f"<td class='num'>{_pct(item.get('not_won_rate'))}</td>"
                f"<td class='num'>{_pct(item.get('loss_rate'))}</td>"
                f"<td class='num'>{_pct(item.get('self_out_rate'))}</td>"
                f"<td class='num'>{_pct(item.get('collision_rate'))}</td>"
                f"<td>{_esc('、'.join(item.get('issue_type_labels', {}).keys()))}</td>"
                f"<td>{links}</td>"
                "</tr>"
            )
        return "".join(rows) or "<tr><td colspan='10'>无最差场景</td></tr>"

    matches_body = "".join(
        "<tr>"
        f"<td class='num'>{_esc(item.get('index'))}</td>"
        f"<td>{_esc(item.get('scene_label'))}</td>"
        f"<td class='num'>{_esc(item.get('seed'))}</td>"
        f"<td class='num'>{_fmt((item.get('score') or [0, 0])[0], 1)} : "
        f"{_fmt((item.get('score') or [0, 0])[1], 1)}</td>"
        f"<td>{_esc({'win': '胜', 'loss': '负', 'draw': '平', 'error': '错误'}.get(item.get('result'), item.get('result')))}</td>"
        f"<td class='num'>{_fmt(item.get('expected_score'), 2)}</td>"
        f"<td>{_esc('、'.join(_ISSUE_LABELS.get(t, t) for t in item.get('failure_types') or ()))}</td>"
        f"<td>{_esc(item.get('error') or '')}</td>"
        f"<td>{'<a href=\"' + _esc(item.get('replay_path')) + '\">回放</a>' if item.get('replay_path') else ''}</td>"
        "</tr>"
        for item in report.matches[:300]
    )
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>缺陷搜索报告 · {_esc(victim_name)}</title>
<style>{_CSS}</style></head>
<body><main>
<header><h1>Lite3 策略缺陷搜索报告</h1>
<div class="sub">受害策略：{_esc(victim_name)}（{_esc(report.victim.get("id"))}） ·
生成时间：{_esc(generated_at)} · 输出目录：{_esc(report.out_dir)}</div></header>
<div class="banner {'warn' if report.not_won_rate > 0.5 else 'ok'}">
完成 {report.total_matches} 场：获胜 {report.wins}（胜率 {_pct(report.win_rate)}），
未获胜 {report.not_won_matches}（未获胜率 {_pct(report.not_won_rate)}）；输比赛 {report.losses}、
平局 {report.draws}、错误 {report.errors}；期望得分 {_fmt(report.expected_score, 3)}（胜=1/平=0.5/负=0）
</div>
<section><h2>问题事件分布（可叠加，不是"输"）</h2>
<table class="data"><thead><tr><th>问题事件</th><th>key</th><th>触发场次</th>
<th>占全部场次</th><th>占未获胜场次</th></tr></thead><tbody>{_issue_table()}</tbody></table>
<p class="muted">碰撞回合双方 0 分（平局）；超时平局双方不得分。它们会拉低未获胜率/期望得分，但不是胜负。</p>
<p class="muted">回合结局（victim 视角）：{_esc(json.dumps(report.round_outcome_labels, ensure_ascii=False))}</p>
</section>
<section><h2>最差场景排名（按期望得分升序）</h2>
<table class="data"><thead><tr><th>#</th><th>场景</th><th>场次</th><th>期望得分</th>
<th>未获胜率</th><th>输比赛率</th><th>自己出界率</th><th>碰撞率</th><th>问题事件</th>
<th>回放</th></tr></thead><tbody>{_scenario_rows()}</tbody></table></section>
{_dimension_table_html(report)}
<section><h2>回放</h2>
<p class="muted">已保存最差 {report.replays_saved} 场回放（上限 max_replays={report.config.get('max_replays')}），
位于 <code>replays/</code> 目录（相对本页面）。</p></section>
<section><h2>对局明细（前 300 场）</h2>
<div class="scroll"><table class="data compact"><thead><tr><th>#</th><th>场景</th><th>种子</th>
<th>比分</th><th>结果</th><th>期望得分</th><th>问题事件</th><th>错误</th><th>回放</th></tr></thead>
<tbody>{matches_body}</tbody></table></div></section>
<footer>由 Lite3 对抗策略仿真平台 ANALYSIS 层生成 · 完整字段见 bug_report.json · 页面自包含</footer>
</main></body></html>
"""
    out_path.write_text(html_text, encoding="utf-8")
    return out_path


def write_bug_report(report: BugReport, out_dir: str | Path | None = None) -> Path:
    """把 BugReport 写盘，返回 ``bug_report.json`` 路径。

    生成 ``bug_report.json``（完整结构化结果）、``bug_report.html``（中文自包含页面）、
    ``bug_matches.csv``（每场一行）。
    """
    if not isinstance(report, BugReport):
        raise TypeError(f"write_bug_report 需要 BugReport，得到 {type(report).__name__}")
    target = Path(out_dir) if out_dir is not None else Path(report.out_dir or _default_out_dir())
    target.mkdir(parents=True, exist_ok=True)
    generated_at = report.generated_at or time.strftime("%Y-%m-%d %H:%M:%S")
    json_path = target / "bug_report.json"
    json_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_bug_html(report, target / "bug_report.html", generated_at)
    rows = []
    for item in report.matches:
        rows.append(
            {
                "index": item.get("index"),
                "combo_index": item.get("combo_index"),
                "opponent_key": item.get("opponent_key"),
                "arena_id": item.get("arena_id"),
                "sensor_id": item.get("sensor_id"),
                "victim_sensor_id": item.get("victim_sensor_id"),
                "opponent_sensor_id": item.get("opponent_sensor_id"),
                "spawn_mode": item.get("spawn_mode"),
                "rules_id": item.get("rules_id"),
                "seed": item.get("seed"),
                "score_victim": (item.get("score") or [0, 0])[0],
                "score_opponent": (item.get("score") or [0, 0])[1],
                "winner": item.get("winner"),
                "result": item.get("result"),
                "expected_score": item.get("expected_score"),
                "victim_won": item.get("victim_won"),
                "issue_types": "|".join(item.get("failure_types") or ()),
                "error": item.get("error") or "",
                "replay_id": item.get("replay_id") or "",
                "replay_path": item.get("replay_path") or "",
                "scene_label": item.get("scene_label"),
            }
        )
    if rows:
        with (target / "bug_matches.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return json_path


# ===========================================================================
# 对外入口
# ===========================================================================
def _resolve_robot_profile(name: str):
    try:
        from lite3_arena.core import profiles

        return profiles.get_robot(str(name))
    except Exception:  # pragma: no cover - CORE 未就绪/未知档案时兜底
        from lite3_arena.core.types import RobotProfile

        return RobotProfile()


def _build_tasks(
    cfg: BugFindConfig,
    combos: Sequence[_Scenario],
    *,
    bugfind_id: str,
    victim_key: str,
    names: Mapping[str, str],
    opponent_key_fn: Callable[[StrategySpec], str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    victim = cfg.victim
    robot = _resolve_robot_profile(cfg.robot)
    tasks: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    spinner = {
        "tournament_id": bugfind_id,
        "save_replays": False,
        "replay_dir": "",
        "engine_factory": cfg.engine_factory,
    }
    index = 0
    for combo in combos:
        opponent_key = opponent_key_fn(combo.opponent)
        combo_keys = (victim_key, opponent_key)
        combo_names = {victim_key: names.get(victim_key, victim_key),
                       opponent_key: names.get(opponent_key, opponent_key)}
        for k in range(cfg.seeds):
            seed = derive_match_seed(cfg.seed_base, combo.combo_index, k, 13)
            match_config = MatchConfig(
                arena=combo.arena,
                agents=(
                    AgentConfig(strategy=victim, sensor=combo.victim_sensor, robot=robot,
                                display_name=victim_key),
                    AgentConfig(strategy=combo.opponent, sensor=combo.opponent_sensor,
                                robot=robot, display_name=opponent_key),
                ),
                rules=combo.rules,
                spawn=combo.spawn,
                seed=seed,
                backend=cfg.backend,
                record=False,
                label=(
                    f"bugfind {names.get(victim_key, victim_key)} vs "
                    f"{names.get(opponent_key, opponent_key)} c{combo.combo_index} k{k}"
                ),
            )
            task = _match_task(
                index=index,
                pair_index=combo.combo_index,
                seed_index=k,
                pair_indices=(0, 1),
                a_index=0,
                b_index=1,
                match_config=match_config,
                keys=combo_keys,
                names=combo_names,
                strategies=(victim, combo.opponent),
                rules=combo.rules,
                spawn=combo.spawn,
                spinner=dict(spinner),
            )
            task["victim_side"] = 0
            task["opponent_key"] = opponent_key
            meta = {
                "combo_index": combo.combo_index,
                "opponent_key": opponent_key,
                "opponent_id": combo.opponent.id,
                "opponent_name": names.get(opponent_key, opponent_key),
                "arena_id": combo.arena.id,
                "sensor_id": combo.sensor_label,
                "victim_sensor_id": _sensor_id(combo.victim_sensor),
                "opponent_sensor_id": _sensor_id(combo.opponent_sensor),
                "spawn_mode": combo.spawn.mode,
                "rules_id": combo.rules_id,
                "seed_index": k,
                "seed": seed,
                "scene_label": "",
            }
            meta["scene_label"] = _scene_label(meta)
            tasks.append(task)
            metas.append(meta)
            index += 1
    return tasks, metas


def _replay_phase(
    cfg: BugFindConfig,
    tasks: Sequence[dict[str, Any]],
    report: BugReport,
    *,
    replay_dir: Path,
    init_payload: Mapping[str, Any],
    progress: ProgressFn | None,
    is_cancelled: CancelFn | None,
    inline: bool,
) -> None:
    """第二阶段：只重跑最差 ``max_replays`` 场并录制回放，然后回填到报告。"""
    if not cfg.save_replays or cfg.max_replays <= 0:
        return
    selected = list(report.worst_matches)[: cfg.max_replays]
    if not selected:
        return
    by_index = {int(record["index"]): record for record in report.matches}
    replay_tasks: list[dict[str, Any]] = []
    for record in selected:
        index = int(record["index"])
        if index >= len(tasks):
            continue
        base = tasks[index]
        task = dict(base)
        task["match_config"] = dict(base["match_config"])
        task["match_config"]["record"] = True
        task["save_replays"] = True
        task["replay_when"] = "always"
        task["replay_dir"] = str(replay_dir)
        replay_tasks.append(task)
    if not replay_tasks:
        return
    replay_dir.mkdir(parents=True, exist_ok=True)
    replay_summaries, _cancelled = _execute_tasks(
        replay_tasks,
        max_workers=cfg.max_workers,
        progress=None,
        is_cancelled=is_cancelled,
        init_payload=dict(init_payload),
        inline=inline,
    )
    replays = {int(summary["index"]): summary for summary in replay_summaries}
    mismatched = 0
    for index, summary in replays.items():
        record = by_index.get(index)
        if record is None:
            continue
        replay_id = summary.get("replay_id")
        replay_path = summary.get("replay_path")
        if replay_id:
            record["replay_id"] = replay_id
            record["replay_path"] = replay_path
            first_outcomes = list(record.get("round_outcomes") or [])
            recheck_outcomes = [
                r["outcome"] for r in _metrics.normalize_rounds(summary.get("rounds") or (), 0)
            ]
            if (
                summary.get("winner") != record.get("winner")
                or list(summary.get("score") or []) != list(record.get("score") or [])
                or recheck_outcomes != first_outcomes
            ):
                mismatched += 1
    # 回填到 worst_matches / scenario / 维度统计使用的场景表
    updated_worst_matches = []
    for item in report.worst_matches:
        record = by_index.get(int(item["index"]))
        if record is not None:
            item = {**item, "replay_id": record.get("replay_id"),
                    "replay_path": record.get("replay_path")}
        updated_worst_matches.append(item)
    report.worst_matches = tuple(updated_worst_matches)

    combo_replays: dict[int, list[tuple[str, str]]] = {}
    for record in report.matches:
        if record.get("replay_path"):
            combo_replays.setdefault(int(record["combo_index"]), []).append(
                (str(record.get("replay_id")), str(record["replay_path"]))
            )
    scenario_table = []
    for item in report.scenario_table:
        replays_for_combo = combo_replays.get(int(item.get("combo_index", -1)), [])
        item = {
            **item,
            "replay_ids": [rid for rid, _ in replays_for_combo[:3]],
            "replay_paths": [path for _, path in replays_for_combo[:3]],
        }
        scenario_table.append(item)
    report.scenario_table = tuple(scenario_table)
    report.worst_scenarios = tuple(
        {**item, "rank": rank} for rank, item in enumerate(scenario_table[:10], start=1)
    )
    replay_ids = [
        str(record["replay_id"])
        for record in report.matches
        if record.get("replay_id")
    ]
    report.replay_ids = tuple(replay_ids)
    report.replays_saved = len(replay_ids)
    report.replay_recheck_mismatches = mismatched
    if mismatched:
        report.notes = tuple(report.notes) + (
            f"注意：{mismatched} 场重跑回放的结果与首轮不一致（引擎可能非确定性），回放以重跑为准。",
        )
    report.summary_text = _summary_text(report)


def find_bugs(
    cfg: BugFindConfig,
    progress: ProgressFn | None = None,
    is_cancelled: CancelFn | None = None,
    *,
    inline: bool = False,
) -> BugReport:
    """对 ``cfg.victim`` 做"对手池 × 场景变化"的缺陷搜索。

    参数
    ----
    cfg : BugFindConfig
        受害策略、对手池与各场景维度（都有默认值）。
    progress : Callable[[int, int], None] | None
        每完成一场调用一次 ``progress(done, total)``（只统计第一阶段场次）。
    is_cancelled : Callable[[], bool] | None
        返回 True 时停止并返回部分结果（``BugReport.cancelled=True``）。
    inline : bool
        仅测试/调试用：``True`` 时在**当前进程**串行执行（不创建 spawn 进程池）。
        注意：真实引擎默认走 spawn 进程池，调用方必须在 ``if __name__ == "__main__":``
        保护下调用（CLI 已保证）。
    """
    if not isinstance(cfg, BugFindConfig):
        raise TypeError(f"find_bugs 需要 BugFindConfig，得到 {type(cfg).__name__}")
    # 与锦标赛/训练赛共用同一套算法名称，并拒绝真人遥控
    meta = strategy_meta_map(cfg.plugin_dir)
    cfg.victim = enrich_specs((cfg.victim,), meta)[0]
    cfg.opponents = enrich_specs(cfg.opponents, meta)
    ensure_autonomous((cfg.victim, *cfg.opponents), "缺陷搜索")
    started = time.perf_counter()
    _resolve_engine_factory(cfg.engine_factory)  # 提前校验引擎可用性
    out_dir = _result_dir(cfg)
    replay_dir = out_dir / "replays"

    combos = _scenarios(cfg)
    victim = cfg.victim
    unique_opponents: list[StrategySpec] = []
    for combo in combos:
        if all(o.id != combo.opponent.id or o.display_name != combo.opponent.display_name
               for o in unique_opponents):
            unique_opponents.append(combo.opponent)
    all_keys, names = _strategy_keys((victim, *unique_opponents))
    victim_key = all_keys[0]
    opponent_key_by_index = {i + 1: all_keys[i + 1] for i in range(len(unique_opponents))}
    unique_index = {id(o): i + 1 for i, o in enumerate(unique_opponents)}

    def opponent_key_fn(opponent: StrategySpec) -> str:
        return opponent_key_by_index[unique_index[id(opponent)]]

    bugfind_id = out_dir.name
    tasks, metas = _build_tasks(
        cfg, combos, bugfind_id=bugfind_id, victim_key=victim_key,
        names=names, opponent_key_fn=opponent_key_fn,
    )
    planned_total = len(tasks)

    plugin_dir = cfg.plugin_dir or str(RESULTS_DIR.parent / "plugins" / "strategies")
    init_payload = {
        "engine_factory": cfg.engine_factory,
        "plugin_dir": plugin_dir,
        "preload_modules": list(cfg.preload_modules),
    }
    summaries, cancelled = _execute_tasks(
        tasks, max_workers=cfg.max_workers, progress=progress,
        is_cancelled=is_cancelled, init_payload=init_payload, inline=inline,
    )
    executed = [
        (summary, meta)
        for summary, meta in zip(summaries, metas)
        if summary.get("status") in ("ok", "error")
    ]
    report = _analyse(
        cfg=cfg,
        matches=[s for s, _m in executed],
        metas=[m for _s, m in executed],
        victim=victim,
        combos=combos,
        elapsed_s=time.perf_counter() - started,
        cancelled=cancelled,
        planned=planned_total,
        out_dir=out_dir,
    )
    report.opponents = tuple({**to_dict(o), **spec_extra(meta, o.id)} for o in unique_opponents)
    # 第二阶段：只重跑最差 max_replays 场并录制回放（磁盘上界）
    _replay_phase(
        cfg,
        tasks,
        report,
        replay_dir=replay_dir,
        init_payload=init_payload,
        progress=progress,
        is_cancelled=is_cancelled,
        inline=inline,
    )
    report.elapsed_s = round(time.perf_counter() - started, 4)
    report.generated_at = time.strftime("%Y-%m-%d %H:%M:%S")
    report.summary_text = _summary_text(report)
    try:
        write_bug_report(report, out_dir)
    except OSError:  # pragma: no cover - 磁盘错误不影响返回结果
        pass
    return report

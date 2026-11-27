"""训练赛（TRAINING）：训练者 / 被训练者专项对局。

规则（与用户需求一致）
--------------------
- 选定 ``trainers``（1 个或多个训练者）与 ``trainees``（1 个或多个被训练者）；
- 每个被训练者都要和 **所有训练者** 打比赛；
- 每个被训练者还要和 **所有被训练者（包括自己）** 打比赛；
- **训练者之间不打比赛**；
- 被训练者 vs 自己的比赛照常运行（用于分析稳定性/镜像行为），但
  ``scored=False``，**不计入任何得分、胜率、期望得分统计**；它只在
  ``self_play`` 与明细中展示。

对局组织
--------
- 训练者全局索引在前，被训练者索引在后；
- 训练者-被训练者对：``被训练者 = A 方，训练者 = B 方``（k 为奇数时交换 A/B，
  抵消先手偏差；记录 ``trainee_side``）；
- 被训练者-被训练者对：不重复，按 ``i <= j`` 生成；``i == j`` 为自对弈；
- 场地按 ``match_index % len(arenas)`` 轮换；
- 感知难度默认同一场两侧使用同一档（``sensors[match_index % len]``），
  也可通过配置放多档做轮换。

输出
----
``result.json``（完整结构化结果）、``report.html``（中文自包含报告）、
``matches.csv`` / ``summary.csv``；Web 的 TaskManager 读取同样的文件。
"""
from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from lite3_arena import PLUGINS_DIR, RESULTS_DIR
from lite3_arena.analysis import metrics as _metrics
from lite3_arena.analysis.report import _CSS, _esc, _fmt, _pct
from lite3_arena.analysis.tournament import (
    _coerce_strategy_spec,
    _default_arena_pool,
    _execute_tasks,
    _match_task,
    _resolve_engine_factory,
    _strategy_keys,
    derive_match_seed,
    resolve_arena_spec,
    resolve_robot_profile,
    resolve_rules_config,
    resolve_sensor_profile,
    resolve_spawn_config,
)
from lite3_arena.core.types import (
    AgentConfig,
    ArenaSpec,
    MatchConfig,
    RobotProfile,
    RulesConfig,
    SensorProfile,
    SpawnConfig,
    StrategySpec,
    to_dict,
)

logger = logging.getLogger("lite3_arena.analysis.training")

__all__ = [
    "TrainingConfig",
    "TrainingResult",
    "run_training",
    "training_config_from_dict",
    "write_training_report",
    "SCHEMA_TRAINING",
]

SCHEMA_TRAINING = "lite3arena.training.v1"

ProgressFn = Callable[[int, int], None]
CancelFn = Callable[[], bool]

_TRAINER = "trainer"
_PEER = "peer"
_SELF = "self"
_KIND_LABELS = {
    _TRAINER: "训练者-被训练者",
    _PEER: "被训练者-被训练者",
    _SELF: "自对弈（不计分）",
}


# ===========================================================================
# 数据契约
# ===========================================================================
@dataclass
class TrainingConfig:
    """训练赛配置。"""

    trainers: tuple[StrategySpec, ...]
    trainees: tuple[StrategySpec, ...]
    arena_ids: tuple[str, ...] = ()
    seeds_per_pair: int = 3
    rules: RulesConfig | str = "official_corrected"
    sensors: tuple[SensorProfile | str, ...] = ("realistic",)
    spawn: SpawnConfig | str = "symmetric"
    seed_base: int = 7000
    max_workers: int = 0
    save_replays: bool = False
    out_dir: str = ""
    backend: str = "planar"
    robot: str | RobotProfile = "lite3_factory"
    engine_factory: str = ""
    plugin_dir: str = ""
    preload_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.trainers, tuple):
            self.trainers = tuple(self.trainers or ())
        if not isinstance(self.trainees, tuple):
            self.trainees = tuple(self.trainees or ())
        self.trainers = tuple(_coerce_strategy_spec(s) if not isinstance(s, StrategySpec) else s
                              for s in self.trainers)
        self.trainees = tuple(_coerce_strategy_spec(s) if not isinstance(s, StrategySpec) else s
                              for s in self.trainees)
        if not isinstance(self.arena_ids, tuple):
            self.arena_ids = tuple(self.arena_ids or ())
        if not isinstance(self.sensors, tuple):
            self.sensors = (self.sensors,)
        if not self.sensors:
            self.sensors = ("realistic",)
        if not isinstance(self.preload_modules, tuple):
            self.preload_modules = tuple(self.preload_modules or ())
        self.seeds_per_pair = int(self.seeds_per_pair)
        self.seed_base = int(self.seed_base)
        self.max_workers = int(self.max_workers)
        self.save_replays = bool(self.save_replays)
        self.out_dir = str(self.out_dir or "")
        if not self.trainers:
            raise ValueError("训练赛至少需要 1 个训练者")
        if not self.trainees:
            raise ValueError("训练赛至少需要 1 个被训练者")
        if self.seeds_per_pair < 1:
            raise ValueError("seeds_per_pair 必须 >= 1")
        if self.seeds_per_pair > 10000:
            raise ValueError("seeds_per_pair 过大（上限 10000）")
        trainer_ids = {s.id for s in self.trainers}
        trainee_ids = {s.id for s in self.trainees}
        overlap = trainer_ids & trainee_ids
        if overlap:
            raise ValueError(
                "训练者和被训练者不能包含同一策略: " + ", ".join(sorted(overlap))
            )
        all_ids = trainer_ids | trainee_ids
        if len(all_ids) != len(self.trainers) + len(self.trainees):
            raise ValueError("训练赛策略存在重复 id")

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


@dataclass
class TrainingResult:
    schema_version: str
    config: dict
    trainers: tuple[dict, ...]
    trainees: tuple[dict, ...]
    matches: tuple[dict, ...]
    per_trainee: dict[str, dict]
    per_trainer: dict[str, dict]
    matrix: dict[str, dict[str, dict]]
    self_play: dict[str, dict]
    rankings: tuple[dict, ...]
    replay_ids: tuple[str, ...]
    elapsed_s: float
    out_dir: str
    training_id: str = ""
    cancelled: bool = False
    total_matches: int = 0
    completed_matches: int = 0
    scored_matches: int = 0
    self_matches: int = 0
    error_matches: int = 0
    generated_at: str = ""
    report_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return to_dict(self)


# ===========================================================================
# 配置解析
# ===========================================================================
def _coerce_arena(value: Any) -> str:
    if isinstance(value, ArenaSpec):
        return value.id
    if isinstance(value, Mapping):
        arena_id = value.get("id") or value.get("arena_id")
        if arena_id:
            return str(arena_id)
    if isinstance(value, str):
        return value
    raise TypeError(f"无法解析场地配置: {value!r}")


def _coerce_sensor(value: Any) -> SensorProfile | str:
    if isinstance(value, (SensorProfile, str)):
        return value
    if isinstance(value, Mapping):
        return SensorProfile.from_dict(dict(value))
    raise TypeError(f"无法解析感知配置: {value!r}")


def training_config_from_dict(d: Mapping[str, Any]) -> TrainingConfig:
    if not isinstance(d, Mapping):
        raise TypeError(f"训练赛配置必须是 dict，得到 {type(d).__name__}")
    data = dict(d)
    raw_trainers = data.get("trainers")
    raw_trainees = data.get("trainees")
    if not raw_trainers:
        raise ValueError("训练赛配置缺少 trainers（至少 1 个训练者）")
    if not raw_trainees:
        raise ValueError("训练赛配置缺少 trainees（至少 1 个被训练者）")
    trainers = tuple(_coerce_strategy_spec(s) for s in raw_trainers)
    trainees = tuple(_coerce_strategy_spec(s) for s in raw_trainees)

    raw_arenas = data.get("arena_ids") or ()
    if isinstance(raw_arenas, str):
        raw_arenas = (raw_arenas,)
    arena_ids = tuple(_coerce_arena(a) for a in raw_arenas)

    raw_sensors = data.get("sensors")
    if raw_sensors is None:
        sensors: tuple[Any, ...] = ("realistic",)
    elif isinstance(raw_sensors, (str, SensorProfile, Mapping)):
        sensors = (_coerce_sensor(raw_sensors),)
    else:
        sensors = tuple(_coerce_sensor(s) for s in raw_sensors)
    if not sensors:
        sensors = ("realistic",)

    seeds = data.get("seeds_per_pair", data.get("seeds", 3))
    return TrainingConfig(
        trainers=trainers,
        trainees=trainees,
        arena_ids=arena_ids,
        seeds_per_pair=int(seeds),
        rules=data.get("rules", "official_corrected"),
        sensors=sensors,
        spawn=data.get("spawn", "symmetric"),
        seed_base=int(data.get("seed_base", 7000)),
        max_workers=int(data.get("max_workers", 0)),
        save_replays=bool(data.get("save_replays", False)),
        out_dir=str(data.get("out_dir", "") or ""),
        backend=str(data.get("backend", "planar") or "planar"),
        robot=data.get("robot", "lite3_factory") or "lite3_factory",
        engine_factory=str(data.get("engine_factory", "") or ""),
        plugin_dir=str(data.get("plugin_dir", "") or ""),
        preload_modules=tuple(data.get("preload_modules") or ()),
    )


# ===========================================================================
# 对局计划
# ===========================================================================
@dataclass
class _Pair:
    pair_index: int
    kind: str
    #: 训练者在全局 strategies 中的索引；-1 = 无
    trainer_index: int
    #: 被训练者索引（1 个 trainer 或 2 个 peer/self）
    trainee_indices: tuple[int, ...]
    #: 基础 A/B（未交换前）
    base_a: int
    base_b: int


def _plan_pairs(trainer_count: int, trainee_count: int) -> list[_Pair]:
    """训练者全局索引 [0, trainer_count)，被训练者 [trainer_count, ...)。"""
    trainee_start = trainer_count
    pairs: list[_Pair] = []
    pair_index = 0
    # 1) 每个被训练者 × 每个训练者
    for ti in range(trainee_count):
        trainee_idx = trainee_start + ti
        for ri in range(trainer_count):
            pairs.append(_Pair(
                pair_index=pair_index, kind=_TRAINER, trainer_index=ri,
                trainee_indices=(trainee_idx,), base_a=trainee_idx, base_b=ri,
            ))
            pair_index += 1
    # 2) 被训练者内部：i <= j（含自对弈）
    for i in range(trainee_count):
        for j in range(i, trainee_count):
            ai = trainee_start + i
            bj = trainee_start + j
            kind = _SELF if i == j else _PEER
            pairs.append(_Pair(
                pair_index=pair_index, kind=kind, trainer_index=-1,
                trainee_indices=(ai,) if kind == _SELF else (ai, bj),
                base_a=ai, base_b=bj,
            ))
            pair_index += 1
    return pairs


def _sim_limit(rules: RulesConfig) -> float:
    return max(
        300.0,
        float(rules.max_match_seconds or 0.0) + 10.0,
        rules.rounds * (rules.round_seconds + float(rules.inter_round_seconds or 0.0)) + 10.0,
    )


def _build_tasks(
    cfg: TrainingConfig,
    pairs: Sequence[_Pair],
    *,
    strategies: Sequence[StrategySpec],
    keys: Sequence[str],
    names: Mapping[str, str],
    arenas: Sequence[ArenaSpec],
    sensors: Sequence[SensorProfile],
    rules: RulesConfig,
    spawn: SpawnConfig,
    robot: RobotProfile,
    training_id: str,
    replay_dir: Path | None,
) -> list[dict[str, Any]]:
    spinner = {
        "tournament_id": training_id,
        "save_replays": cfg.save_replays,
        "replay_dir": str(replay_dir) if replay_dir is not None else "",
        "engine_factory": cfg.engine_factory,
    }
    tasks: list[dict[str, Any]] = []
    index = 0
    for pair in pairs:
        for k in range(cfg.seeds_per_pair):
            match_index = index
            seed = derive_match_seed(cfg.seed_base, pair.pair_index, k, 17)
            swapped = pair.kind != _SELF and (k % 2 == 1)
            a_index, b_index = (pair.base_b, pair.base_a) if swapped else (pair.base_a, pair.base_b)
            arena = arenas[match_index % len(arenas)]
            sensor = sensors[match_index % len(sensors)]
            agents = (
                AgentConfig(strategy=strategies[a_index], sensor=sensor, robot=robot,
                            display_name=keys[a_index]),
                AgentConfig(strategy=strategies[b_index], sensor=sensor, robot=robot,
                            display_name=keys[b_index]),
            )
            match_config = MatchConfig(
                arena=arena,
                agents=agents,
                rules=rules,
                spawn=spawn,
                seed=seed,
                backend=cfg.backend,
                record=cfg.save_replays,
                max_sim_seconds=_sim_limit(rules),
                label=(
                    f"training {_KIND_LABELS[pair.kind]} "
                    f"{keys[a_index]} vs {keys[b_index]} #{k}"
                ),
            )
            task = _match_task(
                index=index,
                pair_index=pair.pair_index,
                seed_index=k,
                pair_indices=(pair.base_a, pair.base_b),
                a_index=a_index,
                b_index=b_index,
                match_config=match_config,
                keys=keys,
                names=names,
                strategies=strategies,
                rules=rules,
                spawn=spawn,
                spinner=spinner,
            )
            task["training_kind"] = pair.kind
            task["scored"] = pair.kind != _SELF
            task["trainee_indices"] = list(pair.trainee_indices)
            task["trainer_index"] = int(pair.trainer_index)
            tasks.append(task)
            index += 1
    return tasks


# ===========================================================================
# 统计
# ===========================================================================
def _new_stats() -> dict[str, Any]:
    return {
        "matches": 0, "wins": 0, "draws": 0, "losses": 0, "errors": 0,
        "score_for": 0.0, "score_against": 0.0,
        "expected_sum": 0.0, "expected_n": 0,
        "issue_counts": {t: 0 for t in _metrics.FAILURE_TYPES},
    }


def _update_stats(stats: dict[str, Any], summary: Mapping[str, Any], side: int) -> dict[str, Any]:
    result = _metrics.victim_result(summary, side)
    expected = _metrics.victim_expected_score(summary, side)
    score = summary.get("score") or [0.0, 0.0]
    try:
        score = [float(score[0]), float(score[1])]
    except (TypeError, ValueError, IndexError):
        score = [0.0, 0.0]
    stats["matches"] += 1
    if result == "win":
        stats["wins"] += 1
    elif result == "draw":
        stats["draws"] += 1
    elif result == "loss":
        stats["losses"] += 1
    else:
        stats["errors"] += 1
    stats["score_for"] += score[side]
    stats["score_against"] += score[1 - side]
    if expected is not None:
        stats["expected_sum"] += float(expected)
        stats["expected_n"] += 1
    for issue in _metrics.victim_failure_types(summary, side):
        stats["issue_counts"][issue] = int(stats["issue_counts"].get(issue, 0)) + 1
    return stats


def _finalize_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    matches = int(stats.get("matches", 0))
    expected_n = int(stats.get("expected_n", 0))
    issue_counts = {t: int(c) for t, c in (stats.get("issue_counts") or {}).items() if c}
    return {
        "matches": matches,
        "wins": int(stats.get("wins", 0)),
        "draws": int(stats.get("draws", 0)),
        "losses": int(stats.get("losses", 0)),
        "errors": int(stats.get("errors", 0)),
        "win_rate": round(stats.get("wins", 0) / matches, 6) if matches else 0.0,
        "draw_rate": round(stats.get("draws", 0) / matches, 6) if matches else 0.0,
        "loss_rate": round(stats.get("losses", 0) / matches, 6) if matches else 0.0,
        "not_won_rate": round((matches - stats.get("wins", 0)) / matches, 6) if matches else 0.0,
        "expected_score": round(stats.get("expected_sum", 0.0) / expected_n, 6) if expected_n else 0.0,
        "score_for": round(float(stats.get("score_for", 0.0)), 4),
        "score_against": round(float(stats.get("score_against", 0.0)), 4),
        "avg_score_margin": round(
            (float(stats.get("score_for", 0.0)) - float(stats.get("score_against", 0.0))) / matches, 6
        ) if matches else 0.0,
        "issue_type_counts": issue_counts,
        "issue_type_rates": {t: round(c / matches, 6) for t, c in issue_counts.items()} if matches else {},
    }


def _new_self_stats() -> dict[str, Any]:
    return {
        "matches": 0, "a_wins": 0, "b_wins": 0, "draws": 0, "errors": 0,
        "score_a": 0.0, "score_b": 0.0,
    }


# ===========================================================================
# 主流程
# ===========================================================================
def _default_out_dir() -> Path:
    base = time.strftime("training_%Y%m%d_%H%M%S")
    candidate = RESULTS_DIR / "trainings" / base
    suffix = 2
    while candidate.exists():
        candidate = RESULTS_DIR / "trainings" / f"{base}_{suffix}"
        suffix += 1
    return candidate


def _resolved_config_payload(
    cfg: TrainingConfig, training_id: str, strategies: Sequence[StrategySpec],
    keys: Sequence[str], names: Mapping[str, str], arenas: Sequence[ArenaSpec],
    sensors: Sequence[SensorProfile], rules: RulesConfig, spawn: SpawnConfig,
    robot: RobotProfile, out_dir: Path, total_matches: int, pair_count: int,
) -> dict[str, Any]:
    trainer_count = len(cfg.trainers)
    return {
        "training_id": training_id,
        "schema_version": SCHEMA_TRAINING,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "trainers": [
            {"key": keys[i], "display_name": names.get(keys[i], keys[i]), **to_dict(spec)}
            for i, spec in enumerate(cfg.trainers)
        ],
        "trainees": [
            {"key": keys[trainer_count + i], "display_name": names.get(keys[trainer_count + i], keys[trainer_count + i]),
             **to_dict(spec)}
            for i, spec in enumerate(cfg.trainees)
        ],
        "seeds_per_pair": cfg.seeds_per_pair,
        "seed_base": cfg.seed_base,
        "arena_ids": [a.id for a in arenas],
        "arenas": [a.to_dict() for a in arenas],
        "sensors": [s.to_dict() for s in sensors],
        "rules": rules.to_dict(),
        "spawn": spawn.to_dict(),
        "robot": robot.to_dict(),
        "backend": cfg.backend,
        "max_workers": cfg.max_workers,
        "save_replays": cfg.save_replays,
        "out_dir": str(out_dir),
        "pair_count": pair_count,
        "total_matches": total_matches,
        "trainer_count": len(cfg.trainers),
        "trainee_count": len(cfg.trainees),
    }


def run_training(
    cfg: TrainingConfig,
    progress: ProgressFn | None = None,
    is_cancelled: CancelFn | None = None,
    *,
    inline: bool = False,
) -> TrainingResult:
    if not isinstance(cfg, TrainingConfig):
        raise TypeError(f"run_training 需要 TrainingConfig，得到 {type(cfg).__name__}")
    started = time.perf_counter()
    _resolve_engine_factory(cfg.engine_factory)

    out_dir = Path(cfg.out_dir) if cfg.out_dir else _default_out_dir()
    training_id = out_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = out_dir / "replays" if cfg.save_replays else None
    if replay_dir is not None:
        replay_dir.mkdir(parents=True, exist_ok=True)

    strategies = tuple(cfg.trainers) + tuple(cfg.trainees)
    keys, names = _strategy_keys(strategies)
    arenas = _default_arena_pool() if not cfg.arena_ids else [resolve_arena_spec(a) for a in cfg.arena_ids]
    if not arenas:
        raise ValueError("场地池为空：arena_ids 未给出且默认场地池不可用")
    sensors = [resolve_sensor_profile(s) for s in cfg.sensors] or [SensorProfile()]
    rules = resolve_rules_config(cfg.rules)
    spawn = resolve_spawn_config(cfg.spawn)
    robot = resolve_robot_profile(cfg.robot)

    pairs = _plan_pairs(len(cfg.trainers), len(cfg.trainees))
    tasks = _build_tasks(
        cfg, pairs, strategies=strategies, keys=keys, names=names, arenas=arenas,
        sensors=sensors, rules=rules, spawn=spawn, robot=robot,
        training_id=training_id, replay_dir=replay_dir,
    )
    total_matches = len(tasks)
    config_payload = _resolved_config_payload(
        cfg, training_id, strategies, keys, names, arenas, sensors, rules, spawn,
        robot, out_dir, total_matches, len(pairs),
    )
    try:
        (out_dir / "config.json").write_text(
            json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:  # pragma: no cover
        logger.warning("写 config.json 失败", exc_info=True)

    plugin_dir = cfg.plugin_dir or str(PLUGINS_DIR / "strategies")
    init_payload = {
        "engine_factory": cfg.engine_factory,
        "plugin_dir": plugin_dir,
        "preload_modules": list(cfg.preload_modules),
    }
    summaries, cancelled = _execute_tasks(
        tasks, max_workers=cfg.max_workers, progress=progress,
        is_cancelled=is_cancelled, init_payload=init_payload, inline=inline,
    )
    summary_by_index = {int(s.get("index", -1)): s for s in summaries if s.get("index") is not None}
    task_by_index = {int(t["index"]): t for t in tasks}

    trainer_count = len(cfg.trainers)
    trainer_keys = [keys[i] for i in range(trainer_count)]
    trainee_keys = [keys[trainer_count + i] for i in range(len(cfg.trainees))]
    per_trainee: dict[str, dict[str, Any]] = {
        key: {
            "key": key,
            "display_name": names.get(key, key),
            "role": "trainee",
            "matches_total": 0,
            "scored_matches": 0,
            "self_matches": 0,
            "scored": _new_stats(),
            "vs_trainers": _new_stats(),
            "vs_trainees": _new_stats(),
            "self_play": _new_self_stats(),
        }
        for key in trainee_keys
    }
    per_trainer: dict[str, dict[str, Any]] = {
        key: {"key": key, "display_name": names.get(key, key), "role": "trainer",
              "matches": 0, "stats": _new_stats()}
        for key in trainer_keys
    }
    matrix: dict[str, dict[str, dict[str, Any]]] = {
        trainee_key: {
            opponent_key: {"opponent_key": opponent_key, "opponent_name": names.get(opponent_key, opponent_key),
                           "kind": "self" if opponent_key == trainee_key else ("trainer" if opponent_key in trainer_keys else "trainee"),
                           "scored": opponent_key != trainee_key, "stats": _new_stats()}
            for opponent_key in [*trainer_keys, *trainee_keys]
        }
        for trainee_key in trainee_keys
    }
    matches: list[dict[str, Any]] = []
    replay_ids: list[str] = []
    error_matches = 0

    for index in sorted(summary_by_index):
        summary = summary_by_index[index]
        task = task_by_index.get(index)
        if task is None:
            continue
        kind = str(task.get("training_kind") or _PEER)
        scored = bool(task.get("scored", kind != _SELF))
        a_key = str(summary.get("a_key") or "")
        b_key = str(summary.get("b_key") or "")
        a_index = int(task.get("a_index", 0))
        b_index = int(task.get("b_index", 0))
        trainee_keys_in_match = [keys[int(i)] for i in task.get("trainee_indices") or []]
        score = summary.get("score") or [0.0, 0.0]
        replay_id = summary.get("replay_id")
        if replay_id:
            replay_ids.append(str(replay_id))
        if summary.get("status") == "error" or summary.get("error"):
            error_matches += 1

        record = {
            "index": index,
            "pair_index": int(task.get("pair_index", 0)),
            "seed_index": int(task.get("seed_index", 0)),
            "kind": kind,
            "kind_label": _KIND_LABELS.get(kind, kind),
            "scored": scored,
            "a_key": a_key,
            "b_key": b_key,
            "a_name": summary.get("a_name", a_key),
            "b_name": summary.get("b_name", b_key),
            "trainee_keys": trainee_keys_in_match,
            "trainee_sides": [
                0 if a_key == trainee_key else 1 if b_key == trainee_key else None
                for trainee_key in trainee_keys_in_match
            ],
            "trainer_key": keys[int(task.get("trainer_index", -1))] if int(task.get("trainer_index", -1)) >= 0 else None,
            "arena_id": summary.get("arena_id"),
            "arena_name": summary.get("arena_name"),
            "sensor_a": summary.get("sensor_a"),
            "sensor_b": summary.get("sensor_b"),
            "spawn_mode": summary.get("spawn_mode"),
            "rules_id": summary.get("rules_id"),
            "seed": summary.get("seed"),
            "score": [float(score[0]), float(score[1])],
            "winner": summary.get("winner"),
            "winner_key": summary.get("winner_key"),
            "status": summary.get("status"),
            "error": summary.get("error"),
            "rounds": summary.get("rounds") or [],
            "elapsed_s": summary.get("elapsed_s"),
            "elapsed_sim_s": summary.get("elapsed_sim_s"),
            "replay_id": replay_id,
            "replay_path": summary.get("replay_path"),
            "scene_label": _scene_label(summary, kind, trainee_keys_in_match),
        }
        # 自对弈 A/B 都是同一个被训练者：显式给出双方视角，便于分析
        if kind == _SELF and trainee_keys_in_match:
            self_key = trainee_keys_in_match[0]
            stats = per_trainee[self_key]["self_play"]
            stats["matches"] += 1
            stats["score_a"] += float(score[0])
            stats["score_b"] += float(score[1])
            winner = summary.get("winner")
            if summary.get("error"):
                stats["errors"] += 1
            elif winner == 0:
                stats["a_wins"] += 1
            elif winner == 1:
                stats["b_wins"] += 1
            else:
                stats["draws"] += 1
            per_trainee[self_key]["matches_total"] += 1
            per_trainee[self_key]["self_matches"] += 1
            cell = matrix.get(self_key, {}).get(self_key)
            if cell is not None:
                cell["stats"] = _update_stats(cell["stats"], summary, 0)
        else:
            # 训练者 vs 被训练者 / 被训练者 vs 被训练者
            for trainee_key in trainee_keys_in_match:
                side = 0 if a_key == trainee_key else 1 if b_key == trainee_key else None
                if side is None:
                    continue
                p = per_trainee[trainee_key]
                p["matches_total"] += 1
                if scored:
                    p["scored_matches"] += 1
                    _update_stats(p["scored"], summary, side)
                    if kind == _TRAINER:
                        _update_stats(p["vs_trainers"], summary, side)
                    else:
                        _update_stats(p["vs_trainees"], summary, side)
                    opponent_key = b_key if side == 0 else a_key
                    cell = matrix.get(trainee_key, {}).get(opponent_key)
                    if cell is not None:
                        cell["stats"] = _update_stats(cell["stats"], summary, side)
            if kind == _TRAINER and per_trainer:
                # trainer 全局索引 -> 训练者 key
                trainer_index = int(task.get("trainer_index", -1))
                if 0 <= trainer_index < len(trainer_keys):
                    trainer_key = trainer_keys[trainer_index]
                    trainer_side = 0 if a_key == trainer_key else 1
                    per_trainer[trainer_key]["matches"] += 1
                    per_trainer[trainer_key]["stats"] = _update_stats(
                        per_trainer[trainer_key]["stats"], summary, trainer_side)
        matches.append(record)

    finalized_trainees: dict[str, dict[str, Any]] = {}
    for key, entry in per_trainee.items():
        finalized_trainees[key] = {
            "key": key,
            "display_name": entry["display_name"],
            "role": "trainee",
            "matches_total": entry["matches_total"],
            "scored_matches": entry["scored_matches"],
            "self_matches": entry["self_matches"],
            "scored": _finalize_stats(entry["scored"]),
            "vs_trainers": _finalize_stats(entry["vs_trainers"]),
            "vs_trainees": _finalize_stats(entry["vs_trainees"]),
            "self_play": {
                **entry["self_play"],
                "avg_score_a": round(entry["self_play"]["score_a"] / entry["self_play"]["matches"], 4)
                if entry["self_play"]["matches"] else 0.0,
                "avg_score_b": round(entry["self_play"]["score_b"] / entry["self_play"]["matches"], 4)
                if entry["self_play"]["matches"] else 0.0,
            },
        }
    finalized_trainers = {
        key: {**entry, "stats": _finalize_stats(entry["stats"])}
        for key, entry in per_trainer.items()
    }
    for row in matrix.values():
        for cell in row.values():
            cell["stats"] = _finalize_stats(cell["stats"])
    rankings = sorted(
        (
            {"key": key, "display_name": info["display_name"],
             "matches": info["scored_matches"],
             "self_matches": info["self_matches"],
             "expected_score": info["scored"]["expected_score"],
             "win_rate": info["scored"]["win_rate"],
             "not_won_rate": info["scored"]["not_won_rate"],
             "wins": info["scored"]["wins"], "draws": info["scored"]["draws"],
             "losses": info["scored"]["losses"], "errors": info["scored"]["errors"]}
            for key, info in finalized_trainees.items()
        ),
        key=lambda item: (-float(item["expected_score"]), -float(item["win_rate"]), item["key"]),
    )
    for rank, item in enumerate(rankings, start=1):
        item["rank"] = rank

    scored_matches = sum(1 for m in matches if m["scored"])
    self_matches = sum(1 for m in matches if m["kind"] == _SELF)
    result = TrainingResult(
        schema_version=SCHEMA_TRAINING,
        config=config_payload,
        trainers=tuple(to_dict(s) for s in cfg.trainers),
        trainees=tuple(to_dict(s) for s in cfg.trainees),
        matches=tuple(matches),
        per_trainee=finalized_trainees,
        per_trainer=finalized_trainers,
        matrix=matrix,
        self_play={key: info["self_play"] for key, info in finalized_trainees.items()},
        rankings=tuple(rankings),
        replay_ids=tuple(replay_ids),
        elapsed_s=round(time.perf_counter() - started, 4),
        out_dir=str(out_dir),
        training_id=training_id,
        cancelled=cancelled,
        total_matches=total_matches,
        completed_matches=len(matches),
        scored_matches=scored_matches,
        self_matches=self_matches,
        error_matches=error_matches,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    try:
        (out_dir / "result.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:  # pragma: no cover
        logger.warning("写 result.json 失败", exc_info=True)
    return result


def _scene_label(summary: Mapping[str, Any], kind: str, trainee_keys: Sequence[str]) -> str:
    participants = "/".join(str(k) for k in trainee_keys) if trainee_keys else "—"
    return (
        f"{_KIND_LABELS.get(kind, kind)} · 被训练者={participants}"
        f" / 场地={summary.get('arena_id')}"
        f" / 感知={summary.get('sensor_a')}"
        f" / 出生={summary.get('spawn_mode')}"
    )


# ===========================================================================
# 报告
# ===========================================================================
def _rank_rows(result: TrainingResult) -> str:
    rows = []
    for item in result.rankings:
        info = result.per_trainee[item["key"]]
        rows.append(
            "<tr>"
            f"<td class='num'>{item['rank']}</td>"
            f"<td>{_esc(item['display_name'])}</td>"
            f"<td class='num'>{item['matches']}</td>"
            f"<td class='num'>{item['wins']}/{item['draws']}/{item['losses']}</td>"
            f"<td class='num'>{_pct(item['win_rate'])}</td>"
            f"<td class='num'>{_fmt(item['expected_score'], 3)}</td>"
            f"<td class='num'>{_pct(item['not_won_rate'])}</td>"
            f"<td class='num'>{_fmt(info['vs_trainers']['expected_score'], 3)}</td>"
            f"<td class='num'>{_fmt(info['vs_trainees']['expected_score'], 3)}</td>"
            f"<td class='num'>{info['self_matches']}</td>"
            f"<td class='num'>{info['scored']['errors']}</td>"
            "</tr>"
        )
    return "".join(rows) or "<tr><td colspan='11'>无数据</td></tr>"


def _self_rows(result: TrainingResult) -> str:
    rows = []
    for key, info in result.self_play.items():
        rows.append(
            "<tr>"
            f"<td>{_esc(result.per_trainee[key]['display_name'])}</td>"
            f"<td class='num'>{info['matches']}</td>"
            f"<td class='num'>{info['a_wins']}</td>"
            f"<td class='num'>{info['b_wins']}</td>"
            f"<td class='num'>{info['draws']}</td>"
            f"<td class='num'>{info['errors']}</td>"
            f"<td class='num'>{_fmt(info['avg_score_a'], 2)}</td>"
            f"<td class='num'>{_fmt(info['avg_score_b'], 2)}</td>"
            "</tr>"
        )
    return "".join(rows) or "<tr><td colspan='8'>无自对弈</td></tr>"


def _trainer_rows(result: TrainingResult) -> str:
    rows = []
    for key, info in result.per_trainer.items():
        stats = info["stats"]
        rows.append(
            "<tr>"
            f"<td>{_esc(info['display_name'])}</td>"
            f"<td class='num'>{stats['matches']}</td>"
            f"<td class='num'>{stats['wins']}/{stats['draws']}/{stats['losses']}</td>"
            f"<td class='num'>{_pct(stats['win_rate'])}</td>"
            f"<td class='num'>{_fmt(stats['expected_score'], 3)}</td>"
            f"<td class='num'>{_pct(stats['not_won_rate'])}</td>"
            "</tr>"
        )
    return "".join(rows) or "<tr><td colspan='6'>无训练者数据</td></tr>"


def _matrix_rows(result: TrainingResult) -> str:
    opponents = [*result.per_trainer.keys(), *result.per_trainee.keys()]
    header = "".join(f"<th>{_esc(result.per_trainer.get(k, result.per_trainee.get(k, {})).get('display_name', k))}</th>" for k in opponents)
    rows = []
    for tkey, info in result.per_trainee.items():
        cells = []
        for okey in opponents:
            cell = result.matrix.get(tkey, {}).get(okey) or {}
            stats = cell.get("stats") or {}
            if okey == tkey:
                cells.append("<td class='num'><span class='muted'>自对弈·不计分</span></td>")
            elif stats.get("matches"):
                cells.append(
                    f"<td class='num'>{_fmt(stats.get('expected_score'), 2)}"
                    f"<br><span class='muted small'>{_pct(stats.get('win_rate'))}</span></td>"
                )
            else:
                cells.append("<td class='num muted'>—</td>")
        rows.append(f"<tr><td>{_esc(info['display_name'])}</td>{''.join(cells)}</tr>")
    return (
        "<table class='data'><thead><tr><th>被训练者 \\ 对手</th>"
        + header
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )


def write_training_report(result: TrainingResult, out_dir: str | Path | None = None) -> Path:
    if not isinstance(result, TrainingResult):
        raise TypeError(f"write_training_report 需要 TrainingResult，得到 {type(result).__name__}")
    target = Path(out_dir) if out_dir is not None else Path(result.out_dir or _default_out_dir())
    target.mkdir(parents=True, exist_ok=True)
    generated_at = result.generated_at or time.strftime("%Y-%m-%d %H:%M:%S")
    match_rows = []
    for item in result.matches[:500]:
        result_label = {"win": "胜", "draw": "平", "loss": "负", "error": "错误"}.get(
            _metrics.victim_result(item, 0), "—")
        match_rows.append(
            "<tr>"
            f"<td class='num'>{_esc(item['index'])}</td>"
            f"<td>{_esc(item['kind_label'])}</td>"
            f"<td>{_esc(item['scene_label'])}</td>"
            f"<td class='num'>{_fmt(item['score'][0], 1)} : {_fmt(item['score'][1], 1)}</td>"
            f"<td>{_esc(result_label)}</td>"
            f"<td>{_esc(item.get('error') or '')}</td>"
            f"<td>{'<a href=\"' + _esc(item.get('replay_path')) + '\">回放</a>' if item.get('replay_path') else ''}</td>"
            "</tr>"
        )
    html_text = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>训练赛报告 · {_esc(result.training_id)}</title>
<style>{_CSS}</style></head>
<body><main>
<header><h1>Lite3 训练赛报告</h1>
<div class="sub">训练者 {len(result.trainers)} 个 · 被训练者 {len(result.trainees)} 个 ·
生成时间：{_esc(generated_at)} · 输出目录：{_esc(result.out_dir)}</div></header>
<div class="banner {'warn' if result.cancelled else 'ok'}">
总场次 {result.total_matches}（完成 {result.completed_matches}）：
计分场次 {result.scored_matches}，自对弈分析场次 {result.self_matches}（不计分），运行错误 {result.error_matches}。
</div>
<section><h2>被训练者排名（自对弈不计入）</h2>
<table class="data"><thead><tr><th>#</th><th>被训练者</th><th>计分场次</th><th>胜/平/负</th>
<th>胜率</th><th>期望得分</th><th>未获胜率</th><th>对训练者期望分</th>
<th>对被训练者期望分</th><th>自对弈场次</th><th>错误</th></tr></thead>
<tbody>{_rank_rows(result)}</tbody></table></section>
<section><h2>训练者表现（仅统计对训练者的比赛）</h2>
<table class="data"><thead><tr><th>训练者</th><th>场次</th><th>胜/平/负</th><th>胜率</th>
<th>期望得分</th><th>未获胜率</th></tr></thead><tbody>{_trainer_rows(result)}</tbody></table></section>
<section><h2>自对弈分析（不计入得分）</h2>
<table class="data"><thead><tr><th>被训练者</th><th>场次</th><th>A 胜</th><th>B 胜</th>
<th>平</th><th>错误</th><th>平均 A 分</th><th>平均 B 分</th></tr></thead>
<tbody>{_self_rows(result)}</tbody></table>
<p class="muted">自对弈用于观察同一策略在 A/B 两侧的稳定性，不参与上面的排名与期望得分。</p></section>
<section><h2>被训练者 × 对手矩阵（单元格：期望得分 / 胜率；自对弈不计分）</h2>
{_matrix_rows(result)}</section>
<section><h2>对局明细（前 500 场）</h2>
<div class="scroll"><table class="data compact"><thead><tr><th>#</th><th>类型</th><th>场景</th>
<th>比分</th><th>从 A 视角</th><th>错误</th><th>回放</th></tr></thead>
<tbody>{''.join(match_rows) or '<tr><td colspan="7">无对局</td></tr>'}</tbody></table></div></section>
<footer>由 Lite3 对抗策略仿真平台 ANALYSIS 层生成 · 训练赛 schema {_esc(SCHEMA_TRAINING)} · 页面自包含</footer>
</main></body></html>
"""
    report_path = target / "report.html"
    report_path.write_text(html_text, encoding="utf-8")
    (target / "training_report.html").write_text(html_text, encoding="utf-8")

    # CSV：每场一行
    rows = []
    for item in result.matches:
        rows.append({
            "index": item["index"],
            "pair_index": item["pair_index"],
            "kind": item["kind"],
            "scored": item["scored"],
            "trainee_keys": "|".join(item.get("trainee_keys") or []),
            "trainer_key": item.get("trainer_key") or "",
            "a_key": item.get("a_key"),
            "b_key": item.get("b_key"),
            "score_a": item["score"][0],
            "score_b": item["score"][1],
            "winner": item.get("winner"),
            "arena_id": item.get("arena_id"),
            "seed": item.get("seed"),
            "sensor_a": item.get("sensor_a"),
            "spawn_mode": item.get("spawn_mode"),
            "error": item.get("error") or "",
            "replay_id": item.get("replay_id") or "",
        })
    if rows:
        with (target / "matches.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    # CSV：被训练者汇总（自对弈单列，不计分）
    summary_rows = []
    for item in result.rankings:
        info = result.per_trainee[item["key"]]
        summary_rows.append({
            "rank": item["rank"],
            "trainee": item["display_name"],
            "scored_matches": info["scored_matches"],
            "self_matches": info["self_matches"],
            "wins": info["scored"]["wins"],
            "draws": info["scored"]["draws"],
            "losses": info["scored"]["losses"],
            "win_rate": info["scored"]["win_rate"],
            "expected_score": info["scored"]["expected_score"],
            "vs_trainers_expected": info["vs_trainers"]["expected_score"],
            "vs_trainees_expected": info["vs_trainees"]["expected_score"],
        })
    if summary_rows:
        with (target / "summary.csv").open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
    return report_path

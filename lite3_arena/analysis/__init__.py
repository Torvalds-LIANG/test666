"""ANALYSIS 层：批量锦标赛、统计评分、指标聚合、中文报告与缺陷搜索。

公开 API（DESIGN §11.5.5）::

    from lite3_arena.analysis import (
        TournamentConfig, TournamentResult,
        run_tournament, tournament_config_from_dict,
        write_report, load_tournament_result,
        TrainingConfig, TrainingResult, run_training, training_config_from_dict,
        write_training_report,
        BugFindConfig, BugReport, find_bugs,
    )

本层只依赖 ``numpy`` / ``matplotlib`` / 标准库以及 ``lite3_arena.core.types``、
``lite3_arena.strategies`` 的公开接口，不依赖 Web 层；CORE 引擎
（``lite3_arena.core.match``）按需延迟导入，因此 CORE 未就绪时其它功能仍可导入。
"""
from __future__ import annotations

from lite3_arena.analysis.metrics import (  # noqa: F401
    DOG_METRIC_KEYS,
    DOG_METRIC_LABELS_ZH,
    FAILURE_TYPE_LABELS_ZH,
    FAILURE_TYPES,
    aggregate_metrics,
    extract_match_metrics,
    overall_outcome_distribution,
    pair_aggregates,
    sensor_robustness,
    victim_expected_score,
    victim_failure_types,
    victim_result,
)
from lite3_arena.analysis.ratings import (  # noqa: F401
    bradley_terry_ratings,
    build_win_matrix,
    compute_ratings,
    elo_update,
    expected_score,
    rank_strategies,
)
from lite3_arena.analysis.tournament import (  # noqa: F401
    MockMatchEngine,
    TournamentConfig,
    TournamentResult,
    derive_match_seed,
    make_mock_engine,
    resolve_arena_spec,
    resolve_rules_config,
    resolve_sensor_profile,
    resolve_spawn_config,
    run_tournament,
    tournament_config_from_dict,
)
from lite3_arena.analysis.report import (  # noqa: F401
    load_tournament_result,
    report_html,
    write_report,
)
from lite3_arena.analysis.training import (  # noqa: F401
    SCHEMA_TRAINING,
    TrainingConfig,
    TrainingResult,
    run_training,
    training_config_from_dict,
    write_training_report,
)
from lite3_arena.analysis.bugfinder import (  # noqa: F401
    BUGFIND_SCHEMA,
    BugFindConfig,
    BugReport,
    find_bugs,
    write_bug_report,
)

__all__ = [
    # 锦标赛
    "TournamentConfig",
    "TournamentResult",
    "run_tournament",
    "tournament_config_from_dict",
    "derive_match_seed",
    "resolve_arena_spec",
    "resolve_rules_config",
    "resolve_sensor_profile",
    "resolve_spawn_config",
    "make_mock_engine",
    "MockMatchEngine",
    # 训练赛
    "TrainingConfig",
    "TrainingResult",
    "run_training",
    "training_config_from_dict",
    "write_training_report",
    "SCHEMA_TRAINING",
    # 报告
    "write_report",
    "load_tournament_result",
    "report_html",
    # 缺陷搜索
    "BugFindConfig",
    "BugReport",
    "find_bugs",
    "write_bug_report",
    "BUGFIND_SCHEMA",
    # 评分
    "compute_ratings",
    "build_win_matrix",
    "elo_update",
    "expected_score",
    "bradley_terry_ratings",
    "rank_strategies",
    # 指标
    "aggregate_metrics",
    "extract_match_metrics",
    "overall_outcome_distribution",
    "pair_aggregates",
    "sensor_robustness",
    "victim_failure_types",
    "victim_result",
    "victim_expected_score",
    "DOG_METRIC_KEYS",
    "DOG_METRIC_LABELS_ZH",
    "FAILURE_TYPES",
    "FAILURE_TYPE_LABELS_ZH",
]

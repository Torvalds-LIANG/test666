"""锦标赛 / 缺陷搜索的异步任务管理（Web 层）。

实现方式（避免 Windows 上在 HTTP 线程里直接开多进程池的坑）：

1. Web 收到 ``POST /api/tournament`` / ``POST /api/bugfind``；
2. 把请求体写成 ``<out_dir>/tournament_config.json``、建立 ``progress.json``；
3. 用 ``subprocess.Popen`` 启动 **独立 CLI 子进程**
   ``python -m lite3_arena tournament --config ... --out ... --progress-file ...``
   （CLI 内部自己做 ``spawn`` 进程池，Web 线程完全不参与多进程）；
4. 后台线程轮询 progress 文件更新进度，子进程退出后读取结果 JSON/报告；
5. 取消 = ``terminate()`` 子进程（必要时 ``kill()``）。

响应形状严格遵循 ``docs/DESIGN.md`` §10.2.1（冻结）。
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from lite3_arena import PROJECT_ROOT, RESULTS_DIR
from lite3_arena.analysis.strategy_meta import NON_AUTONOMOUS_IDS
from lite3_arena.web.proc_guard import (
    create_job_guard,
    is_pid_alive,
    spawn_creationflags,
    terminate_tree,
)

__all__ = [
    "TaskError",
    "AsyncTask",
    "TaskManager",
    "build_cli_argv",
    "TOURNAMENT_STATUSES",
]

_LOG = logging.getLogger("lite3_arena.web.tournaments")

TOURNAMENT_STATUSES = ("running", "done", "error", "cancelled")
#: 已完成任务在内存中的保留时长（秒），过期清理避免无限增长
TASK_RETENTION_S = 24 * 60 * 60.0
#: 同时运行的任务数上限
MAX_RUNNING_TASKS = 8
#: 内存中保留的已完成任务上限
MAX_FINISHED_TASKS = 64
#: 读取日志尾部用于错误提示的最大字节数
LOG_TAIL_BYTES = 4096


class TaskError(Exception):
    """任务层错误（server 统一映射成 JSON 错误）。

    ``status`` 为建议的 HTTP 状态码，``code`` 为冻结错误码之一：
    ``bad_request`` / ``not_found`` / ``conflict`` / ``internal`` / ``unavailable``。
    """

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = str(code)
        self.message = str(message)


# ---------------------------------------------------------------------------
# 任务数据
# ---------------------------------------------------------------------------


@dataclass
class AsyncTask:
    """一个异步 CLI 任务（锦标赛或缺陷搜索）。"""

    id: str
    kind: str  # "tournament" | "training" | "bugfind"
    status: str = "running"
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    done: int = 0
    total: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    out_dir: Path | None = None
    config_path: Path | None = None
    progress_path: Path | None = None
    log_path: Path | None = None
    result: Any = None
    result_path: Path | None = None
    report_path: Path | None = None
    error: str | None = None
    progress_error: str | None = None
    cancelled: bool = False
    proc: subprocess.Popen[bytes] | None = None
    pid: int | None = None
    job: Any = None  # proc_guard.JobGuard（Windows Job Object；其它平台为空实现）
    thread: threading.Thread | None = None
    _log_file: Any = None

    @property
    def elapsed_s(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)


def _iso(ts: float | None) -> str | None:
    if not ts:
        return None
    try:
        return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")
    except Exception:  # pragma: no cover
        return None


# ---------------------------------------------------------------------------
# CLI 参数构造
# ---------------------------------------------------------------------------


def _format_strategy_arg(value: Any, where: str) -> str:
    """``{"id":..,"params":{..}}`` → CLI 语法 ``id:k=v,k2=v2``。"""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise TaskError(400, "bad_request", f"{where} 策略 id 不能为空")
        return text
    if not isinstance(value, dict):
        raise TaskError(400, "bad_request", f"{where} 必须是策略 id 或对象")
    sid = value.get("id") or value.get("strategy_id")
    if not isinstance(sid, str) or not sid.strip():
        raise TaskError(400, "bad_request", f"{where} 缺少策略 id")
    sid = sid.strip()
    params = value.get("params") or {}
    if not isinstance(params, dict):
        raise TaskError(400, "bad_request", f"{where}.params 必须是对象")
    pieces: list[str] = []
    for key, raw in params.items():
        key = str(key).strip()
        if not key:
            raise TaskError(400, "bad_request", f"{where}.params 存在空参数名")
        if isinstance(raw, bool):
            text = "true" if raw else "false"
        elif isinstance(raw, (int, float)):
            text = json.dumps(raw)
        elif isinstance(raw, str):
            text = raw
        else:
            text = json.dumps(raw, ensure_ascii=False)
        if any(ch in text for ch in (",", "=")) or any(ch in key for ch in (",", "=")):
            raise TaskError(
                400, "bad_request",
                f"{where}.params[{key}] 的值含逗号或等号，CLI 参数语法不支持；"
                f"请改用简单数值/字符串",
            )
        pieces.append(f"{key}={text}")
    return f"{sid}:{','.join(pieces)}" if pieces else sid


def build_cli_argv(
    kind: str,
    body: dict[str, Any],
    config_path: Path,
    out_dir: Path,
    progress_path: Path,
) -> list[str]:
    """构造 ``python -m lite3_arena <kind> ...`` 子进程参数。

    参数契约见 DESIGN §11.5.6；测试可用 ``TaskManager(cli_argv_builder=...)`` 整段替换。
    """
    if kind == "tournament":
        argv = [
            sys.executable, "-m", "lite3_arena", "tournament",
            "--config", str(config_path),
            "--out", str(out_dir),
            "--progress-file", str(progress_path),
        ]
        workers = body.get("max_workers")
        if workers is not None:
            argv += ["--workers", str(int(workers))]
        if body.get("save_replays"):
            argv.append("--save-replays")
        seeds = body.get("seeds")  # 兼容旧字段：覆盖 seeds_per_pair
        if seeds is not None:
            argv += ["--seeds", str(int(seeds))]
        return argv
    if kind == "bugfind":
        victim = _format_strategy_arg(body.get("victim"), "request.victim")
        argv = [
            sys.executable, "-m", "lite3_arena", "bugfind",
            "--victim", victim,
            "--out", str(out_dir),
            "--progress-file", str(progress_path),
        ]
        opponents = body.get("opponents") or []
        if opponents:
            if not isinstance(opponents, list):
                raise TaskError(400, "bad_request", "request.opponents 必须是数组")
            argv += [
                "--opponents",
                ",".join(_format_strategy_arg(o, f"request.opponents[{i}]")
                         for i, o in enumerate(opponents)),
            ]
        seeds = body.get("seeds", 20)
        argv += ["--seeds", str(int(seeds))]
        workers = body.get("max_workers", body.get("workers", 0)) or 0
        if int(workers) > 0:
            argv += ["--workers", str(int(workers))]
        if body.get("sensors"):
            argv += ["--sensors", ",".join(str(x) for x in body["sensors"])]
        if body.get("victim_sensor"):
            argv += ["--victim-sensor", str(body["victim_sensor"])]
        if body.get("opponent_sensor"):
            argv += ["--opponent-sensor", str(body["opponent_sensor"])]
        if body.get("arena_ids"):
            argv += ["--arenas", ",".join(str(x) for x in body["arena_ids"])]
        if body.get("spawn_modes"):
            argv += ["--spawn-modes", ",".join(str(x) for x in body["spawn_modes"])]
        return argv
    if kind == "training":
        argv = [
            sys.executable, "-m", "lite3_arena", "training",
            "--config", str(config_path),
            "--out", str(out_dir),
            "--progress-file", str(progress_path),
        ]
        workers = body.get("max_workers")
        if workers is not None:
            argv += ["--workers", str(int(workers))]
        if body.get("save_replays"):
            argv.append("--save-replays")
        return argv
    raise TaskError(400, "bad_request", f"未知任务类型: {kind!r}")


# ---------------------------------------------------------------------------
# 请求体校验 / 归一化
# ---------------------------------------------------------------------------


_META_CACHE: dict[str, dict[str, Any]] | None = None


def _strategy_meta_map() -> dict[str, dict[str, Any]]:
    """内置 + 插件策略元数据（懒加载；失败时退回空表，不影响任务创建）。"""
    global _META_CACHE
    if _META_CACHE is None:
        try:
            from lite3_arena.strategies.base import strategy_meta_by_id
            _META_CACHE = strategy_meta_by_id()
        except Exception:  # noqa: BLE001 - 元数据补全失败不应阻断任务
            _META_CACHE = {}
    return _META_CACHE


def _enrich_strategy_spec(sid: str, params: dict[str, Any], display: str = "") -> dict[str, Any]:
    """用运行期策略元数据补全显示名/描述/分级，避免报告里只剩 id。"""
    meta = _strategy_meta_map().get(sid) or {}
    name = str(display or meta.get("name") or sid)
    spec: dict[str, Any] = {
        "id": sid,
        "params": dict(params),
        "display_name": name,
    }
    for key in ("description", "category", "category_label", "tier", "alias", "note"):
        if meta.get(key):
            spec[key] = meta[key]
    return spec


def _reject_non_autonomous(items: Sequence[dict[str, Any]], role: str) -> None:
    bad = sorted({str(item["id"]) for item in items if str(item["id"]) in NON_AUTONOMOUS_IDS})
    if bad:
        raise TaskError(
            400, "bad_request",
            f"{role}不能使用真人遥控接口 {', '.join(bad)}：批量任务没有实时键盘输入，请选择自主策略。",
        )


def _normalize_strategy_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not value:
        raise TaskError(400, "bad_request", "request.strategies 必须是非空数组")
    if len(value) > 64:
        raise TaskError(400, "bad_request", "request.strategies 最多 64 个")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        where = f"request.strategies[{idx}]"
        if isinstance(item, str):
            sid = item.strip()
            if not sid:
                raise TaskError(400, "bad_request", f"{where} 不能为空")
            spec = _enrich_strategy_spec(sid, {})
        elif isinstance(item, dict):
            sid = item.get("id") or item.get("strategy_id")
            if not isinstance(sid, str) or not sid.strip():
                raise TaskError(400, "bad_request", f"{where} 缺少策略 id")
            sid = sid.strip()
            params = item.get("params") or {}
            if not isinstance(params, dict):
                raise TaskError(400, "bad_request", f"{where}.params 必须是对象")
            display = str(item.get("display_name") or item.get("name") or "")
            spec = _enrich_strategy_spec(sid, dict(params), display)
        else:
            raise TaskError(400, "bad_request", f"{where} 必须是字符串或对象")
        if spec["id"] in seen:
            raise TaskError(400, "bad_request", f"{where} 策略 id 重复: {spec['id']!r}")
        seen.add(spec["id"])
        out.append(spec)
    return out


def _normalize_tournament_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise TaskError(400, "bad_request", "请求体必须是 JSON object")
    config = dict(body)
    config["strategies"] = _normalize_strategy_list(body.get("strategies"))
    if len(config["strategies"]) < 2:
        raise TaskError(400, "bad_request", "request.strategies 至少需要 2 个策略（锦标赛是全配对）")
    _reject_non_autonomous(config["strategies"], "锦标赛")

    seeds = config.get("seeds_per_pair", 10)
    try:
        seeds_i = int(seeds)
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.seeds_per_pair 必须是整数") from None
    if not (1 <= seeds_i <= 1000):
        raise TaskError(400, "bad_request", "request.seeds_per_pair 需在 [1, 1000]")
    config["seeds_per_pair"] = seeds_i

    arena_mode = str(config.get("arena_mode", "rotate") or "rotate")
    if arena_mode not in ("rotate", "per_arena"):
        raise TaskError(400, "bad_request", "request.arena_mode 需为 rotate 或 per_arena")
    config["arena_mode"] = arena_mode

    if "arena_ids" in config and config["arena_ids"] is not None:
        ids = config["arena_ids"]
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            raise TaskError(400, "bad_request", "request.arena_ids 必须是场地 id 字符串数组")
        config["arena_ids"] = list(ids)

    workers = config.get("max_workers", 0)
    try:
        workers_i = int(workers)
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.max_workers 必须是整数") from None
    if not (0 <= workers_i <= 64):
        raise TaskError(400, "bad_request", "request.max_workers 需在 [0, 64]")
    config["max_workers"] = workers_i

    if "seed_base" in config:
        try:
            config["seed_base"] = int(config["seed_base"])
        except (TypeError, ValueError):
            raise TaskError(400, "bad_request", "request.seed_base 必须是整数") from None
    config["save_replays"] = bool(config.get("save_replays", False))

    # 兼容：DESIGN §10.4 body 用 "sensor"，analysis 契约字段为 "sensors"
    if "sensors" not in config and "sensor" in config:
        sensor = config["sensor"]
        config["sensors"] = sensor if isinstance(sensor, list) else [sensor]
    return config


def _normalize_bugfind_body(body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise TaskError(400, "bad_request", "请求体必须是 JSON object")
    config = dict(body)
    if config.get("victim") is None:
        raise TaskError(400, "bad_request", "request.victim 不能为空（受害策略 id）")
    victim_spec = _normalize_strategy_list([config.get("victim")])[0]
    config["victim"] = victim_spec
    opponents = config.get("opponents")
    if opponents is not None and not isinstance(opponents, list):
        raise TaskError(400, "bad_request", "request.opponents 必须是数组")
    opponent_specs = _normalize_strategy_list(opponents) if opponents else []
    if opponents is not None:
        config["opponents"] = opponent_specs
    _reject_non_autonomous([victim_spec, *opponent_specs], "缺陷搜索")

    # 感知：旧字段 sensor 仍兼容（两侧同档）；新字段可分别指定受害者/对手。
    legacy_sensor = config.get("sensor")
    if legacy_sensor is not None and not isinstance(legacy_sensor, str):
        raise TaskError(400, "bad_request", "request.sensor 必须是字符串")
    for field in ("victim_sensor", "opponent_sensor"):
        value = config.get(field)
        if value is not None:
            if not isinstance(value, str) or not value.strip():
                raise TaskError(400, "bad_request", f"request.{field} 必须是非空字符串")
            config[field] = value.strip()
    if legacy_sensor:
        # 旧字段 sensor 作为缺省值：只覆盖没有显式指定的一侧。
        if config.get("victim_sensor") is None:
            config["victim_sensor"] = str(legacy_sensor).strip()
        if config.get("opponent_sensor") is None:
            config["opponent_sensor"] = str(legacy_sensor).strip()

    sensors = config.get("sensors")
    if sensors is not None:
        if isinstance(sensors, str):
            sensors = [sensors]
        if not isinstance(sensors, list) or any(
            not isinstance(x, str) or not x.strip() for x in sensors
        ):
            raise TaskError(400, "bad_request", "request.sensors 必须是感知档字符串数组")
        config["sensors"] = [x.strip() for x in sensors]

    for field in ("arena_ids", "spawn_modes"):
        value = config.get(field)
        if value is None:
            continue
        if not isinstance(value, list) or any(
            not isinstance(x, str) or not x.strip() for x in value
        ):
            raise TaskError(400, "bad_request", f"request.{field} 必须是字符串数组")
        config[field] = [x.strip() for x in value]

    try:
        seeds = int(config.get("seeds", 20))
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.seeds 必须是整数") from None
    if not (1 <= seeds <= 10000):
        raise TaskError(400, "bad_request", "request.seeds 需在 [1, 10000]")
    config["seeds"] = seeds
    try:
        workers = int(config.get("max_workers", config.get("workers", 0)) or 0)
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.max_workers 必须是整数") from None
    if not (0 <= workers <= 64):
        raise TaskError(400, "bad_request", "request.max_workers 需在 [0, 64]")
    config["max_workers"] = workers
    return config


def _normalize_training_body(body: Any) -> dict[str, Any]:
    """训练赛请求体：trainers/trainees + 常用实验参数。"""
    if not isinstance(body, dict):
        raise TaskError(400, "bad_request", "请求体必须是 JSON object")
    config = dict(body)
    trainers = _normalize_strategy_list(config.get("trainers"))
    trainees = _normalize_strategy_list(config.get("trainees"))
    trainer_ids = {str(item["id"]) for item in trainers}
    trainee_ids = {str(item["id"]) for item in trainees}
    overlap = trainer_ids & trainee_ids
    if overlap:
        raise TaskError(
            400, "bad_request",
            "训练者和被训练者不能包含同一策略: " + ", ".join(sorted(overlap)),
        )
    config["trainers"] = trainers
    config["trainees"] = trainees
    _reject_non_autonomous(trainers + trainees, "训练赛")

    try:
        seeds = int(config.get("seeds_per_pair", config.get("seeds", 3)))
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.seeds_per_pair 必须是整数") from None
    if not (1 <= seeds <= 1000):
        raise TaskError(400, "bad_request", "request.seeds_per_pair 需在 [1, 1000]")
    config["seeds_per_pair"] = seeds

    workers = config.get("max_workers", 0)
    try:
        workers_i = int(workers)
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.max_workers 必须是整数") from None
    if not (0 <= workers_i <= 64):
        raise TaskError(400, "bad_request", "request.max_workers 需在 [0, 64]")
    config["max_workers"] = workers_i

    if "arena_ids" in config and config["arena_ids"] is not None:
        ids = config["arena_ids"]
        if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids):
            raise TaskError(400, "bad_request", "request.arena_ids 必须是场地 id 字符串数组")
        config["arena_ids"] = list(ids)

    sensor = config.get("sensor")
    if sensor is not None:
        if not isinstance(sensor, str) or not sensor.strip():
            raise TaskError(400, "bad_request", "request.sensor 必须是非空字符串")
        config["sensors"] = [sensor.strip()]
    sensors = config.get("sensors")
    if sensors is not None:
        if isinstance(sensors, str):
            sensors = [sensors]
        if not isinstance(sensors, list) or any(
            not isinstance(x, str) or not x.strip() for x in sensors
        ):
            raise TaskError(400, "bad_request", "request.sensors 必须是感知档字符串数组")
        config["sensors"] = [x.strip() for x in sensors]

    try:
        config["seed_base"] = int(config.get("seed_base", 7000))
    except (TypeError, ValueError):
        raise TaskError(400, "bad_request", "request.seed_base 必须是整数") from None
    config["save_replays"] = bool(config.get("save_replays", False))
    return config


# ---------------------------------------------------------------------------
# 残留任务恢复（服务异常退出后的孤儿进程/陈旧进度）
# ---------------------------------------------------------------------------
PROGRESS_RUNNING = "running"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_progress_status(path: Path, *, status: str, error: str | None,
                           recovered: bool = False) -> None:
    data = _read_json(path)
    data["status"] = str(status)
    data["error"] = error
    data.setdefault("done", 0)
    data.setdefault("total", 0)
    if recovered:
        data["recovered_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        data["recovered"] = True
    try:
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:  # pragma: no cover
        _LOG.warning("写进度文件失败: %s", path, exc_info=True)


def _task_meta_path(out_dir: Path) -> Path:
    return out_dir / "task_meta.json"


def _write_task_meta(task: "AsyncTask") -> None:
    """记录任务 PID / 所属 Web 服务 PID，供下次启动恢复残留任务。"""
    if task.out_dir is None or task.pid is None:
        return
    try:
        _task_meta_path(task.out_dir).write_text(json.dumps({
            "task_id": task.id,
            "kind": task.kind,
            "pid": int(task.pid),
            "manager_pid": os.getpid(),
            "started_at": task.started_at or time.time(),
            "out_dir": str(task.out_dir),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:  # pragma: no cover
        _LOG.warning("写 task_meta.json 失败: %s", task.out_dir, exc_info=True)


def _terminate_process_tree(pid: int | None, *, timeout: float = 8.0) -> None:
    """终止任务进程树（Windows taskkill /T；POSIX 进程组）。"""
    if not pid:
        return
    try:
        terminate_tree(int(pid), timeout=timeout)
    except Exception:  # pragma: no cover
        _LOG.warning("终止任务进程树失败 PID=%s", pid, exc_info=True)


def recover_orphaned_tasks(results_dir: str | Path, *, kill_live: bool = True,
                           manager_pid: int | None = None) -> list[dict[str, Any]]:
    """扫描旧 Web 任务目录，终止/标记"服务退出后残留"的任务。

    判定依据 ``<out_dir>/task_meta.json`` 中的 ``pid`` 与 ``manager_pid``：
    - 子进程存活且其 Web 服务进程已不在 → 视为孤儿，终止进程树并标记 error；
    - 子进程已退出 → 标记 error（任务未完成）；
    - 子进程存活且属于另一个仍在运行的 Web 服务 → 保留不动；
    - 旧版本没有 task_meta 的 running 进度 → 仅标记中断（不杀未知进程）。
    """
    root = Path(results_dir)
    if not root.is_dir():
        return []
    current_pid = int(manager_pid) if manager_pid is not None else os.getpid()
    recovered: list[dict[str, Any]] = []
    for out_dir in sorted(root.iterdir()):
        if not out_dir.is_dir():
            continue
        if out_dir.name[:2] not in ("t_", "b_", "r_"):
            continue
        progress = out_dir / "progress.json"
        if not progress.is_file():
            continue
        data = _read_json(progress)
        if str(data.get("status") or "") != PROGRESS_RUNNING:
            continue
        if (out_dir / "result.json").is_file() or (out_dir / "bug_report.json").is_file():
            # 进程已产出结果但进度未来得及更新：按完成处理，不误标
            try:
                data["status"] = "done"
                data["error"] = None
                data.setdefault("recovered_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
                progress.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            except OSError:  # pragma: no cover
                pass
            continue
        meta = _read_json(_task_meta_path(out_dir))
        pid = int(meta.get("pid") or 0) or None
        owner = int(meta.get("manager_pid") or 0) or None
        action = "no_meta"
        note = "旧版本任务没有 PID 记录，已标记为中断；如仍有残留进程请手动检查"
        if pid:
            alive = is_pid_alive(pid)
            owner_alive = bool(owner and owner != current_pid and is_pid_alive(owner))
            if alive and owner_alive:
                # 另一个仍存活的 Web 服务实例拥有它，交给那个实例管理
                continue
            if alive:
                if kill_live:
                    _terminate_process_tree(pid)
                    action = "killed"
                    note = f"检测到服务退出后残留的 CLI 任务（PID {pid}），已终止进程树"
                else:
                    action = "alive"
                    note = f"检测到残留 CLI 任务（PID {pid}），未终止（kill_live=False）"
            else:
                action = "dead"
                note = "任务子进程已退出，标记为中断（未完成）"
        _write_progress_status(progress, status="error", error=note, recovered=True)
        kind = {"t_": "tournament", "r_": "training", "b_": "bugfind"}.get(
            out_dir.name[:2], "bugfind")
        record = {"task_dir": out_dir.name, "kind": kind,
                  "action": action, "pid": pid, "note": note}
        try:
            (out_dir / "orphan_recovery.json").write_text(
                json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:  # pragma: no cover
            pass
        recovered.append(record)
        _LOG.warning("恢复残留任务 %s：%s", out_dir.name, note)
    return recovered


# ---------------------------------------------------------------------------
# 任务管理器
# ---------------------------------------------------------------------------


#: Web 状态接口单次最多返回的 matches 数；超过则省略并在前端提示用报告/JSON 查看。
WEB_MATCH_LIMIT = 5000
#: result.json 超过该大小时优先加载 result_summary.json，避免服务端/浏览器同时吃下 1GB+ JSON。
WEB_RESULT_FILE_LIMIT = 32 * 1024 * 1024


def _web_result(result: Any) -> Any:
    """返回适合浏览器渲染的结果副本；大结果的 matches 省略，避免 OOM。"""
    if not isinstance(result, dict):
        return result
    matches = result.get("matches")
    if not isinstance(matches, list) or len(matches) <= WEB_MATCH_LIMIT:
        return result
    out = dict(result)
    out["matches"] = []
    out["matches_count"] = len(matches)
    out["matches_truncated"] = True
    return out


class TaskManager:
    """管理锦标赛 / 缺陷搜索的 CLI 子进程异步任务。"""

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        results_dir: str | Path | None = None,
        cli_argv_builder: Callable[..., list[str]] | None = None,
        poll_interval: float = 0.2,
        max_running: int = MAX_RUNNING_TASKS,
    ) -> None:
        self.root = Path(root) if root is not None else PROJECT_ROOT
        self.results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
        self.cli_argv_builder = cli_argv_builder
        self.poll_interval = max(0.05, float(poll_interval))
        self.max_running = int(max_running)
        self._lock = threading.RLock()
        self._tasks: dict[str, AsyncTask] = {}
        self._stop_evt = threading.Event()
        self._closed = False
        # 只有真实 Web 服务（默认 results 目录 + 项目根）才自动扫描旧任务；
        # 测试使用临时结果目录时不会触碰真实结果。
        self.recovered: list[dict[str, Any]] = []
        if (results_dir is None and self.results_dir == RESULTS_DIR
                and self.root.resolve() == PROJECT_ROOT.resolve()):
            try:
                self.recovered = recover_orphaned_tasks(
                    self.results_dir, manager_pid=os.getpid())
            except Exception:  # pragma: no cover - 恢复失败不应阻断服务启动
                _LOG.warning("残留任务扫描失败", exc_info=True)

    # -- CLI 就绪判断 -----------------------------------------------------

    def cli_ready(self) -> bool:
        """CLI 是否就绪（允许测试注入 argv_builder 绕过文件检查）。"""
        if self.cli_argv_builder is not None:
            return True
        cli_file = self.root / "lite3_arena" / "cli.py"
        main_file = self.root / "lite3_arena" / "__main__.py"
        return cli_file.is_file() and main_file.is_file()

    # -- 创建任务 ---------------------------------------------------------

    def create(self, kind: str, body: Any) -> AsyncTask:
        if kind not in ("tournament", "training", "bugfind"):
            raise TaskError(400, "bad_request", f"未知任务类型: {kind!r}")
        if self._closed:
            raise TaskError(503, "unavailable", "服务正在关闭，无法创建任务")
        if not self.cli_ready():
            raise TaskError(
                503, "unavailable",
                "CLI 尚未就绪（缺少 lite3_arena/cli.py 或 __main__.py），"
                "锦标赛/缺陷搜索功能暂不可用",
            )
        if kind == "tournament":
            config = _normalize_tournament_body(body)
        elif kind == "training":
            config = _normalize_training_body(body)
        else:
            config = _normalize_bugfind_body(body)

        with self._lock:
            self._sweep_locked()
            running = sum(1 for t in self._tasks.values() if t.status == "running")
            if running >= self.max_running:
                raise TaskError(
                    503, "unavailable",
                    f"同时运行的任务已达上限（{self.max_running}），请等待现有任务完成",
                )
            prefix = {"tournament": "t", "training": "r", "bugfind": "b"}[kind]
            task_id = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}_{secrets.token_hex(3)}"
            out_dir = self.results_dir / task_id
            task = AsyncTask(id=task_id, kind=kind, config=config, out_dir=out_dir)
            self._tasks[task_id] = task

        try:
            self._prepare_files(task)
            self._launch(task)
        except TaskError:
            with self._lock:
                self._tasks.pop(task.id, None)
            raise
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._tasks.pop(task.id, None)
            raise TaskError(
                500, "internal", f"启动任务失败: {type(exc).__name__}: {exc}"
            ) from exc
        _LOG.info("创建 %s 任务 %s（输出目录 %s）", kind, task.id, out_dir)
        return task

    def _prepare_files(self, task: AsyncTask) -> None:
        assert task.out_dir is not None
        task.out_dir.mkdir(parents=True, exist_ok=True)
        if task.kind == "tournament":
            task.config_path = task.out_dir / "tournament_config.json"
        elif task.kind == "training":
            task.config_path = task.out_dir / "training_config.json"
        else:
            # CLI bugfind 没有 --config 参数：把请求体存档备查（同时供测试用）
            task.config_path = task.out_dir / "bugfind_config.json"
        task.config_path.write_text(
            json.dumps(task.config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        task.progress_path = task.out_dir / "progress.json"
        task.progress_path.write_text(
            json.dumps({"done": 0, "total": 0, "status": "running", "error": None},
                       ensure_ascii=False),
            encoding="utf-8",
        )
        task.log_path = task.out_dir / "task.log"

    def _launch(self, task: AsyncTask) -> None:
        assert task.config_path is not None
        assert task.out_dir is not None
        assert task.progress_path is not None
        assert task.log_path is not None
        if self.cli_argv_builder is not None:
            argv = self.cli_argv_builder(
                task.kind, task.config, task.config_path, task.out_dir, task.progress_path
            )
        else:
            argv = build_cli_argv(
                task.kind, task.config, task.config_path, task.out_dir, task.progress_path
            )
        argv = [str(x) for x in argv]
        _LOG.debug("任务 %s 子进程: %s", task.id, argv)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        old_path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.root) + (os.pathsep + old_path if old_path else "")
        task._log_file = open(task.log_path, "ab")  # noqa: SIM115 - 生命周期由 monitor 关闭
        try:
            task.proc = subprocess.Popen(
                argv,
                cwd=str(self.root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=task._log_file,
                stderr=subprocess.STDOUT,
                **spawn_creationflags(),
            )
        except Exception:
            try:
                task._log_file.close()
            finally:
                task._log_file = None
            raise
        task.started_at = time.time()
        task.pid = int(task.proc.pid)
        # Windows Job Object：服务被强杀/控制台关闭时由内核回收整个任务进程树，
        # 避免 CLI+multiprocessing worker 变孤儿（2026-11-27 实测问题）。
        try:
            task.job = create_job_guard()
            if not task.job.assign(task.pid):
                task.job = None
        except Exception:  # pragma: no cover
            task.job = None
        _write_task_meta(task)
        task.thread = threading.Thread(
            target=self._monitor, args=(task,), name=f"lite3-task-{task.id}", daemon=True
        )
        task.thread.start()

    # -- 后台监控 ---------------------------------------------------------

    def _monitor(self, task: AsyncTask) -> None:
        rc: int | None = None
        try:
            proc = task.proc
            assert proc is not None
            while not self._stop_evt.is_set():
                rc = proc.poll()
                self._read_progress(task)
                if rc is not None:
                    break
                time.sleep(self.poll_interval)
            if rc is None:  # 服务关闭
                rc = proc.poll()
        except Exception:  # pragma: no cover - 监控线程兜底
            _LOG.exception("任务 %s 监控线程异常", task.id)
        finally:
            try:
                self._finalize(task, rc)
            except Exception:  # pragma: no cover
                _LOG.exception("任务 %s 收尾失败", task.id)
                task.status = "error"
                task.error = task.error or "任务收尾失败"
                task.finished_at = time.time()
            log_file = task._log_file
            task._log_file = None
            if log_file is not None:
                try:
                    log_file.close()
                except Exception:  # pragma: no cover
                    pass
            job = getattr(task, "job", None)
            task.job = None
            if job is not None:
                try:
                    job.close()
                except Exception:  # pragma: no cover
                    pass

    def _finalize(self, task: AsyncTask, rc: int | None) -> None:
        self._read_progress(task)
        task.finished_at = time.time()
        if task.cancelled:
            task.status = "cancelled"
            task.error = None
            return
        if rc == 0:
            self._load_result(task)
            if task.result is not None:
                task.status = "done"
                task.error = None
            elif task.progress_error:
                task.status = "error"
                task.error = task.progress_error
            else:
                task.status = "error"
                expected = self.expected_result_name(task)
                task.error = (
                    f"CLI 正常退出但未产出结果文件：{task.out_dir / expected if task.out_dir else expected}"
                )
            return
        task.status = "error"
        progress_error = task.progress_error
        tail = self._tail_log(task)
        if progress_error:
            task.error = progress_error + (f"\n{tail}" if tail else "")
        else:
            task.error = f"CLI 子进程异常退出（退出码 {rc}）" + (f"\n{tail}" if tail else "")
        _LOG.warning("任务 %s 失败: %s", task.id, task.error)

    def _read_progress(self, task: AsyncTask) -> None:
        path = task.progress_path
        if path is None:
            return
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError):
            return
        try:
            data = json.loads(text)
        except ValueError:
            return  # 子进程可能正在写，忽略半截 JSON
        if not isinstance(data, dict):
            return
        for key in ("done", "total"):
            value = data.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, int) and value >= 0:
                setattr(task, key, value)
        error = data.get("error")
        if error:
            task.progress_error = str(error)
        pstatus = data.get("status")
        if pstatus == "error" and not task.progress_error:
            task.progress_error = str(data.get("message") or "CLI 报告任务失败")

    def expected_result_name(self, task: AsyncTask) -> str:
        return "result.json" if task.kind in ("tournament", "training") else "bug_report.json"

    def _result_candidates(self, task: AsyncTask) -> list[str]:
        if task.kind == "tournament":
            return ["result_summary.json", "result.json", "tournament_result.json"]
        if task.kind == "training":
            return ["result_summary.json", "result.json", "training_result.json"]
        return ["bug_report.json", "bugreport.json", "bug_find_result.json"]

    def _load_result(self, task: AsyncTask) -> None:
        if task.out_dir is None:
            return
        names = [n for n in self._result_candidates(task) if n != "result_summary.json"]
        summary_path = task.out_dir / "result_summary.json"
        full_path = task.out_dir / "result.json"
        if (summary_path.is_file() and full_path.is_file()
                and full_path.stat().st_size > WEB_RESULT_FILE_LIMIT):
            names.insert(0, "result_summary.json")
        for name in names:
            path = task.out_dir / name
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                task.error = f"结果文件解析失败 {path}: {exc}"
                _LOG.warning("任务 %s 结果解析失败: %s", task.id, exc)
                return
            task.result = data
            # 轻量 summary 只用于 Web 展示；导出 JSON 仍指向完整 result.json
            if path.name == "result_summary.json":
                full_result = task.out_dir / "result.json"
                task.result_path = full_result if full_result.is_file() else path
            else:
                task.result_path = path
            report = task.out_dir / "report.html"
            if report.is_file():
                task.report_path = report
            return
        # 兜底：任意非配置文件
        try:
            for path in sorted(task.out_dir.glob("*.json")):
                if path.name in ("tournament_config.json", "training_config.json",
                                  "bugfind_config.json", "progress.json"):
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                task.result = data
                task.result_path = path
                return
        except OSError:  # pragma: no cover
            return

    def _tail_log(self, task: AsyncTask, max_bytes: int = LOG_TAIL_BYTES) -> str:
        path = task.log_path
        if path is None or not path.is_file():
            return ""
        try:
            with open(path, "rb") as fh:
                try:
                    fh.seek(-max_bytes, os.SEEK_END)
                except OSError:
                    fh.seek(0)
                raw = fh.read()
        except OSError:  # pragma: no cover
            return ""
        text = raw.decode("utf-8", "replace").strip()
        if len(text) > 1500:
            text = "..." + text[-1500:]
        return text

    # -- 查询/取消 --------------------------------------------------------

    def get(self, task_id: str) -> AsyncTask:
        with self._lock:
            self._sweep_locked()
            task = self._tasks.get(task_id)
        if task is None:
            task = self._load_historical(task_id)
        if task is None:
            raise KeyError(task_id)
        return task

    def _load_historical(self, task_id: str) -> AsyncTask | None:
        """服务重启后按目录恢复已完成的锦标赛/训练赛/缺陷搜索任务（只读）。"""
        if not isinstance(task_id, str) or len(task_id) < 3:
            return None
        kind = {"t_": "tournament", "r_": "training", "b_": "bugfind"}.get(task_id[:2])
        if kind is None:
            return None
        out_dir = self.results_dir / task_id
        if not out_dir.is_dir() or not (out_dir / "progress.json").is_file():
            return None
        progress = _read_json(out_dir / "progress.json")
        if str(progress.get("status") or "") != "done":
            return None
        config_name = {"tournament": "tournament_config.json",
                       "training": "training_config.json",
                       "bugfind": "bugfind_config.json"}[kind]
        task = AsyncTask(
            id=task_id, kind=kind, status="done", out_dir=out_dir,
            created_at=float(progress.get("started_at") or time.time()),
            finished_at=float(progress.get("finished_at") or time.time()),
            done=int(progress.get("done") or 0), total=int(progress.get("total") or 0),
            config_path=out_dir / config_name,
            progress_path=out_dir / "progress.json",
            log_path=out_dir / "task.log",
        )
        self._load_result(task)
        if task.result is None:
            return None
        if (out_dir / "report.html").is_file():
            task.report_path = out_dir / "report.html"
        with self._lock:
            self._tasks[task_id] = task
        return task

    def get_typed(self, task_id: str, kind: str) -> AsyncTask:
        task = self.get(task_id)
        if task.kind != kind:
            raise KeyError(task_id)
        return task

    def history(self, kind: str = "tournament", limit: int = 20) -> list[dict[str, Any]]:
        """扫描 results/ 下已完成的任务，供服务重启后从页面载入历史结果。"""
        prefix = {"tournament": "t_", "training": "r_", "bugfind": "b_"}.get(kind)
        if prefix is None:
            return []
        config_names = {
            "tournament": ("tournament_config.json", "config.json"),
            "training": ("training_config.json", "config.json"),
            "bugfind": ("bugfind_config.json", "config.json"),
        }[kind]
        candidates: list[tuple[float, Path, dict[str, Any]]] = []
        try:
            children = list(self.results_dir.iterdir())
        except OSError:
            return []
        for out_dir in children:
            if not out_dir.is_dir() or not out_dir.name.startswith(prefix):
                continue
            progress_path = out_dir / "progress.json"
            if not progress_path.is_file():
                continue
            progress = _read_json(progress_path)
            if str(progress.get("status") or "") != "done":
                continue
            try:
                mtime = out_dir.stat().st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, out_dir, progress))
        candidates.sort(key=lambda item: item[0], reverse=True)
        entries: list[dict[str, Any]] = []
        for mtime, out_dir, progress in candidates[: max(1, int(limit))]:
            config: dict[str, Any] = {}
            for name in config_names:
                config_path = out_dir / name
                if config_path.is_file():
                    config = _read_json(config_path)
                    if config:
                        break
            strategies = config.get("strategies") or config.get("trainers") or []
            names = [str(item.get("display_name") or item.get("id") or "")
                     for item in strategies if isinstance(item, dict)]
            rules = config.get("rules") if isinstance(config.get("rules"), dict) else {}
            entries.append({
                "task_id": out_dir.name,
                "kind": kind,
                "status": "done",
                "done": int(progress.get("done") or 0),
                "total": int(progress.get("total") or 0),
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)),
                "strategy_count": len(strategies),
                "strategy_names": names[:5],
                "rounds": rules.get("rounds"),
                "has_report": (out_dir / "report.html").is_file(),
            })
        return entries

    def status_dict(self, task: AsyncTask) -> dict[str, Any]:
        """``GET /api/tournament/<id>`` / ``GET /api/bugfind/<id>`` 响应体（冻结形状）。"""
        progress = {"done": int(task.done), "total": int(task.total)}
        result = _web_result(task.result) if task.status == "done" else None
        if task.kind == "tournament":
            return {
                "tournament_id": task.id,
                "status": task.status,
                "progress": progress,
                "result": result,
                "report_url": f"/api/tournament/{task.id}/report",
                "error": task.error,
            }
        if task.kind == "training":
            return {
                "training_id": task.id,
                "status": task.status,
                "progress": progress,
                "result": result,
                "report_url": f"/api/training/{task.id}/report",
                "error": task.error,
            }
        return {
            "bugfind_id": task.id,
            "status": task.status,
            "progress": progress,
            "report": result,
            "report_url": f"/api/bugfind/{task.id}/report",
            "error": task.error,
        }

    def cancel(self, task_id: str) -> AsyncTask:
        task = self.get(task_id)
        with self._lock:
            if task.status != "running":
                return task
            task.cancelled = True
        # 先按进程树终止（Windows taskkill /T），否则只杀 Popen 壳进程会留下 worker
        _terminate_process_tree(task.pid)
        proc = task.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:  # pragma: no cover - 进程可能已退出
                pass
        thread = task.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        proc = task.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:  # pragma: no cover
                pass
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.5)
        with self._lock:
            if task.status == "running":
                task.status = "cancelled"
                task.finished_at = time.time()
                task.error = None
        _LOG.info("任务 %s 已取消（状态 %s）", task.id, task.status)
        return task

    # -- 结果文件（report / export）--------------------------------------

    def replay_dirs(self) -> list[Path]:
        """所有任务（含已结束、仍在内存中的）可能保存回放的目录。"""
        with self._lock:
            tasks = list(self._tasks.values())
        dirs: list[Path] = []
        for task in tasks:
            if task.out_dir is None:
                continue
            candidate = Path(task.out_dir) / "replays"
            if candidate.is_dir():
                dirs.append(candidate)
        return dirs

    def report_file(self, task_id: str) -> Path:
        task = self.get(task_id)
        if task.status != "done":
            raise TaskError(409, "conflict", "任务尚未完成，报告不可用")
        candidates: list[Path] = []
        if task.out_dir is not None:
            candidates.append(task.out_dir / "report.html")
            if task.kind == "bugfind":
                candidates.append(task.out_dir / "bug_report.html")
            elif task.kind == "training":
                candidates.append(task.out_dir / "training_report.html")
        for path in candidates:
            if path.is_file():
                return path
        raise TaskError(409, "conflict", "任务已完成但没有生成 HTML 报告文件")

    def export_file(self, task_id: str, fmt: str) -> Path:
        task = self.get(task_id)
        if task.kind not in ("tournament", "training"):
            raise TaskError(404, "not_found", "该任务不支持导出")
        if task.status != "done":
            raise TaskError(409, "conflict", "任务尚未完成，结果不可导出")
        fmt = (fmt or "").strip().lower()
        if fmt == "json":
            if task.result_path is not None and task.result_path.is_file():
                return task.result_path
            raise TaskError(404, "not_found", "结果 JSON 文件不存在")
        if fmt == "csv":
            if task.out_dir is not None:
                for name in ("matches.csv", "summary.csv"):
                    path = task.out_dir / name
                    if path.is_file():
                        return path
            raise TaskError(404, "not_found", "CSV 文件不存在（报告可能尚未生成）")
        raise TaskError(400, "bad_request", f"format 非法: {fmt!r}（可选 json/csv）")

    # -- 过期清理/关闭 ----------------------------------------------------

    def _sweep_locked(self) -> None:
        now = time.time()
        finished = [
            t for t in self._tasks.values()
            if t.status != "running" and (now - (t.finished_at or t.created_at)) > TASK_RETENTION_S
        ]
        for task in finished:
            self._tasks.pop(task.id, None)
        if len(self._tasks) > MAX_FINISHED_TASKS + self.max_running:
            ordered = sorted(
                (t for t in self._tasks.values() if t.status != "running"),
                key=lambda t: t.finished_at or t.created_at,
            )
            for task in ordered[: len(self._tasks) - MAX_FINISHED_TASKS]:
                self._tasks.pop(task.id, None)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            tasks = list(self._tasks.values())
        self._stop_evt.set()
        running = [t for t in tasks if t.status == "running"]
        for task in running:
            _terminate_process_tree(task.pid)
            proc = task.proc
            if proc is not None:
                try:
                    proc.terminate()
                except Exception:  # pragma: no cover
                    pass
        threads: list[threading.Thread] = []
        for task in running:
            thread = task.thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=3.0)
            threads.append(thread) if thread is not None else None
        for task in running:
            proc = task.proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except Exception:  # pragma: no cover
                    pass
            job = getattr(task, "job", None)
            task.job = None
            if job is not None:
                try:
                    job.close()
                except Exception:  # pragma: no cover
                    pass
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=1.0)
        _LOG.info("任务管理器已关闭（清理 %d 个运行中任务）", len(running))

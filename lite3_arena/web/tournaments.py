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
from typing import Any, Callable

from lite3_arena import PROJECT_ROOT, RESULTS_DIR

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
    kind: str  # "tournament" | "bugfind"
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
        return argv
    raise TaskError(400, "bad_request", f"未知任务类型: {kind!r}")


# ---------------------------------------------------------------------------
# 请求体校验 / 归一化
# ---------------------------------------------------------------------------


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
            spec = {"id": sid, "params": {}, "display_name": sid}
        elif isinstance(item, dict):
            sid = item.get("id") or item.get("strategy_id")
            if not isinstance(sid, str) or not sid.strip():
                raise TaskError(400, "bad_request", f"{where} 缺少策略 id")
            sid = sid.strip()
            params = item.get("params") or {}
            if not isinstance(params, dict):
                raise TaskError(400, "bad_request", f"{where}.params 必须是对象")
            display = item.get("display_name") or sid
            spec = {"id": sid, "params": dict(params), "display_name": str(display)}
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
    _format_strategy_arg(config.get("victim"), "request.victim")
    opponents = config.get("opponents")
    if opponents is not None and not isinstance(opponents, list):
        raise TaskError(400, "bad_request", "request.opponents 必须是数组")
    for i, item in enumerate(opponents or []):
        _format_strategy_arg(item, f"request.opponents[{i}]")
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


# ---------------------------------------------------------------------------
# 任务管理器
# ---------------------------------------------------------------------------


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
        if kind not in ("tournament", "bugfind"):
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
            prefix = "t" if kind == "tournament" else "b"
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
            task.config_path.write_text(
                json.dumps(task.config, ensure_ascii=False, indent=2), encoding="utf-8"
            )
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
        creationflags = 0
        if os.name == "nt":  # pragma: no cover - Windows 专用
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        task._log_file = open(task.log_path, "ab")  # noqa: SIM115 - 生命周期由 monitor 关闭
        try:
            task.proc = subprocess.Popen(
                argv,
                cwd=str(self.root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=task._log_file,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except Exception:
            try:
                task._log_file.close()
            finally:
                task._log_file = None
            raise
        task.started_at = time.time()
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
        return "result.json" if task.kind == "tournament" else "bug_report.json"

    def _result_candidates(self, task: AsyncTask) -> list[str]:
        if task.kind == "tournament":
            return ["result.json", "tournament_result.json"]
        return ["bug_report.json", "bugreport.json", "bug_find_result.json"]

    def _load_result(self, task: AsyncTask) -> None:
        if task.out_dir is None:
            return
        for name in self._result_candidates(task):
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
            task.result_path = path
            report = task.out_dir / "report.html"
            if report.is_file():
                task.report_path = report
            return
        # 兜底：任意非配置文件
        try:
            for path in sorted(task.out_dir.glob("*.json")):
                if path.name in ("tournament_config.json", "bugfind_config.json", "progress.json"):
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
            raise KeyError(task_id)
        return task

    def get_typed(self, task_id: str, kind: str) -> AsyncTask:
        task = self.get(task_id)
        if task.kind != kind:
            raise KeyError(task_id)
        return task

    def status_dict(self, task: AsyncTask) -> dict[str, Any]:
        """``GET /api/tournament/<id>`` / ``GET /api/bugfind/<id>`` 响应体（冻结形状）。"""
        progress = {"done": int(task.done), "total": int(task.total)}
        result = task.result if task.status == "done" else None
        if task.kind == "tournament":
            return {
                "tournament_id": task.id,
                "status": task.status,
                "progress": progress,
                "result": result,
                "report_url": f"/api/tournament/{task.id}/report",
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
        proc = task.proc
        if proc is not None:
            try:
                proc.terminate()
            except Exception:  # pragma: no cover - 进程可能已退出
                pass
        thread = task.thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.5)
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
        for path in candidates:
            if path.is_file():
                return path
        raise TaskError(409, "conflict", "任务已完成但没有生成 HTML 报告文件")

    def export_file(self, task_id: str, fmt: str) -> Path:
        task = self.get(task_id)
        if task.kind != "tournament":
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
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=1.0)
        _LOG.info("任务管理器已关闭（清理 %d 个运行中任务）", len(running))

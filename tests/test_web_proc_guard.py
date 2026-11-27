# -*- coding: utf-8 -*-
"""Web 任务残留进程保护 / 孤儿恢复测试。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lite3_arena.web.proc_guard import (
    create_job_guard,
    is_pid_alive,
    terminate_tree,
)
from lite3_arena.web.tournaments import recover_orphaned_tasks


def _sleep_proc(seconds: float = 60.0) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c",
                             f"import time; time.sleep({float(seconds)})"])


def test_is_pid_alive_and_terminate_tree() -> None:
    proc = _sleep_proc()
    try:
        assert is_pid_alive(proc.pid)
        terminate_tree(proc.pid)
        proc.wait(timeout=10)
        assert not is_pid_alive(proc.pid)
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object 专用")
def test_job_guard_kills_on_close() -> None:
    proc = _sleep_proc()
    try:
        job = create_job_guard()
        assert job.assign(proc.pid)
        job.close()
        proc.wait(timeout=10)
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()


def _make_task_dir(root: Path, name: str, *, pid: int, manager_pid: int) -> Path:
    task_dir = root / name
    task_dir.mkdir(parents=True)
    (task_dir / "progress.json").write_text(json.dumps({
        "done": 3, "total": 100, "status": "running", "error": None,
    }), encoding="utf-8")
    (task_dir / "task_meta.json").write_text(json.dumps({
        "task_id": name, "kind": "tournament", "pid": pid,
        "manager_pid": manager_pid, "started_at": time.time(),
    }), encoding="utf-8")
    return task_dir


def test_recover_orphaned_task_kills_live_tree(tmp_path: Path) -> None:
    proc = _sleep_proc()
    try:
        task_dir = _make_task_dir(tmp_path, "t_20260101_000000_abcdef",
                                  pid=proc.pid, manager_pid=999999)
        rows = recover_orphaned_tasks(tmp_path, kill_live=True)
        assert rows and rows[0]["action"] == "killed"
        proc.wait(timeout=10)
        assert proc.poll() is not None
        progress = json.loads((task_dir / "progress.json").read_text(encoding="utf-8"))
        assert progress["status"] == "error"
        assert progress["recovered"] is True
        assert (task_dir / "orphan_recovery.json").is_file()
    finally:
        if proc.poll() is None:
            proc.kill()


def test_recover_orphaned_task_marks_dead_pid(tmp_path: Path) -> None:
    task_dir = _make_task_dir(tmp_path, "t_20260101_000001_bbbbbb",
                              pid=999998, manager_pid=999999)
    rows = recover_orphaned_tasks(tmp_path, kill_live=True)
    assert rows and rows[0]["action"] == "dead"
    progress = json.loads((task_dir / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "error"
    assert "未完成" in progress["error"] or "中断" in progress["error"]


def test_recover_keeps_task_owned_by_live_manager(tmp_path: Path) -> None:
    owner = _sleep_proc()
    proc = _sleep_proc()
    try:
        _make_task_dir(tmp_path, "t_20260101_000002_cccccc",
                       pid=proc.pid, manager_pid=owner.pid)
        # owner 是另一个仍存活的服务进程 → 交给它管理，不误杀/误标
        rows = recover_orphaned_tasks(tmp_path, kill_live=True)
        assert rows == []
        assert proc.poll() is None
    finally:
        for p in (proc, owner):
            if p.poll() is None:
                p.kill()

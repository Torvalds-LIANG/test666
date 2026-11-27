"""子进程生命周期保护 / Windows Job Object（供 Web 任务管理器使用）。

问题背景（2026-11-27 实测）：Web 服务用 ``subprocess.Popen`` 启动 CLI 锦标赛后，
CLI 内部再 ``multiprocessing.spawn`` 出 8~16 个 worker。如果用户直接关闭启动
``run_app.bat`` 的控制台窗口，Python 来不及执行 ``TaskManager.close()``，CLI 和
它的 worker 会**变成孤儿进程继续跑**（曾经出现 3 个锦标赛 50+ 进程占满 CPU）。

本模块提供两层保护：
1. ``JobGuard``：Windows Job Object + ``KILL_ON_JOB_CLOSE``，把任务进程放进
   "父进程句柄关闭就杀掉整棵树"的作业里；即使服务被强杀，内核也会回收子进程。
2. ``terminate_tree``：取消/关闭时按进程树终止（Windows 用 ``taskkill /T``，
   POSIX 用进程组），避免只杀掉 Popen 的壳进程而留下 worker。
3. ``is_pid_alive``：启动时判断旧任务的 PID 是否还在，配合
   ``recover_orphaned_tasks`` 清理残留。
"""
from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from typing import Any

__all__ = [
    "JobGuard",
    "create_job_guard",
    "is_pid_alive",
    "terminate_tree",
]

_LOG = logging.getLogger("lite3_arena.web.proc_guard")

_IS_WINDOWS = os.name == "nt"


# ---------------------------------------------------------------------------
# Windows Job Object
# ---------------------------------------------------------------------------
if _IS_WINDOWS:  # pragma: no cover - 平台相关
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    _PROCESS_SET_QUOTA = 0x0100
    _PROCESS_TERMINATE = 0x0001
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    class JobGuard:
        """Windows Job Object：句柄关闭时杀掉所有成员进程。"""

        def __init__(self) -> None:
            self._handle: int | None = None
            job = _kernel32.CreateJobObjectW(None, None)
            if not job:
                raise OSError(ctypes.get_last_error(), "CreateJobObjectW 失败")
            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = _kernel32.SetInformationJobObject(
                job, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info), ctypes.sizeof(info),
            )
            if not ok:
                _kernel32.CloseHandle(job)
                raise OSError(ctypes.get_last_error(), "SetInformationJobObject 失败")
            self._handle = job

        def assign(self, pid: int) -> bool:
            if not self._handle:
                return False
            access = _PROCESS_SET_QUOTA | _PROCESS_TERMINATE
            proc = _kernel32.OpenProcess(access, False, int(pid))
            if not proc:
                _LOG.warning("OpenProcess(%s) 失败（无法把任务加入 Job）", pid)
                return False
            try:
                if not _kernel32.AssignProcessToJobObject(self._handle, proc):
                    _LOG.warning("AssignProcessToJobObject(%s) 失败", pid)
                    return False
                return True
            finally:
                _kernel32.CloseHandle(proc)

        def close(self) -> None:
            handle, self._handle = self._handle, None
            if handle:
                try:
                    _kernel32.CloseHandle(handle)  # KILL_ON_JOB_CLOSE 生效
                except Exception:  # pragma: no cover
                    pass

        def __del__(self) -> None:  # pragma: no cover - 兜底
            try:
                self.close()
            except Exception:
                pass
else:  # pragma: no cover - POSIX 下用进程组，JobGuard 为空实现
    class JobGuard:
        def assign(self, pid: int) -> bool:
            return False

        def close(self) -> None:
            pass


def create_job_guard() -> JobGuard:
    """创建 JobGuard；平台不支持时返回空实现（不影响任务）。"""
    try:
        return JobGuard()
    except Exception as exc:  # pragma: no cover - 权限受限环境
        _LOG.warning("创建 Job Object 失败（任务取消/服务退出时改用进程树终止）: %s", exc)
        return JobGuard()


# ---------------------------------------------------------------------------
# 进程树终止 / 存活探测
# ---------------------------------------------------------------------------
def terminate_tree(pid: int | None, *, timeout: float = 5.0) -> None:
    """终止整个进程树（父进程 + 所有子进程；失败时静默记录）。"""
    if not pid:
        return
    pid = int(pid)
    if _IS_WINDOWS:
        try:
            result = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True, timeout=max(2.0, timeout),
            )
            if result.returncode not in (0, 128, 255):
                _LOG.warning("taskkill PID %s 返回 %s: %s", pid, result.returncode,
                             result.stderr.decode("utf-8", "replace")[:200])
        except Exception:  # pragma: no cover
            _LOG.warning("taskkill PID %s 失败", pid, exc_info=True)
        return
    # POSIX：进程组（启动时使用 start_new_session=True）
    try:
        os.killpg(os.getpgid(pid), 15)
    except Exception:
        try:
            os.kill(pid, 15)
        except Exception:
            pass
    # 给子进程一点退出时间，再强杀
    import time

    time.sleep(min(1.0, max(0.1, timeout / 5.0)))
    try:
        os.killpg(os.getpgid(pid), 9)
    except Exception:
        try:
            os.kill(pid, 9)
        except Exception:
            pass


def is_pid_alive(pid: int | None) -> bool:
    """判断 PID 是否存活（Windows 用 OpenProcess，POSIX 用 kill(0)）。"""
    if not pid:
        return False
    pid = int(pid)
    if _IS_WINDOWS:
        access = _PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED_INFORMATION
        handle = _kernel32.OpenProcess(access, False, pid)
        if not handle:
            return False
        try:
            # 已退出但句柄仍可打开时，用 GetExitCodeProcess 判断
            exit_code = wintypes.DWORD(0)
            _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == 259  # STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def spawn_creationflags() -> dict[str, Any]:
    """给 ``subprocess.Popen`` 的附加参数：POSIX 新会话，Windows 无窗口。"""
    if _IS_WINDOWS:
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {"start_new_session": True}

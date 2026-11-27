"""手动清理 Web 锦标赛/缺陷搜索的残留任务（可选工具）。

正常情况下 Web 服务启动时会自动调用 ``recover_orphaned_tasks``：
- 上一次服务异常退出后残留的 CLI 进程树会被终止；
- 陈旧 ``progress.json`` 的 ``status=running`` 会改成 ``error`` 并记录原因。

用法：
    python scripts/cleanup_orphan_tasks.py            # 扫描并清理真实 results/
    python scripts/cleanup_orphan_tasks.py --dry-run  # 只报告，不杀进程/不改文件
    python scripts/cleanup_orphan_tasks.py --no-kill  # 标记状态但保留进程（谨慎）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lite3_arena import RESULTS_DIR  # noqa: E402
from lite3_arena.web.tournaments import recover_orphaned_tasks  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="清理残留的 Web 锦标赛/缺陷搜索任务")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR),
                        help="任务目录（默认项目 results/）")
    parser.add_argument("--dry-run", action="store_true", help="只扫描，不杀进程/不改进度")
    parser.add_argument("--no-kill", action="store_true", help="只标记状态，不终止残留进程")
    args = parser.parse_args(argv)

    if args.dry_run:
        root = Path(args.results_dir)
        pending = []
        if root.is_dir():
            for out_dir in sorted(root.iterdir()):
                progress = out_dir / "progress.json"
                if not (out_dir.is_dir() and out_dir.name[:2] in ("t_", "b_")
                        and progress.is_file()):
                    continue
                try:
                    data = json.loads(progress.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if data.get("status") == "running":
                    pending.append({"task_dir": out_dir.name, "done": data.get("done"),
                                    "total": data.get("total")})
        print(json.dumps({"dry_run": True, "running_tasks": pending}, ensure_ascii=False, indent=2))
        return 0

    rows = recover_orphaned_tasks(args.results_dir, kill_live=not args.no_kill)
    print(json.dumps({"recovered": rows, "count": len(rows)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

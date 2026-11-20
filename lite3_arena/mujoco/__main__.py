"""``python -m lite3_arena.mujoco <calibrate|bench|render|view|info>``。

Lead 的 ``lite3_arena.cli`` 直接调用同名函数（``calibrate.run_calibration`` /
``calibrate.run_bench`` / ``view.main``），本入口便于独立调试。
"""

from __future__ import annotations

import sys

_HELP = """\
Lite3 MuJoCo 后端工具

  python -m lite3_arena.mujoco calibrate   标定并写 data/mujoco_calibration.json
  python -m lite3_arena.mujoco bench       双狗物理吞吐基准
  python -m lite3_arena.mujoco render      离屏渲染可行性验证（保存证据帧）
  python -m lite3_arena.mujoco view        本地交互 3D 查看器（键盘控制 A 狗）
  python -m lite3_arena.mujoco info        场景/模型摘要
"""


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "info"
    if cmd in ("-h", "--help", "help"):
        print(_HELP)
        return 0
    try:
        if cmd == "calibrate":
            from .calibrate import run_calibration

            run_calibration()
            return 0
        if cmd == "bench":
            from .calibrate import run_bench

            run_bench()
            return 0
        if cmd == "render":
            from .render import main as render_main

            return render_main(args[1:])
        if cmd == "view":
            from .view import main as view_main

            return view_main(args[1:])
        if cmd == "info":
            from .scene import model_info, require_mujoco, scene_summary

            require_mujoco()
            summary = scene_summary()
            import json

            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
        print(f"未知子命令: {cmd}")
        print(_HELP)
        return 2
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

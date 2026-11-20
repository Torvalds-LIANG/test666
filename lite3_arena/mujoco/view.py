"""本地交互 3D 查看器（P3）：``mujoco.viewer.launch_passive`` 打开双狗场景。

用法::

    python -m lite3_arena.mujoco view

键盘
----
* ``W / S``：A 狗前进 / 后退（vx）
* ``A / D``：A 狗左移 / 右移（vy）
* ``Q / E``：A 狗左转 / 右转（wz）
* ``空格``：A 狗急停（清零指令并回到四腿站立）
* ``R``：重置两只狗到默认位姿
* B 狗始终站立（零指令）。

说明：需要本机图形环境（Windows 桌面）。无显示环境时 ``launch_passive``
会抛异常，本模块会打印清晰提示（离屏渲染见 :mod:`lite3_arena.mujoco.render`，
其结论是可行的，但本项目 Web 端 v1 仍用 2D 俯视渲染）。
"""

from __future__ import annotations

import math
import sys
import time
from typing import Any

import numpy as np

try:
    import mujoco  # type: ignore

    HAVE_MUJOCO = True
    MUJOCO_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover
    mujoco = None  # type: ignore
    HAVE_MUJOCO = False
    MUJOCO_ERROR = f"{type(_exc).__name__}: {_exc}"

from ..core.types import ArenaSpec
from .controller import BaseState, TrotGaitController
from .scene import build_two_dog_model, dog_model_maps, require_mujoco

#: 键盘控制的步长（每按一次/持续按 ~0.1 s 增加的量）
_VX_STEP = 0.15
_VY_STEP = 0.1
_WZ_STEP = 0.2
_CMD_DECAY = 0.9      # 松开按键时指令衰减（每 0.02 s）
_LOOP_DT = 0.002      # 物理步长（模型 dt）

_HELP = """\
Lite3 双狗 MuJoCo 3D 查看器
  W/S: 前进/后退   A/D: 左移/右移   Q/E: 左转/右转
  空格: 急停(站立)  R: 重置         ESC: 关闭窗口
  （A 狗由 IK-trot 控制器驱动，B 狗站立）
"""


def _state_of(model: Any, data: Any, dm: Any) -> BaseState:
    adr = dm.free_qpos_addr
    quat = (
        float(data.qpos[adr + 3]),
        float(data.qpos[adr + 4]),
        float(data.qpos[adr + 5]),
        float(data.qpos[adr + 6]),
    )
    res = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, dm.body_id, res, 1)
    return BaseState(
        base_z=float(data.qpos[adr + 2]),
        quat=quat,
        vel_body=(float(res[3]), float(res[4])),
        yaw_rate=float(np.asarray(data.qvel[dm.free_dof_addr + 3:dm.free_dof_addr + 6])[2]),
        roll_rate=float(res[0]),
        pitch_rate=float(res[1]),
    )


class _KeyState:
    def __init__(self) -> None:
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0

    def on_key(self, key: int) -> None:
        code = int(key)
        if code == ord("W"):
            self.vx = min(self.vx + _VX_STEP, 0.6)
        elif code == ord("S"):
            self.vx = max(self.vx - _VX_STEP, -0.35)
        elif code == ord("A"):
            self.vy = min(self.vy + _VY_STEP, 0.18)
        elif code == ord("D"):
            self.vy = max(self.vy - _VY_STEP, -0.18)
        elif code == ord("Q"):
            self.wz = min(self.wz + _WZ_STEP, 1.0)
        elif code == ord("E"):
            self.wz = max(self.wz - _WZ_STEP, -1.0)
        elif code == 32:  # space
            self.vx = self.vy = self.wz = 0.0

    def decay(self) -> None:
        self.vx *= _CMD_DECAY
        self.vy *= _CMD_DECAY
        self.wz *= _CMD_DECAY
        if abs(self.vx) < 0.01:
            self.vx = 0.0
        if abs(self.vy) < 0.01:
            self.vy = 0.0
        if abs(self.wz) < 0.01:
            self.wz = 0.0


def main(argv: list[str] | None = None) -> int:
    """打开交互式 3D 窗口（阻塞直到窗口关闭 / Ctrl+C）。"""
    args = list(sys.argv[1:] if argv is None else argv)
    del args
    mj = require_mujoco()
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:  # pragma: no cover
        pass
    arena = ArenaSpec(
        id="view_arena_5m",
        name="查看器场地 5m",
        polygon=((-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)),
    )
    try:
        model = build_two_dog_model(arena)
        data = mj.MjData(model)
        maps = dog_model_maps(model)
        controllers = [TrotGaitController(), TrotGaitController()]
        keys = _KeyState()

        def reset() -> None:
            mj.mj_resetDataKeyframe(model, data, 0)
            mj.mj_forward(model, data)
            for ctrl in controllers:
                ctrl.reset()
            keys.vx = keys.vy = keys.wz = 0.0

        reset()
        print(_HELP)
        with mj.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mj.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = int(maps[0].body_id)
            viewer.cam.distance = 2.6
            viewer.cam.elevation = -18.0
            viewer.cam.azimuth = 135.0
            if hasattr(viewer, "key_callback"):
                def _cb(keycode: int, _scancode: int, _act: int, _mods: int) -> None:
                    if keycode == 27:  # ESC 交给 viewer
                        return
                    if keycode == ord("R"):
                        reset()
                        return
                    keys.on_key(keycode)

                viewer.key_callback = _cb
            last = time.perf_counter()
            while viewer.is_running():
                now = time.perf_counter()
                if now - last < _LOOP_DT:
                    time.sleep(0.0005)
                    continue
                last = now
                keys.decay()
                for dog, (ctrl, dm) in enumerate(zip(controllers, maps)):
                    cmd = (keys.vx, keys.vy, keys.wz) if dog == 0 else (0.0, 0.0, 0.0)
                    state = _state_of(model, data, dm)
                    q_des = ctrl.update(_LOOP_DT, cmd, state)
                    q = np.asarray(data.qpos[list(dm.joint_qpos_addr)])
                    qd = np.asarray(data.qvel[list(dm.joint_dof_addr)])
                    data.ctrl[list(dm.actuator_ids)] = ctrl.torques(q_des, q, qd)
                mj.mj_step(model, data)
                viewer.sync()
        return 0
    except Exception as exc:  # pragma: no cover - 依赖图形环境
        print(f"[ERROR] 无法打开 3D 查看器：{type(exc).__name__}: {exc}")
        print("  原因通常是当前环境没有可见图形窗口（远程/无桌面）。")
        print("  替代：离屏渲染 `python -m lite3_arena.mujoco render`（已验证可行），")
        print("        或在本机桌面直接运行 `python -m lite3_arena mujoco view`。")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

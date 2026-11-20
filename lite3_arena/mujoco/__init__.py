"""Lite3 MuJoCo 物理后端（可选模块）。

本包内所有子模块都做了 ``try: import mujoco`` 的优雅降级：
没有安装 mujoco 时，``import lite3_arena.mujoco`` 仍然成功，
只有真正构造 :class:`MuJoCoDynamics` 或调用场景/渲染函数时才会抛出清晰的
``RuntimeError``；默认 ``planar`` 后端完全不受影响。

对外主要入口
------------
* :func:`lite3_arena.mujoco.scene.build_two_dog_model` —— 双狗 + 围栏场景
* :class:`lite3_arena.mujoco.backend.MuJoCoDynamics` —— DynamicsBackend 契约实现
* :func:`lite3_arena.mujoco.calibrate.run_calibration` —— 标定，写
  ``data/mujoco_calibration.json``
* :func:`lite3_arena.mujoco.render.smoke_test` —— 离屏渲染可行性
* :func:`lite3_arena.mujoco.view.main` —— 本地交互 3D 窗口
"""

from __future__ import annotations

from .backend import MuJoCoDynamics
from .controller import (
    BaseState,
    GaitParams,
    TrotGaitController,
    leg_forward_kinematics,
    leg_inverse_kinematics,
    pd_torque,
)
from .scene import (
    ASSET_DIR,
    DOG_PREFIXES,
    HAVE_MUJOCO,
    MUJOCO_ERROR,
    SOURCE_MODEL,
    DogModelMap,
    build_scene_xml,
    build_two_dog_model,
    clear_scene_cache,
    default_arena,
    dog_model_maps,
    model_info,
    require_mujoco,
    scene_summary,
)


def available() -> bool:
    """mujoco 是否可用（Web/CLI 用来决定是否允许选择 backend=mujoco）。"""
    return bool(HAVE_MUJOCO)


__all__ = [
    "ASSET_DIR",
    "DOG_PREFIXES",
    "HAVE_MUJOCO",
    "MUJOCO_ERROR",
    "SOURCE_MODEL",
    "BaseState",
    "DogModelMap",
    "GaitParams",
    "MuJoCoDynamics",
    "TrotGaitController",
    "available",
    "build_scene_xml",
    "build_two_dog_model",
    "clear_scene_cache",
    "default_arena",
    "dog_model_maps",
    "leg_forward_kinematics",
    "leg_inverse_kinematics",
    "model_info",
    "pd_torque",
    "require_mujoco",
    "scene_summary",
]

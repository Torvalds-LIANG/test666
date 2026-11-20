"""离屏渲染可行性验证（P2）：``mujoco.GLContext`` + ``mujoco.Renderer``。

结论（Windows 11 + 本机 NVIDIA/GLFW，MuJoCo 4.0.1）：**可行**。
不需要可见窗口：先 ``mujoco.GLContext(w,h).make_current()`` 建立隐藏 GL 上下文，
再创建 ``mujoco.Renderer(model, h, w)``，``renderer.render()`` 返回 ``(h, w, 3)``
``uint8`` RGB 帧；640×480 实测 ≈400 fps（远高于 15 fps 要求）。帧可保存为
PNG/JPEG（Pillow 可选；无 Pillow 时退化为只返回数组）。

本模块只用于**可行性证据/离线截图**：Web 端 v1 仍是 2D 俯视渲染，
``backend=mujoco`` 只替换物理后端（见 docs/MuJoCo标定与3D说明.md）。

用法::

    python -m lite3_arena.mujoco render          # 冒烟测试 + 保存证据帧
    python -m lite3_arena.mujoco.render smoke_test()
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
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
from .controller import Q_NOMINAL_12
from .scene import PROJECT_ROOT, build_two_dog_model, dog_model_maps, require_mujoco

DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "mujoco_render"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480


def _make_scene(arena: ArenaSpec | None = None) -> tuple[Any, Any]:
    model = build_two_dog_model(arena)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    return model, data


def _settle(model: Any, data: Any, seconds: float = 0.6) -> None:
    """在无控制器的 keyframe 上做一次简单 PD 站立，让画面接近对局姿态。"""
    maps = dog_model_maps(model)
    q_nominal = np.asarray(Q_NOMINAL_12)
    for _ in range(int(seconds / model.opt.timestep)):
        tau = np.zeros(model.nu)
        for dog, dm in enumerate(maps):
            q = np.asarray(data.qpos[list(dm.joint_qpos_addr)])
            qd = np.asarray(data.qvel[list(dm.joint_dof_addr)])
            kp = np.array([35.0, 45.0, 60.0] * 4)
            kd = np.array([1.0, 1.5, 2.0] * 4)
            tau[list(dm.actuator_ids)] = np.clip(kp * (q_nominal - q) - kd * qd,
                                                  -np.array([24.0, 24.0, 36.0] * 4),
                                                  np.array([24.0, 24.0, 36.0] * 4))
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)


def _save_frame(frame: np.ndarray, path: Path) -> bool:
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover - Pillow 缺失
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)
    return True


def render_frame(
    model: Any,
    data: Any,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    camera: str | None = "arena_camera",
    ctx: Any = None,
) -> tuple[np.ndarray, Any]:
    """渲染一帧；返回 (RGB uint8 数组, GLContext)。调用方负责 ``close``/``free``。"""
    require_mujoco()
    owns_ctx = ctx is None
    if owns_ctx:
        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
    renderer = mujoco.Renderer(model, height, width)
    try:
        if camera is not None:
            try:
                renderer.update_scene(data, camera)
            except Exception:  # pragma: no cover - 相机名不存在时退回自由相机
                renderer.update_scene(data)
        else:
            renderer.update_scene(data)
        frame = renderer.render()
    finally:
        renderer.close()
    if owns_ctx:
        ctx.free()
        ctx = None
    return frame, ctx


def smoke_test(
    out_dir: str | Path | None = None,
    *,
    n_frames: int = 30,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    arena: ArenaSpec | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """离屏渲染冒烟：渲染若干帧、保存证据 PNG/JPEG、记录 fps 与结论。"""
    require_mujoco()
    if verbose:
        try:
            sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover
            pass
    out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "ok": False,
        "method": "mujoco.GLContext + mujoco.Renderer（隐藏 GL 上下文，无需可见窗口）",
        "width": width,
        "height": height,
        "fps": None,
        "frames": [],
        "summary_png": None,
        "report_json": None,
        "error": None,
        "mujoco_version": str(getattr(mujoco, "__version__", "unknown")),
        "note": "Web v1 仍用 2D 俯视渲染；本结论仅用于离线截图/可行性证据。",
        "fallback": "若离屏渲染不可用：本地 `python -m lite3_arena mujoco view` "
                    "用 mujoco.viewer.launch_passive 打开交互 3D 窗口。",
    }
    model = data = None
    ctx = None
    try:
        model, data = _make_scene(arena)
        _settle(model, data, 0.5)
        t0 = time.perf_counter()
        ctx = mujoco.GLContext(width, height)
        ctx.make_current()
        renderer = mujoco.Renderer(model, height, width)
        try:
            cam_name = "arena_camera"
            try:
                renderer.update_scene(data, cam_name)
            except Exception:
                renderer.update_scene(data)
            frame = renderer.render()
            t_first = time.perf_counter() - t0
            if not (isinstance(frame, np.ndarray) and frame.shape == (height, width, 3)):
                raise RuntimeError(f"渲染返回了异常帧: {getattr(frame, 'shape', None)}")
            if int(frame.max()) == 0 and int(frame.min()) == 0:
                raise RuntimeError("渲染帧全黑（GL 上下文可能不可用）")
            t1 = time.perf_counter()
            frames = []
            for _ in range(max(1, n_frames)):
                renderer.update_scene(data, cam_name)
                frames.append(renderer.render())
            dt = time.perf_counter() - t1
        finally:
            renderer.close()
        # 保存证据：首帧 PNG + 末帧 JPEG + 拼图
        first_png = out / "frame_first.png"
        last_jpg = out / "frame_last.jpg"
        saved_png = _save_frame(frames[0], first_png)
        saved_jpg = _save_frame(frames[-1], last_jpg)
        if saved_png:
            result["frames"].append(str(first_png))
        if saved_jpg:
            result["frames"].append(str(last_jpg))
        # 4 帧拼图（时间序列证据）
        try:
            from PIL import Image  # type: ignore

            picks = [frames[i * len(frames) // 4] for i in range(4)]
            grid = Image.new("RGB", (width * 2, height * 2))
            for idx, img in enumerate(picks):
                grid.paste(Image.fromarray(img), ((idx % 2) * width, (idx // 2) * height))
            grid_path = out / "frames_grid.png"
            grid.save(grid_path)
            result["summary_png"] = str(grid_path)
            result["frames"].append(str(grid_path))
        except Exception:  # pragma: no cover - Pillow 缺失
            pass
        result["first_frame_seconds"] = round(t_first, 3)
        result["render_seconds"] = round(dt, 3)
        result["fps"] = round(len(frames) / max(dt, 1e-9), 1)
        result["rgb_stats"] = {
            "shape": list(frames[0].shape),
            "dtype": str(frames[0].dtype),
            "min": int(frames[0].min()),
            "max": int(frames[0].max()),
            "mean": round(float(frames[0].mean()), 2),
        }
        result["ok"] = True
    except Exception as exc:  # pragma: no cover - 依赖 GL 环境
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if ctx is not None:
            try:
                ctx.free()
            except Exception:
                pass
    report = out / "render_report.json"
    try:
        with open(report, "w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        result["report_json"] = str(report)
    except Exception:  # pragma: no cover
        pass
    if verbose:
        if result["ok"]:
            print("[render] 离屏渲染可行 ✅")
            print(f"  方法: {result['method']}")
            print(f"  分辨率 {width}×{height}，{result['fps']} fps，"
                  f"首帧 {result['first_frame_seconds']} s")
            print(f"  证据: {result['frames']}")
        else:
            print("[render] 离屏渲染不可用 ❌")
            print(f"  错误: {result['error']}")
            print(f"  替代方案: {result['fallback']}")
        print(f"  报告: {result['report_json'] or report}")
    return result


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        res = smoke_test(verbose=True)
    except RuntimeError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    return 0 if res.get("ok") else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

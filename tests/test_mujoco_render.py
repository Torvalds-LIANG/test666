"""离屏渲染可行性测试（P2，环境相关：不可用则 skip 并给出结论）。"""

from __future__ import annotations

import json
import os

import pytest

mujoco = pytest.importorskip("mujoco")

from lite3_arena.mujoco.render import HAVE_MUJOCO, smoke_test


def test_offscreen_render_smoke(tmp_path):
    if not HAVE_MUJOCO:  # pragma: no cover
        pytest.skip("mujoco 不可用")
    result = smoke_test(tmp_path, n_frames=5, width=320, height=240,
                        verbose=False)
    report = tmp_path / "render_report.json"
    assert report.exists(), "渲染报告应写出"
    with open(report, encoding="utf-8") as fh:
        loaded = json.load(fh)
    assert loaded["method"]
    assert loaded["fallback"]
    if not result["ok"]:
        # 无 GL 环境属预期（如无 GPU 的 CI）；给出明确结论而不是失败
        pytest.skip(f"离屏渲染不可用（环境限制）: {result['error']}")
    assert result["fps"] and result["fps"] > 5.0, f"离屏渲染过慢: {result['fps']} fps"
    assert result["rgb_stats"]["shape"] == [240, 320, 3]
    assert result["rgb_stats"]["max"] > 0
    for path in result["frames"]:
        assert os.path.exists(path)
    assert result["summary_png"] and os.path.exists(result["summary_png"])

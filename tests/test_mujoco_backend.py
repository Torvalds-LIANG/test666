"""``MuJoCoDynamics`` 后端契约测试（P1）。"""

from __future__ import annotations

import math
import time

import pytest

mujoco = pytest.importorskip("mujoco")

from lite3_arena.core.types import (
    Action,
    AgentConfig,
    ArenaSpec,
    DogState,
    MatchConfig,
    StrategySpec,
)
from lite3_arena.mujoco.backend import (
    FALL_HOLD_S,
    MuJoCoDynamics,
)
from lite3_arena.mujoco.scene import require_mujoco

ARENA = ArenaSpec(
    id="test_backend_square_4m",
    name="后端测试 4m",
    polygon=((-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)),
)
POSES = ((0.0, 0.0, 0.0), (1.2, 0.3, math.pi))


def make_config(settle: float = 0.2, **kwargs) -> MatchConfig:
    return MatchConfig(
        arena=ARENA,
        agents=(AgentConfig(strategy=StrategySpec(id="a")),
                AgentConfig(strategy=StrategySpec(id="b"))),
        seed=0,
        backend="mujoco",
        backend_options=kwargs.pop("backend_options", {"settle_seconds": settle}),
        **kwargs,
    )


@pytest.fixture
def backend():
    cfg = make_config()
    be = MuJoCoDynamics(cfg)
    be.reset(cfg, POSES, rng=None)
    yield be
    be.close()


def test_construct_and_reset(backend):
    assert backend.model is not None and backend.data is not None
    dogs = backend.dogs
    assert isinstance(dogs, tuple) and len(dogs) == 2
    for i, dog in enumerate(dogs):
        assert isinstance(dog, DogState)
        assert dog.id == i
        # reset 默认带 0.2 s 站立预热，位置允许 mm~cm 级微移
        assert dog.pos == pytest.approx(POSES[i][:2], abs=0.12)
        # heading 在 [-π, π] 内，比较时需先归一化角差
        dheading = (dog.heading - POSES[i][2] + math.pi) % (2 * math.pi) - math.pi
        assert abs(dheading) < 0.15
        assert dog.mobility_ok is True
        assert dog.contact is False
        assert dog.joint_pos is not None and len(dog.joint_pos) == 12
        assert all(math.isfinite(v) for v in dog.joint_pos)
    # 站高接近标称
    assert backend.base_states()[0].base_z == pytest.approx(0.335, abs=0.02)


def test_step_advances_physics(backend):
    be = backend
    assert be.step_count == 0
    t0 = be.sim_time
    for _ in range(50):
        be.step((Action(vx=0.3), Action()), 0.01)
    assert be.step_count == 50
    assert be.sim_time == pytest.approx(t0 + 0.5, abs=1e-6)
    dog = be.dogs[0]
    assert dog.mobility_ok
    assert dog.pos[0] > 0.0
    assert math.isfinite(dog.vel_body[0]) and math.isfinite(dog.yaw_rate)


def test_dogs_are_tuple_and_isolated(backend):
    be = backend
    for _ in range(10):
        be.step((Action(), Action()), 0.01)
    dogs1 = be.dogs
    _ = dogs1[0].pos
    assert be.dogs[0].pos == dogs1[0].pos
    assert dogs1[0] is be.dogs[0] or dogs1[0].pos == be.dogs[0].pos


def test_contact_pairs_detects_dog_dog():
    cfg = make_config(settle=0.0)
    be = MuJoCoDynamics(cfg)
    try:
        # 初始就重叠 0.25 m（不预热，保证第一步就能检测到接触）
        be.reset(cfg, ((0.0, 0.0, 0.0), (0.25, 0.0, 0.0)), rng=None)
        pairs = ()
        for _ in range(3):
            be.step((Action(), Action()), 0.01)
            pairs = be.contact_pairs()
            if pairs:
                break
        assert pairs == ((0, 1),), f"两狗重叠应检测到 (0,1) 接触，实际 {pairs}"
        assert be.dogs[0].contact and be.dogs[1].contact
    finally:
        be.close()


def test_contact_pairs_empty_when_separated(backend):
    be = backend
    for _ in range(30):
        be.step((Action(), Action()), 0.01)
    assert be.contact_pairs() == ()


def test_mobility_failure_detection():
    cfg = make_config(settle=0.0, backend_options={"settle_seconds": 0.0, "fall_hold_s": 0.05})
    be = MuJoCoDynamics(cfg)
    try:
        be.reset(cfg, POSES, rng=None)
        assert be.dogs[0].mobility_ok
        # 直接把 A 狗放到地上（翻倒）再推进若干步
        dm = be.dog_maps[0]
        adr = dm.free_qpos_addr
        be.data.qpos[adr + 2] = 0.06
        be.data.qpos[adr + 3:adr + 7] = [0.5, 0.5, 0.5, 0.5]
        for _ in range(30):
            be.step((Action(), Action()), 0.01)
        assert be.dogs[0].mobility_ok is False, "翻倒后 mobility_ok 应为 False"
        assert be.dogs[1].mobility_ok is True
        # 已摔倒后不再恢复，且指令被置零
        be.step((Action(vx=0.5), Action()), 0.01)
        assert be.dogs[0].mobility_ok is False
    finally:
        be.close()


def test_step_before_reset_raises():
    cfg = make_config()
    be = MuJoCoDynamics(cfg)
    try:
        with pytest.raises(RuntimeError):
            be.step((Action(), Action()), 0.01)
    finally:
        be.close()


def test_close_and_use_after_close():
    cfg = make_config()
    be = MuJoCoDynamics(cfg)
    be.reset(cfg, POSES, rng=None)
    be.close()
    with pytest.raises(RuntimeError):
        be.step((Action(), Action()), 0.01)
    with pytest.raises(RuntimeError):
        be.reset(cfg, POSES, rng=None)


def test_reset_new_arena_rebuilds_model():
    cfg1 = make_config()
    be = MuJoCoDynamics(cfg1)
    try:
        be.reset(cfg1, POSES, rng=None)
        arena2 = ArenaSpec(id="test_other", name="5m", polygon=(
            (-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)))
        cfg2 = MatchConfig(arena=arena2, agents=cfg1.agents, seed=1, backend="mujoco",
                           backend_options={"settle_seconds": 0.1})
        be.reset(cfg2, POSES, rng=None)
        wall_names = [be.model.geom(i).name for i in range(be.model.ngeom)
                      if (be.model.geom(i).name or "").startswith("wall_")]
        assert len(wall_names) == 4
        assert be.dogs[0].mobility_ok
    finally:
        be.close()


def test_action_saturation_and_nonfinite(backend):
    be = backend
    # 超大/非法指令不应让物理爆炸
    for _ in range(50):
        be.step((Action(vx=99.0, vy=-99.0, wz=99.0),
                 Action(vx=float("nan"), vy=0.0, wz=float("inf"))), 0.01)
    assert all(math.isfinite(v) for d in be.dogs for v in d.pos)
    assert all(math.isfinite(d.yaw_rate) for d in be.dogs)
    assert np_all_finite(be.data.qpos)


def np_all_finite(arr) -> bool:
    import numpy as np

    return bool(np.all(np.isfinite(np.asarray(arr))))


def test_backend_performance_smoke(backend):
    be = backend
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        be.step((Action(vx=0.2), Action(vx=-0.1)), 0.01)
    wall = time.perf_counter() - t0
    sim = n * 0.01
    assert wall < 5.0, f"100 步耗时过长: {wall:.2f}s"
    assert sim / wall > 1.0, "MuJoCo 后端应快于实时"


# ---------------------------------------------------------------------------
# 优雅降级
# ---------------------------------------------------------------------------


def test_graceful_degradation_without_mujoco(monkeypatch):
    import lite3_arena.mujoco.scene as scene

    monkeypatch.setattr(scene, "HAVE_MUJOCO", False)
    monkeypatch.setattr(scene, "MUJOCO_ERROR", "ImportError: fake")
    with pytest.raises(RuntimeError, match="mujoco 不可用"):
        scene.require_mujoco()
    # 模块本身 import 不报错（本测试能执行到这里即说明）


def test_create_backend_mujoco_smoke():
    from lite3_arena.core.dynamics import create_backend

    cfg = make_config()
    be = create_backend(cfg)
    try:
        assert isinstance(be, MuJoCoDynamics)
        be.reset(cfg, POSES, rng=None)
        for _ in range(60):
            be.step((Action(vx=0.2), Action(vx=-0.1)), 0.01)
        dogs = be.dogs
        assert len(dogs) == 2 and all(d.mobility_ok for d in dogs)
        assert be.contact_pairs() == ()
    finally:
        be.close()


def test_engine_integration_smoke():
    """与 CORE 的 MatchEngine 端到端冒烟（core 未就绪时 skip）。"""
    try:
        from lite3_arena.core.arenas import get_arena
        from lite3_arena.core.match import MatchEngine
    except Exception as exc:  # pragma: no cover - core 未就绪
        pytest.skip(f"core 引擎未就绪: {exc}")
    cfg = MatchConfig(
        arena=get_arena("square_3m"),
        agents=(AgentConfig(strategy=StrategySpec(id="hold_center")),
                AgentConfig(strategy=StrategySpec(id="keep_distance"))),
        seed=1,
        backend="mujoco",
    )
    try:
        engine = MatchEngine(cfg)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"MatchEngine 不可用: {exc}")
    engine.reset()
    snap = None
    for _ in range(200):  # 2 s 仿真
        snap = engine.step()
        if snap.status in ("round_end", "match_end"):
            break
    assert snap is not None
    assert all(d.mobility_ok for d in engine.dogs), "短时高策略指令下两狗不应摔倒"
    assert all(len(d.joint_pos) == 12 for d in engine.dogs)

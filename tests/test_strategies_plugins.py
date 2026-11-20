"""用户插件机制测试（全部在子进程中加载，避免污染当前测试进程的策略注册表）。

覆盖：
- 真实示例插件 ``plugins/strategies/example_strategy.py`` 能被加载 + 元数据/参数/行为/确定性；
- 临时插件目录加载、重复加载保护、坏插件错误隔离、``_`` 开头文件跳过、缺失目录；
- 参数校验（未知参数报错、超界裁剪）。

为什么用子进程：``load_plugins`` 会往全局注册表注册策略；如果直接在 pytest
进程里加载示例插件，后续其它测试模块的 ``list_strategies()`` 就会多出
``example_shadow``（这不是插件 bug，而是注册表本来就是进程级的）。子进程
隔离让每个测试都从干净注册表开始。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

from lite3_arena.core.types import Action

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "plugins" / "strategies"
EXAMPLE_ID = "example_shadow"


def _run_child(code: str, timeout: int = 180) -> dict:
    """在干净进程里执行脚本，返回脚本最后一行 JSON。"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )
    assert result.returncode == 0, (
        f"子进程失败:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    lines = [line for line in result.stdout.strip().splitlines() if line.strip()]
    assert lines, f"子进程没有输出:\n{result.stderr}"
    return json.loads(lines[-1])


def _assert_finite_action(values: list[float]) -> None:
    vx, vy, wz = values
    for value in (vx, vy, wz):
        assert math.isfinite(value)
    assert -0.6 - 1e-9 <= vx <= 1.2 + 1e-9
    assert abs(vy) <= 0.5 + 1e-9
    assert abs(wz) <= 2.6 + 1e-9


# ---------------------------------------------------------------------------
# 1) 真实示例插件：干净进程里的完整检查
# ---------------------------------------------------------------------------


def test_example_plugin_in_clean_process() -> None:
    code = f"""
    import json
    from lite3_arena.core.types import (
        Observation, OpponentObservation, ArenaSpec, MatchContext, RobotProfile, StrategySpec,
    )
    from lite3_arena.strategies.base import (
        create_strategy, list_strategies, load_plugins, strategy_meta,
    )

    info = load_plugins({str(PLUGIN_DIR)!r})
    registered = [cls.id for cls in list_strategies()]
    instance = create_strategy(StrategySpec(
        id={EXAMPLE_ID!r}, params={{"standoff": 1.30, "orbit_side": "right"}}))
    arena = ArenaSpec(id="t", name="t", polygon=((-2, -2), (2, -2), (2, 2), (-2, 2)))

    def make_obs(pos=(0.0, 0.0), opponent=None):
        return Observation(t=1.0, round_index=0, round_time_left=10.0, self_id=0,
                           pos=pos, heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0,
                           opponent=opponent, arena=arena, own_score=0.0,
                           opp_score=0.0, dt=0.02)

    def make_opp(x, y, heading=None, age=0.05, visible=True):
        return OpponentObservation(pos=(x, y), vel=(0.0, 0.0), heading=heading,
                                   age=age, visible=visible)

    scenarios = [
        make_obs(),
        make_obs(pos=(1.2, 0.4)),
        make_obs(opponent=make_opp(1.0, 0.2, heading=0.5)),
        make_obs(opponent=make_opp(1.0, 0.2, heading=None, age=1.2, visible=False)),
        make_obs(pos=(1.95, 0.0), opponent=make_opp(1.2, 0.0, heading=0.0)),
        make_obs(opponent=make_opp(50.0, -50.0, heading=12.0)),
    ]
    acts = []
    for item in scenarios:
        act = instance.act(item)
        acts.append([act.vx, act.vy, act.wz])

    # 参数裁剪 + 未知参数报错
    clamped = create_strategy(StrategySpec(
        id={EXAMPLE_ID!r}, params={{"standoff": 99.0}})).params["standoff"]
    unknown_rejected = False
    try:
        create_strategy(StrategySpec(id={EXAMPLE_ID!r}, params={{"nope": 1}}))
    except ValueError:
        unknown_rejected = True

    # 确定性：同 seed+self_id 完全一致；换 self_id（A/B 两狗）随机流不同
    def record(self_id):
        strategy = create_strategy(StrategySpec(id={EXAMPLE_ID!r}))
        ctx = MatchContext(self_id=self_id, arena=arena, robot=RobotProfile(),
                           seed=42, round_index=0, control_hz=50.0)
        strategy.reset(ctx)
        seq = []
        for i in range(10):
            act = strategy.act(make_obs(opponent=make_opp(1.0 + 0.02 * i, 0.2, heading=0.3)))
            seq.append([round(act.vx, 6), round(act.vy, 6), round(act.wz, 6)])
        return seq

    det_a = record(0)
    det_b = record(0)
    det_side = record(1)
    meta = strategy_meta(type(instance))
    print(json.dumps({{
        "loaded": info["loaded"],
        "errors": info["errors"],
        "registered": {EXAMPLE_ID!r} in registered,
        "meta": meta,
        "acts": acts,
        "clamped": clamped,
        "unknown_rejected": unknown_rejected,
        "det_a": det_a,
        "det_b": det_b,
        "det_side": det_side,
    }}))
    """
    payload = _run_child(code)

    # ---- 加载 ----
    assert payload["errors"] == [], payload["errors"]
    assert EXAMPLE_ID in payload["loaded"], payload
    assert payload["registered"] is True

    # ---- 元数据（Web /api/meta 依赖） ----
    meta = payload["meta"]
    assert meta["id"] == EXAMPLE_ID
    assert meta["kind"] == "builtin"  # 非 ExternalControlStrategy
    assert any("\u4e00" <= ch <= "\u9fff" for ch in meta["name"]), meta["name"]
    assert meta["description"] and meta["tags"]
    keys = {param["key"] for param in meta["params"]}
    assert {"standoff", "speed", "orbit_side", "safe_margin"} <= keys
    json.dumps(meta, ensure_ascii=False)

    # ---- 行为：所有场景动作有限且在限幅内 ----
    for values in payload["acts"]:
        _assert_finite_action(values)
    assert payload["clamped"] == 2.5  # standoff 上限
    assert payload["unknown_rejected"] is True

    # ---- 确定性 ----
    assert payload["det_a"] == payload["det_b"], "同 seed 示例插件行为不一致"
    assert payload["det_a"] != payload["det_side"], "两只狗应使用不同随机流"


# ---------------------------------------------------------------------------
# 2) 临时插件机制：加载 / 重复加载 / 坏插件隔离 / 跳过 _ 文件 / 缺失目录
# ---------------------------------------------------------------------------

#: 被写入临时目录的插件源码（PLUGIN_ID 会在子进程里替换成随机 id）。
_TEMP_PLUGIN_SOURCE = """
from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import Strategy, register_strategy


@register_strategy
class TmpPlugin(Strategy):
    id = "PLUGIN_ID"
    name = "临时测试插件"
    description = "测试用的临时插件：输出恒定的前进速度。"
    tags = ("test", "plugin")
    params_schema = (
        ParamSpec("speed", "速度", "float", 0.30, 0.0, 1.0, 0.05),
    )

    def act(self, obs: Observation) -> Action:
        return Action(vx=self.params["speed"])
"""


def test_temp_plugin_mechanisms() -> None:
    code = f"""
    import json, os, tempfile
    from lite3_arena.core.types import ArenaSpec, Observation, StrategySpec
    from lite3_arena.strategies.base import create_strategy, list_strategies, load_plugins

    plugin_id = "tmp_plugin_" + os.urandom(4).hex()
    plugin_source = {_TEMP_PLUGIN_SOURCE!r}.replace("PLUGIN_ID", plugin_id)
    tmp = tempfile.mkdtemp(prefix="lite3plugin_")
    with open(os.path.join(tmp, plugin_id + ".py"), "w", encoding="utf-8") as fh:
        fh.write(plugin_source)

    first = load_plugins(tmp)
    registered = [cls.id for cls in list_strategies()]
    instance = create_strategy(StrategySpec(id=plugin_id))
    arena = ArenaSpec(id="t", name="t", polygon=((-2, -2), (2, -2), (2, 2), (-2, 2)))
    obs = Observation(t=1.0, round_index=0, round_time_left=10.0, self_id=0,
                      pos=(0.0, 0.0), heading=0.0, vel_body=(0.0, 0.0), yaw_rate=0.0,
                      opponent=None, arena=arena, own_score=0.0, opp_score=0.0, dt=0.02)
    act = instance.act(obs)
    second = load_plugins(tmp)

    broken_dir = tempfile.mkdtemp(prefix="lite3broken_")
    with open(os.path.join(broken_dir, "bad_plugin.py"), "w", encoding="utf-8") as fh:
        fh.write("this is not python !!!\\n")
    broken = load_plugins(broken_dir)
    strict_raised = False
    try:
        load_plugins(broken_dir, strict=True)
    except RuntimeError:
        strict_raised = True

    helper_dir = tempfile.mkdtemp(prefix="lite3helper_")
    with open(os.path.join(helper_dir, "_helpers.py"), "w", encoding="utf-8") as fh:
        fh.write("VALUE = 1\\n")
    helpers = load_plugins(helper_dir)
    missing = load_plugins(os.path.join(helper_dir, "not_here"))

    print(json.dumps({{
        "plugin_id": plugin_id,
        "first_loaded": first["loaded"],
        "first_errors": first["errors"],
        "registered": plugin_id in registered,
        "act": [act.vx, act.vy, act.wz],
        "second_loaded": second["loaded"],
        "still_registered": plugin_id in [cls.id for cls in list_strategies()],
        "broken_errors": broken["errors"],
        "strict_raised": strict_raised,
        "helpers": helpers,
        "missing": missing,
    }}))
    """
    payload = _run_child(code)

    # ---- 正常加载 ----
    assert payload["first_errors"] == [], payload["first_errors"]
    assert payload["plugin_id"] in payload["first_loaded"]
    assert payload["registered"] is True
    _assert_finite_action(payload["act"])
    assert payload["act"][0] == 0.30

    # ---- 重复加载保护：不再注册，但原注册仍有效 ----
    assert payload["plugin_id"] not in payload["second_loaded"]
    assert payload["still_registered"] is True

    # ---- 坏插件错误隔离 ----
    assert payload["broken_errors"], "坏插件应产生错误记录"
    assert payload["strict_raised"] is True

    # ---- _ 文件跳过 / 缺失目录无操作 ----
    assert payload["helpers"] == {"loaded": [], "errors": []}
    assert payload["missing"] == {"loaded": [], "errors": []}


# ---------------------------------------------------------------------------
# 3) 契约级别检查
# ---------------------------------------------------------------------------


def test_action_type_contract() -> None:
    """插件返回的 Action 字段必须是 float 且可 JSON 序列化（与内置策略一致）。"""
    act = Action(vx=0.1, vy=-0.2, wz=0.3)
    assert isinstance(act.vx, float)
    assert math.isfinite(act.vx)
    assert set(act.to_dict()) == {"vx", "vy", "wz"}

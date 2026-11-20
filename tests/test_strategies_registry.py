"""策略注册表、元数据与参数 schema 的完整性测试。

覆盖：
- 14 个内置策略 id 全部注册、name/description/tags 中文可读；
- params_schema 合法（中文 label、min/max/step、choice、默认值在范围内）；
- create_strategy 的参数校验/裁剪/未知参数报错；
- strategy_meta 可 JSON 序列化（Web /api/meta 依赖）；
- 策略源码 import 白名单合规（不得触碰引擎内部/全局随机/时间）。
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

import lite3_arena.strategies.builtins as builtins_pkg
from lite3_arena.core.types import (
    ArenaSpec,
    ParamSpec,
    StrategySpec,
)
from lite3_arena.strategies import (
    ExternalControlStrategy,
    create_strategy,
    list_strategies,
    strategy_meta,
)

#: 契约固定（docs/DESIGN.md §6）的 14 个内置策略 id。
BUILTIN_IDS = {
    "hold_center",
    "keep_distance",
    "orbit",
    "bulldoze",
    "feint_bait",
    "herd_edge",
    "edge_guard",
    "random_walk",
    "mirror",
    "tail_chase",
    "panic_evader",
    "pid_chaser",
    "fsm_bait",
    "human",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = PROJECT_ROOT / "plugins" / "strategies"

_CJK = re.compile(r"[\u4e00-\u9fff]")
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


def _has_chinese(text: str) -> bool:
    return bool(_CJK.search(str(text)))


@pytest.fixture(scope="module")
def strategies() -> dict[str, type]:
    """只取 14 个内置策略类。

    策略注册表是进程级全局的：其它测试模块（Web/集成测试）可能注册自己的
    临时策略。这里按契约固定的 BUILTIN_IDS 过滤，避免测试顺序依赖。
    """
    registry = {cls.id: cls for cls in list_strategies()}
    return {sid: cls for sid, cls in registry.items() if sid in BUILTIN_IDS}


# ---------------------------------------------------------------------------
# 注册完整性
# ---------------------------------------------------------------------------


def test_builtin_ids_registered(strategies: dict[str, type]) -> None:
    """14 个约定 id 必须全部存在（允许用户插件/测试策略追加其它 id）。"""
    missing = BUILTIN_IDS - set(strategies)
    assert not missing, f"缺少内置策略: {sorted(missing)}"
    registry_ids = {cls.id for cls in list_strategies()}
    assert BUILTIN_IDS <= registry_ids


def test_registry_sorted_by_id() -> None:
    ids = [cls.id for cls in list_strategies()]
    assert ids == sorted(ids)


def test_each_strategy_metadata(strategies: dict[str, type]) -> None:
    names: list[str] = []
    for sid, cls in strategies.items():
        assert _KEY_RE.match(cls.id), f"{sid} id 不是 snake_case"
        assert cls.name and _has_chinese(cls.name), f"{sid} name 需要中文"
        assert cls.description and _has_chinese(cls.description), f"{sid} description 需要中文"
        assert len(cls.description) >= 8, f"{sid} description 太短"
        assert isinstance(cls.tags, tuple) and cls.tags, f"{sid} 需要 tags"
        names.append(cls.name)
    # 中文显示名不应重复（UI 下拉列表里要能区分）
    assert len(set(names)) == len(names), "存在重复的策略 name"


def test_human_is_external_control(strategies: dict[str, type]) -> None:
    human_cls = strategies["human"]
    assert issubclass(human_cls, ExternalControlStrategy)
    human = create_strategy(StrategySpec(id="human"))
    assert isinstance(human, ExternalControlStrategy)
    assert callable(getattr(human, "set_external_input"))
    meta = strategy_meta(human_cls)
    assert meta["kind"] == "external"
    assert meta["name"] == "真机键盘"


# ---------------------------------------------------------------------------
# params_schema 合法性
# ---------------------------------------------------------------------------


def _iter_params(strategies: dict[str, type]):
    for sid in sorted(BUILTIN_IDS):
        cls = strategies[sid]
        for spec in cls.params_schema:
            yield sid, spec


def test_all_params_schema_legal(strategies: dict[str, type]) -> None:
    for sid, spec in _iter_params(strategies):
        assert isinstance(spec, ParamSpec), f"{sid}.{spec.key} 不是 ParamSpec"
        assert _KEY_RE.match(spec.key), f"{sid} 参数 key 非法: {spec.key!r}"
        assert spec.label and _has_chinese(spec.label), f"{sid}.{spec.key} label 需要中文"
        assert spec.description, f"{sid}.{spec.key} 缺少 description"
        assert spec.type in ("float", "int", "bool", "choice"), f"{sid}.{spec.key} type 非法"

        if spec.type in ("float", "int"):
            assert spec.min is not None and spec.max is not None, f"{sid}.{spec.key} 缺 min/max"
            assert float(spec.min) <= float(spec.max), f"{sid}.{spec.key} min>max"
            assert spec.step is not None and float(spec.step) > 0, f"{sid}.{spec.key} step 非法"
            assert spec.min <= spec.default <= spec.max, f"{sid}.{spec.key} 默认值越界"
            if spec.type == "float":
                assert isinstance(spec.default, float), f"{sid}.{spec.key} float 默认值类型"
            else:
                assert isinstance(spec.default, int) and not isinstance(spec.default, bool)
        elif spec.type == "bool":
            assert isinstance(spec.default, bool), f"{sid}.{spec.key} bool 默认值类型"
        else:  # choice
            assert spec.choices and isinstance(spec.choices, tuple), f"{sid}.{spec.key} 缺 choices"
            assert len(spec.choices) >= 2, f"{sid}.{spec.key} choices 太少"
            assert spec.default in spec.choices, f"{sid}.{spec.key} 默认值不在 choices"


def test_param_keys_unique_per_strategy(strategies: dict[str, type]) -> None:
    for sid in sorted(BUILTIN_IDS):
        keys = [s.key for s in strategies[sid].params_schema]
        assert len(keys) == len(set(keys)), f"{sid} 参数 key 重复"


def test_every_strategy_has_params(strategies: dict[str, type]) -> None:
    for sid in sorted(BUILTIN_IDS):
        assert len(strategies[sid].params_schema) >= 5, f"{sid} 参数太少，玩法不可调"


# ---------------------------------------------------------------------------
# create_strategy 行为
# ---------------------------------------------------------------------------


def test_create_with_defaults(strategies: dict[str, type]) -> None:
    for sid in sorted(BUILTIN_IDS):
        cls = strategies[sid]
        instance = create_strategy(StrategySpec(id=sid))
        assert type(instance) is cls
        expected = {spec.key: spec.default for spec in cls.params_schema}
        assert instance.params == expected, f"{sid} 默认参数不一致"


def test_create_with_explicit_params() -> None:
    instance = create_strategy(
        StrategySpec(id="keep_distance", params={"distance": 1.6, "direction": "right"})
    )
    assert instance.params["distance"] == pytest.approx(1.6)
    assert instance.params["direction"] == "right"


def test_unknown_strategy_id() -> None:
    with pytest.raises(ValueError, match="未知策略 id"):
        create_strategy(StrategySpec(id="not_a_real_strategy"))


def test_unknown_param_rejected() -> None:
    with pytest.raises(ValueError, match="不认识参数"):
        create_strategy(StrategySpec(id="orbit", params={"radius": 1.0, "nope": 1}))


def test_choice_param_validated() -> None:
    with pytest.raises(ValueError):
        create_strategy(StrategySpec(id="mirror", params={"mode": "invalid-mode"}))


def test_float_params_clamped(strategies: dict[str, type]) -> None:
    for sid in sorted(BUILTIN_IDS):
        for spec in strategies[sid].params_schema:
            if spec.type == "float":
                below = create_strategy(StrategySpec(id=sid, params={spec.key: spec.min - 100.0}))
                above = create_strategy(StrategySpec(id=sid, params={spec.key: spec.max + 100.0}))
                assert below.params[spec.key] == pytest.approx(spec.min)
                assert above.params[spec.key] == pytest.approx(spec.max)
            elif spec.type == "int":
                above = create_strategy(StrategySpec(id=sid, params={spec.key: spec.max + 100}))
                assert above.params[spec.key] == int(spec.max)


def test_int_param_rounds() -> None:
    instance = create_strategy(StrategySpec(id="fsm_bait", params={"pressure_level": 2.6}))
    assert instance.params["pressure_level"] == 3  # int(round(2.6))


def test_strategy_meta_json_serializable(strategies: dict[str, type]) -> None:
    metas = [strategy_meta(cls) for cls in list_strategies()]
    text = json.dumps(metas, ensure_ascii=False)  # Web /api/meta 必须能序列化
    assert len(text) > 1000
    by_id = {m["id"]: m for m in metas}
    for sid in BUILTIN_IDS:
        meta = by_id[sid]
        assert set(meta) >= {"id", "name", "description", "tags", "params", "kind"}
        assert len(meta["params"]) == len(strategies[sid].params_schema)
        for param in meta["params"]:
            assert set(param) >= {"key", "label", "type", "default"}


def test_repr_and_to_spec(strategies: dict[str, type]) -> None:
    instance = create_strategy(StrategySpec(id="orbit"))
    assert "orbit" in repr(instance)
    spec = instance.to_spec()
    assert spec.id == "orbit" and spec.display_name == instance.name


# ---------------------------------------------------------------------------
# 源码 import 白名单（策略不得依赖引擎内部/全局随机/时间/多线程）
# ---------------------------------------------------------------------------

_ALLOWED_EXACT = {
    "__future__",
    "math",
    "numpy",
    "typing",
    "functools",
    "lite3_arena.core.types",
    "lite3_arena.strategies.base",
    "lite3_arena.strategies.builtins._common",
}
_FORBIDDEN = {"random", "time", "os", "sys", "threading", "subprocess", "socket", "pathlib"}


def _absolute_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.append(node.module)
    return modules


def test_builtin_imports_whitelisted() -> None:
    root = Path(builtins_pkg.__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        for module in _absolute_imports(path):
            assert module in _ALLOWED_EXACT, f"{path.name} 导入了白名单外的模块 {module!r}"
            assert module.split(".")[0] not in _FORBIDDEN, f"{path.name} 导入了禁止模块 {module!r}"
            assert module != "lite3_arena.core.match", f"{path.name} 不得导入引擎内部"


def test_no_engine_internal_imports_anywhere() -> None:
    """整个 builtins 包都不允许出现 core 引擎内部模块。"""
    root = Path(builtins_pkg.__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for forbidden in ("lite3_arena.core.match", "lite3_arena.core.dynamics",
                          "lite3_arena.core.sensors", "lite3_arena.core.rules"):
            assert forbidden not in text, f"{path.name} 不得引用 {forbidden}"


def test_plugin_example_exists() -> None:
    path = PLUGIN_DIR / "example_strategy.py"
    assert path.is_file(), "缺少用户插件示例 plugins/strategies/example_strategy.py"
    assert (PLUGIN_DIR / "README.md").is_file(), "缺少插件目录 README"
    for module in _absolute_imports(path):
        assert module in _ALLOWED_EXACT, f"示例插件导入了白名单外的模块 {module!r}"
        assert module.split(".")[0] not in _FORBIDDEN

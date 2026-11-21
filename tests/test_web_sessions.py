"""实时对局会话测试（使用符合契约的假引擎，不依赖真实物理引擎）。

覆盖：会话创建/查询/state、start/pause/resume/step/reset、速度与种子、真人输入与看门狗、
SSE hello/snapshot/round_end/match_end/ping、result/replay/export、会话数量上限与过期清理、
引擎异常隔离、并发会话。

真实引擎/CLI 的端到端测试见 ``tests/test_web_integration.py``。
"""
from __future__ import annotations

import json
import math
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lite3_arena.core.types import (
    Action,
    ArenaSpec,
    DogState,
    FrameRecord,
    MatchConfig,
    MatchResult,
    ParamSpec,
    Replay,
    RobotProfile,
    RoundResult,
    RulesConfig,
    SensorProfile,
    Snapshot,
    SpawnConfig,
    make_event,
)
from lite3_arena.strategies.base import (
    ExternalControlStrategy,
    Strategy,
    create_strategy,
)
from lite3_arena.web.server import close_server, create_server
from lite3_arena.web.sessions import CoreDeps

TEST_ARENA = ArenaSpec(
    id="test_square",
    name="测试方形",
    polygon=((-1.5, -1.5), (1.5, -1.5), (1.5, 1.5), (-1.5, 1.5)),
)


# ---------------------------------------------------------------------------
# 测试用策略（在本进程注册到策略库，供假引擎实例化）
# ---------------------------------------------------------------------------


class WebTestPolicy(Strategy):
    """仅供 Web 后端测试使用的确定性策略（测试期间临时注册，结束后清理）。"""

    id = "webtest_policy"
    name = "测试策略甲"
    description = "仅供 Web 后端测试使用的确定性策略，不会出现在正常界面。"
    tags = ("test", "web")
    params_schema = (
        ParamSpec("speed", "前进速度", "float", 0.5, 0.0, 1.2, 0.1,
                  description="测试用前进速度"),
    )

    def act(self, obs: Any) -> Action:
        return Action(vx=float(self.params["speed"]), vy=0.0, wz=0.1)


class WebTestHuman(ExternalControlStrategy):
    """仅供 Web 后端测试使用的真人策略（测试期间临时注册，结束后清理）。"""

    id = "webtest_human"
    name = "测试真人乙"
    description = "仅供 Web 后端测试使用的真人策略，不会出现在正常界面。"
    tags = ("test", "web")

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        self.inputs: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.calls = 0

    def set_external_input(self, vx: float, vy: float, wz: float) -> None:
        self.inputs = (float(vx), float(vy), float(wz))
        self.calls += 1

    def act(self, obs: Any) -> Action:
        return Action(vx=self.inputs[0], vy=self.inputs[1], wz=self.inputs[2])


@pytest.fixture(scope="module", autouse=True)
def _register_web_test_strategies():
    """测试期间临时注册测试策略，模块结束后清理。

    不在 import 时注册：pytest 会在**收集阶段**导入所有测试模块，import 时注册会污染
    全局策略注册表（影响 STRAT 的 registry 测试）。
    """
    from lite3_arena.strategies import base as strategies_base

    registry = strategies_base._REGISTRY
    added: dict[str, Any] = {}
    for cls in (WebTestPolicy, WebTestHuman):
        added[cls.id] = registry.get(cls.id)
        registry[cls.id] = cls
    yield
    for sid, previous in added.items():
        if previous is None:
            registry.pop(sid, None)
        else:
            registry[sid] = previous


# ---------------------------------------------------------------------------
# 假引擎 / 假回放 / 假依赖
# ---------------------------------------------------------------------------


class FakeEngine:
    """实现 DESIGN §11.5.1 契约的极简引擎（确定性、无物理）。"""

    def __init__(self, config: MatchConfig) -> None:
        self.config = config
        self._dt = float(config.dt)
        self._round_seconds = float(config.rules.round_seconds)
        self._rounds = int(config.rules.rounds)
        self._strategies = (
            create_strategy(config.agents[0].strategy),
            create_strategy(config.agents[1].strategy),
        )
        self._finished = False
        self._result: MatchResult | None = None
        self._t = 0.0
        self._round = 0
        self._round_time = 0.0
        self._scores = [0.0, 0.0]
        self._steps = 0
        self._pos = [(-0.7, 0.0), (0.7, 0.0)]
        self._boom = bool(config.label == "boom")

    # -- 契约属性 --
    @property
    def strategies(self) -> tuple[Strategy, Strategy]:
        return self._strategies

    @property
    def dogs(self) -> tuple[DogState, DogState]:
        return tuple(self._dogs())  # type: ignore[return-value]

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def result(self) -> MatchResult | None:
        return self._result

    def snapshot(self) -> Snapshot:
        return self._make_snapshot("running")

    # -- 生命周期 --
    def reset(self) -> Snapshot:
        self._finished = False
        self._result = None
        self._t = 0.0
        self._round = 0
        self._round_time = 0.0
        self._scores = [0.0, 0.0]
        self._steps = 0
        self._pos = [(-0.7, 0.0), (0.7, 0.0)]
        return self._make_snapshot("ready")

    def step(self) -> Snapshot:
        if self._finished:
            return self._make_snapshot("match_end")
        self._steps += 1
        if self._boom and self._steps > 3:
            raise RuntimeError("测试引擎爆炸")
        self._t = round(self._t + self._dt, 10)
        self._round_time += self._dt
        self._pos[0] = (self._pos[0][0] + 0.001, self._pos[0][1])
        self._pos[1] = (self._pos[1][0] - 0.001, self._pos[1][1])
        events: list[dict[str, Any]] = []
        if self._round_time + 1e-9 >= self._round_seconds:
            ended = self._round
            self._scores[0] += 1.0
            events.append(
                make_event(
                    self._t, "round_end", [1], f"第 {ended + 1} 回合：B 出界",
                    round_index=ended, outcome="b_out", points=[1.0, 0.0],
                )
            )
            self._round += 1
            self._round_time = 0.0
            if self._round >= self._rounds:
                self._finished = True
                rounds = tuple(
                    RoundResult(
                        index=i, outcome="b_out", winner=0, points=(1.0, 0.0),
                        duration=self._round_seconds, reason="测试回合",
                    )
                    for i in range(self._rounds)
                )
                self._result = MatchResult(
                    config=self.config,
                    rounds=rounds,
                    score=(self._scores[0], self._scores[1]),
                    winner=0,
                    stats={"test": True},
                    elapsed_sim_s=self._t,
                )
                events.append(make_event(self._t, "match_end", [], "比赛结束"))
        status = "match_end" if self._finished else "running"
        return self._make_snapshot(status, events)

    def build_replay(self) -> Replay:
        if not self._finished or self._result is None:
            raise RuntimeError("对局尚未结束，无法生成回放")
        frames = []
        for i in range(5):
            frames.append(
                FrameRecord(
                    t=i * 0.1,
                    dogs=(
                        {"p": [-0.7 + i * 0.01, 0.0], "h": 0.0, "v": [0.1, 0.0],
                         "w": 0.0, "alive": True},
                        {"p": [0.7 - i * 0.01, 0.0], "h": math.pi, "v": [-0.1, 0.0],
                         "w": 0.0, "alive": True},
                    ),
                    believed=((0.0, 0.0, 0.0), (0.0, 0.0, math.pi)),
                    events=(),
                    round_index=0,
                )
            )
        return Replay(
            schema_version="lite3arena.replay.v1",
            config=self.config,
            result=self._result.to_dict(),
            frames=tuple(frames),
            fps=float(self.config.viz_hz),
            created_at="2026-01-01T00:00:00",
            replay_id="",
        )

    # -- 内部 --
    def _dogs(self) -> tuple[DogState, DogState]:
        return (
            DogState(id=0, pos=self._pos[0], heading=0.0, vel_body=(0.1, 0.0), yaw_rate=0.0),
            DogState(id=1, pos=self._pos[1], heading=math.pi, vel_body=(-0.1, 0.0),
                     yaw_rate=0.0),
        )

    def _make_snapshot(self, status: str, events: list[dict[str, Any]] | None = None) -> Snapshot:
        dogs = self._dogs()
        believed = tuple((d.pos[0], d.pos[1], d.heading) for d in dogs)
        frame = FrameRecord(
            t=self._t,
            dogs=tuple(
                {"p": list(d.pos), "h": d.heading, "v": list(d.vel_body),
                 "w": d.yaw_rate, "alive": True}
                for d in dogs
            ),
            believed=believed,
            events=tuple(events or ()),
            round_index=self._round,
        )
        return Snapshot(
            t=self._t,
            status=status,  # type: ignore[arg-type]
            round_index=self._round,
            round_time_left=max(0.0, self._round_seconds - self._round_time),
            scores=(self._scores[0], self._scores[1]),
            dogs=dogs,
            believed=believed,
            events=tuple(events or ()),
            result=self._result,
            frame=frame,
        )


class FakeReplayModule:
    """假的 ``core.replay``：把导出写进临时目录。"""

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.saved: list[Path] = []
        self.exported: list[Path] = []

    def replay_dir(self) -> Path:
        return self.dir

    def save_replay_auto(self, replay: Replay) -> Path:
        replay_id = f"fake_replay_{len(self.saved) + 1}"
        replay.replay_id = replay_id
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.dir / f"{replay_id}.json"
        path.write_text(json.dumps(replay.to_dict(), ensure_ascii=False), encoding="utf-8")
        self.saved.append(path)
        return path

    def export_replay_gif(self, replay: Replay, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"GIF89a-fake-gif")
        self.exported.append(target)
        return target

    def export_replay_html(self, replay: Replay, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("<!doctype html><html>回放</html>", encoding="utf-8")
        self.exported.append(target)
        return target


class FakeProfiles:
    def presets_meta(self) -> dict[str, Any]:
        return {
            "robots": [RobotProfile().to_dict()],
            "sensors": [SensorProfile().to_dict()],
            "rules": [RulesConfig().to_dict()],
            "spawns": [SpawnConfig().to_dict()],
        }

    def get_robot(self, value: Any) -> RobotProfile:
        if isinstance(value, dict):
            return RobotProfile.from_dict(value)
        if value in (None, "lite3_pro", "lite3_factory"):
            return RobotProfile()
        raise KeyError(value)

    def get_sensor(self, value: Any) -> SensorProfile:
        if isinstance(value, dict):
            return SensorProfile.from_dict(value)
        if value in (None, "realistic"):
            return SensorProfile()
        raise KeyError(value)

    def get_rules(self, value: Any) -> RulesConfig:
        if isinstance(value, dict):
            return RulesConfig.from_dict(value)
        if value in (None, "official_corrected"):
            return RulesConfig()
        raise KeyError(value)

    def get_spawn(self, value: Any) -> SpawnConfig:
        if isinstance(value, dict):
            return SpawnConfig.from_dict(value)
        if value in (None, "symmetric"):
            return SpawnConfig()
        raise KeyError(value)


class FakeArenas:
    def __init__(self) -> None:
        self.items = {TEST_ARENA.id: TEST_ARENA}

    def list_arenas(self) -> list[ArenaSpec]:
        return list(self.items.values())

    def get_arena(self, arena_id: str) -> ArenaSpec:
        if arena_id not in self.items:
            raise KeyError(arena_id)
        return self.items[arena_id]


def make_deps(tmp_path: Path) -> tuple[CoreDeps, FakeReplayModule]:
    replay_mod = FakeReplayModule(tmp_path / "replays")
    from lite3_arena import strategies as strategies_pkg

    deps = CoreDeps(
        arenas=FakeArenas(),
        profiles=FakeProfiles(),
        match=SimpleNamespace(make_engine=lambda config: FakeEngine(config)),
        replay=replay_mod,
        strategies=strategies_pkg,
    )
    return deps, replay_mod


# ---------------------------------------------------------------------------
# HTTP 夹具
# ---------------------------------------------------------------------------


class Client:
    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"
        self.port = port

    def request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
    ) -> tuple[int, Any, Any]:
        body = data
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + path, data=body, method=method,
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return resp.status, resp.headers, _parse(raw)
        except urllib.error.HTTPError as exc:
            raw = exc.read()
            return exc.code, exc.headers, _parse(raw)

    def get(self, path: str, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, payload: Any = None, **kwargs: Any) -> tuple[int, Any, Any]:
        return self.request("POST", path, payload=payload, **kwargs)


def _parse(raw: bytes) -> Any:
    if not raw:
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return raw.decode("utf-8", "replace")


def _wait_ready(port: int, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/health", timeout=0.5
            ) as resp:
                if resp.status == 200:
                    return
        except Exception:  # noqa: BLE001
            time.sleep(0.02)
    raise RuntimeError(f"测试服务器未在 {timeout}s 内就绪")


def start_server(tmp_path: Path, **kwargs: Any):
    deps, replay_mod = make_deps(tmp_path)
    kwargs.setdefault("deps", deps)
    kwargs.setdefault("static_dir", tmp_path / "nostatic")
    kwargs.setdefault("exports_dir", tmp_path / "exports")
    kwargs.setdefault("replays_dir", tmp_path / "replays")
    kwargs.setdefault("docs_dir", tmp_path / "docs")
    server, port = create_server(port=0, **kwargs)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _wait_ready(port)
    return server, Client(port), replay_mod, deps


@pytest.fixture()
def env(tmp_path):
    server, client, replay_mod, deps = start_server(tmp_path)
    yield client, server, replay_mod, deps
    close_server(server)


BASE_BODY: dict[str, Any] = {
    "arena": {"arena_id": "test_square"},
    "agents": [
        {"strategy": {"id": "webtest_policy", "params": {"speed": 0.6}},
         "display_name": "A"},
        {"strategy": {"id": "webtest_policy"}},
    ],
    "rules": {"rounds": 2, "round_seconds": 0.1, "inter_round_seconds": 0.0},
    "seed": 42,
    "speed": 8.0,
}


def create_session(client: Client, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    return client.post("/api/session", body or dict(BASE_BODY))


def _long_body(round_seconds: float = 30.0, rounds: int = 1) -> dict[str, Any]:
    body = dict(BASE_BODY)
    body["rules"] = {"rounds": rounds, "round_seconds": round_seconds,
                     "inter_round_seconds": 0.0}
    return body


def wait_finished(client: Client, session_id: str, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, _headers, state = client.get(f"/api/session/{session_id}/state")
        assert status == 200
        if state["finished"]:
            return state
        time.sleep(0.02)
    raise AssertionError(f"会话 {session_id} 未在 {timeout}s 内结束")


# ---------------------------------------------------------------------------
# 创建/查询会话
# ---------------------------------------------------------------------------


def test_create_session_and_query(env):
    client, _server, _replay, _deps = env
    status, _headers, data = create_session(client)
    assert status == 200
    assert set(data.keys()) == {"session_id", "config", "status"}
    assert data["status"] == "ready"
    session_id = data["session_id"]
    assert session_id.startswith("s_")
    config = data["config"]
    assert config["arena"]["id"] == "test_square"
    assert config["seed"] == 42
    assert config["agents"][0]["display_name"] == "A"

    status, _headers, info = client.get(f"/api/session/{session_id}")
    assert status == 200
    assert set(info.keys()) == {
        "session_id", "status", "speed", "config", "snapshot", "finished", "human", "result"
    }
    assert info["status"] == "ready"
    assert info["speed"] == 8.0
    assert info["finished"] is False
    assert info["human"] is False
    assert info["result"] is None
    assert info["snapshot"] is not None
    assert "dogs" in info["snapshot"]

    status, _headers, state = client.get(f"/api/session/{session_id}/state")
    assert status == 200
    assert set(state.keys()) == {"session_id", "status", "snapshot", "finished", "speed"}
    assert client.get("/api/session/nope")[0] == 404


def test_create_session_inline_arena(env):
    client, *_ = env
    body = dict(BASE_BODY)
    body["arena"] = {
        "id": "inline_test",
        "name": "内联场地",
        "polygon": [[-1, -1], [1, -1], [1, 1], [-1, 1]],
    }
    status, _headers, data = create_session(client, body)
    assert status == 200
    assert data["config"]["arena"]["id"] == "inline_test"


def test_create_session_validation(env):
    client, *_ = env
    bad_bodies = [
        {},
        {"agents": []},
        {**BASE_BODY, "agents": [BASE_BODY["agents"][0]]},
        {**BASE_BODY, "agents": [{"strategy": {"id": "no_such_strategy"}},
                                 {"strategy": {"id": "webtest_policy"}}]},
        {**BASE_BODY, "agents": [{"strategy": {"id": "webtest_policy",
                                               "params": {"unknown": 1}}},
                                 {"strategy": {"id": "webtest_policy"}}]},
        {**BASE_BODY, "arena": {"arena_id": "no_such_arena"}},
        {**BASE_BODY, "rules": {"contact_mode": "bad_mode"}},
        {**BASE_BODY, "spawn": {"mode": "bad_mode"}},
        {**BASE_BODY, "backend": "quantum"},
        {**BASE_BODY, "speed": 100},
        {**BASE_BODY, "speed": 0.01},
        {**BASE_BODY, "seed": -1},
        {**BASE_BODY, "seed": 1.5},
        {**BASE_BODY, "agents": "not-a-list"},
    ]
    for body in bad_bodies:
        status, _headers, data = client.post("/api/session", body)
        assert status == 400, f"{body} 应返回 400，实际 {status} {data}"
        assert data["error"]["code"] == "bad_request"
        assert data["error"]["message"]
    # 非 object
    status, _headers, data = client.post("/api/session", payload=None, data=b"[]")
    assert status == 400 and data["error"]["code"] == "bad_request"


def test_session_limit_distinct_server(tmp_path):
    server, client, _replay, _deps = start_server(tmp_path, max_sessions=1)
    try:
        assert create_session(client)[0] == 200
        status, _headers, data = create_session(client)
        assert status == 503
        assert data["error"]["code"] == "unavailable"
        assert "上限" in data["error"]["message"]
    finally:
        close_server(server)


# ---------------------------------------------------------------------------
# 控制动作
# ---------------------------------------------------------------------------


def test_start_pause_resume(env):
    client, *_ = env
    sid = create_session(client, _long_body())[2]["session_id"]
    assert client.post(f"/api/session/{sid}/control", {"action": "start"})[2]["status"] == "running"
    time.sleep(0.1)
    status, _headers, result = client.post(f"/api/session/{sid}/control", {"action": "pause"})
    assert status == 200
    assert result["status"] == "paused"
    _status, _headers, state1 = client.get(f"/api/session/{sid}/state")
    assert state1["status"] == "paused"
    t1 = state1["snapshot"]["t"]
    time.sleep(0.15)
    _status, _headers, state2 = client.get(f"/api/session/{sid}/state")
    t2 = state2["snapshot"]["t"]
    assert abs(t2 - t1) <= 0.03, f"暂停后仿真时间不应前进（{t1} → {t2}）"

    status, _headers, result = client.post(f"/api/session/{sid}/control", {"action": "resume"})
    assert status == 200 and result["status"] == "running"
    # 再暂停并重置
    client.post(f"/api/session/{sid}/control", {"action": "pause"})
    status, _headers, result = client.post(f"/api/session/{sid}/control", {"action": "reset"})
    assert status == 200 and result["status"] == "ready"
    _status, _headers, state = client.get(f"/api/session/{sid}/state")
    assert state["snapshot"]["t"] == 0.0


def test_step_only_when_paused(env):
    client, *_ = env
    sid = create_session(client, _long_body())[2]["session_id"]
    status, _headers, result = client.post(f"/api/session/{sid}/control", {"action": "step"})
    assert status == 200 and result["status"] == "paused"
    _status, _headers, state = client.get(f"/api/session/{sid}/state")
    t1 = state["snapshot"]["t"]
    assert t1 > 0.0
    # value=3 → 推进 3 个控制周期
    client.post(f"/api/session/{sid}/control", {"action": "step", "value": 3})
    _status, _headers, state = client.get(f"/api/session/{sid}/state")
    assert state["snapshot"]["t"] > t1
    # 运行中单步 → 409
    client.post(f"/api/session/{sid}/control", {"action": "start"})
    time.sleep(0.05)
    status, _headers, data = client.post(f"/api/session/{sid}/control", {"action": "step"})
    assert status == 409 and data["error"]["code"] == "conflict"
    client.post(f"/api/session/{sid}/control", {"action": "pause"})


def test_speed_and_seed(env):
    client, *_ = env
    sid = create_session(client)[2]["session_id"]
    status, _headers, result = client.post(
        f"/api/session/{sid}/control", {"action": "speed", "value": 2.5}
    )
    assert status == 200 and result["speed"] == 2.5
    for bad in (100, 0.1, "fast", None):
        status, _headers, data = client.post(
            f"/api/session/{sid}/control", {"action": "speed", "value": bad}
        )
        assert status == 400, f"speed={bad!r} 应 400"
        assert data["error"]["code"] == "bad_request"

    status, _headers, result = client.post(
        f"/api/session/{sid}/control", {"action": "seed", "value": 7}
    )
    assert status == 200 and result["status"] == "ready"
    _status, _headers, info = client.get(f"/api/session/{sid}")
    assert info["config"]["seed"] == 7
    for bad in (-1, "x", None):
        status, _headers, data = client.post(
            f"/api/session/{sid}/control", {"action": "seed", "value": bad}
        )
        assert status == 400

    # 未知 action
    status, _headers, data = client.post(f"/api/session/{sid}/control", {"action": "nope"})
    assert status == 400 and data["error"]["code"] == "bad_request"
    # 缺少 action
    status, _headers, data = client.post(f"/api/session/{sid}/control", {})
    assert status == 400


# ---------------------------------------------------------------------------
# 真人输入
# ---------------------------------------------------------------------------


def _human_body() -> dict[str, Any]:
    return {
        **BASE_BODY,
        "agents": [
            {"strategy": {"id": "webtest_human"}, "display_name": "真人"},
            {"strategy": {"id": "webtest_policy"}},
        ],
        "rules": {"rounds": 1, "round_seconds": 30.0, "inter_round_seconds": 0.0},
    }


def test_human_input(env):
    client, server, _replay, _deps = env
    sid = create_session(client, _human_body())[2]["session_id"]
    _status, _headers, info = client.get(f"/api/session/{sid}")
    assert info["human"] is True

    status, _headers, data = client.post(
        f"/api/session/{sid}/input", {"vx": 10.0, "vy": -10.0, "wz": 10.0}
    )
    assert status == 200 and data == {"ok": True}
    session = server.app.sessions.get(sid)
    human = session._engine.strategies[0]
    # 输入被机器人档案限幅
    assert human.inputs[0] == pytest.approx(1.2)
    assert human.inputs[1] == pytest.approx(-0.5)
    assert human.inputs[2] == pytest.approx(2.6)

    # 非法输入 → 400
    status, _headers, data = client.post(f"/api/session/{sid}/input", {"vx": "abc"})
    assert status == 400 and data["error"]["code"] == "bad_request"
    # control action=human 等价入口
    status, _headers, data = client.post(
        f"/api/session/{sid}/control", {"action": "human", "value": {"vx": 0.2, "wz": 0.0}}
    )
    assert status == 200 and data == {"ok": True}


def test_human_watchdog_zeroes_input(env):
    client, server, _replay, _deps = env
    sid = create_session(client, _human_body())[2]["session_id"]
    client.post(f"/api/session/{sid}/input", {"vx": 0.8, "vy": 0.0, "wz": 0.0})
    client.post(f"/api/session/{sid}/control", {"action": "start"})
    try:
        deadline = time.time() + 3.0
        zeroed = False
        while time.time() < deadline:
            human = server.app.sessions.get(sid)._engine.strategies[0]
            if human.inputs == (0.0, 0.0, 0.0):
                zeroed = True
                break
            time.sleep(0.05)
        assert zeroed, "真人输入断流后看门狗应回零"
    finally:
        client.post(f"/api/session/{sid}/control", {"action": "pause"})


def test_input_without_human_is_accepted(env):
    client, *_ = env
    sid = create_session(client)[2]["session_id"]
    status, _headers, data = client.post(f"/api/session/{sid}/input", {"vx": 1.0})
    assert status == 200 and data == {"ok": True}


# ---------------------------------------------------------------------------
# 结束后的 result / replay / export
# ---------------------------------------------------------------------------


def test_match_result_replay_export(env):
    client, server, replay_mod, _deps = env
    sid = create_session(client)[2]["session_id"]

    # 未结束前取 result/replay/export → 409
    for path in (f"/api/session/{sid}/result", f"/api/session/{sid}/replay"):
        status, _headers, data = client.get(path)
        assert status == 409
        assert data["error"]["code"] == "conflict"
    status, _headers, data = client.post(f"/api/session/{sid}/export", {"format": "json"})
    assert status == 409 and data["error"]["code"] == "conflict"

    client.post(f"/api/session/{sid}/control", {"action": "start"})
    state = wait_finished(client, sid)
    assert state["status"] == "match_end"

    status, _headers, result = client.get(f"/api/session/{sid}/result")
    assert status == 200
    assert result["schema_version"] == "lite3arena.match.v1"
    assert len(result["rounds"]) == 2
    assert result["score"] == [2.0, 0.0]
    assert result["winner"] == 0

    status, _headers, replay = client.get(f"/api/session/{sid}/replay")
    assert status == 200
    assert replay["schema_version"] == "lite3arena.replay.v1"
    assert len(replay["frames"]) == 5
    assert replay["replay_id"].startswith("fake_replay_")
    # 自动保存到回放目录，且 /replays/<id>.json 可下载
    assert replay_mod.saved, "对局结束后应自动保存回放"
    rid = replay["replay_id"]
    status, _headers, data = client.get(f"/replays/{rid}.json")
    assert status == 200
    assert data["replay_id"] == rid
    # 省略 .json 也可
    assert client.get(f"/replays/{rid}")[0] == 200

    # json / gif / html 导出
    for fmt, content_type in (("json", "application/json"), ("gif", "image/gif"),
                              ("html", "text/html")):
        status, _headers, data = client.post(f"/api/session/{sid}/export", {"format": fmt})
        assert status == 200, f"{fmt} 导出失败: {data}"
        assert data["ok"] is True
        assert data["url"].startswith("/exports/")
        assert Path(data["path"]).is_file()
        with urllib.request.urlopen(client.base + data["url"], timeout=20) as resp:
            blob = resp.read()
            headers = resp.headers
        assert content_type in headers.get("Content-Type", "")
        assert len(blob) > 0

    # 导出格式非法
    status, _headers, data = client.post(f"/api/session/{sid}/export", {"format": "pdf"})
    assert status == 400 and data["error"]["code"] == "bad_request"

    # match_end 之后 reset 回到 ready
    status, _headers, result = client.post(f"/api/session/{sid}/control", {"action": "reset"})
    assert status == 200 and result["status"] == "ready"


def test_engine_error_isolated(tmp_path):
    server, client, _replay, _deps = start_server(tmp_path)
    try:
        body = dict(BASE_BODY)
        body["label"] = "boom"
        body["rules"] = {"rounds": 5, "round_seconds": 10.0}
        sid = client.post("/api/session", body)[2]["session_id"]
        client.post(f"/api/session/{sid}/control", {"action": "start"})
        deadline = time.time() + 5.0
        status_info = None
        while time.time() < deadline:
            _status, _headers, info = client.get(f"/api/session/{sid}")
            if info["status"] == "error":
                status_info = info
                break
            time.sleep(0.02)
        assert status_info is not None, "引擎异常应把会话状态置为 error"
        assert status_info["finished"] is True
        status, _headers, data = client.get(f"/api/session/{sid}/result")
        assert status == 409
        assert data["error"]["code"] == "conflict"
        status, _headers, data = client.post(f"/api/session/{sid}/control",
                                             {"action": "start"})
        assert status == 409
        # reset 后可恢复
        status, _headers, data = client.post(f"/api/session/{sid}/control",
                                             {"action": "reset"})
        assert status == 200 and data["status"] == "ready"
    finally:
        close_server(server)


# ---------------------------------------------------------------------------
# SSE
# ---------------------------------------------------------------------------


def _collect_sse(client: Client, path: str, stop_events: set[str],
                 timeout: float = 15.0) -> list[tuple[str, str]]:
    events: list[tuple[str, str]] = []
    url = client.base + path
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        event = None
        while True:
            line = resp.readline()
            if not line:
                break
            text = line.decode("utf-8").rstrip("\r\n")
            if text.startswith("event: "):
                event = text[len("event: "):]
            elif text.startswith("data: "):
                events.append((event or "", text[len("data: "):]))
                if event in stop_events:
                    break
    return events


def test_sse_stream_events(env):
    client, *_ = env
    body = dict(BASE_BODY)
    body["rules"] = {"rounds": 2, "round_seconds": 1.0, "inter_round_seconds": 0.0}
    body["speed"] = 4.0
    sid = create_session(client, body)[2]["session_id"]

    events: list[tuple[str, str]] = []
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            events.extend(_collect_sse(
                client, f"/api/session/{sid}/stream", {"match_end"}, timeout=20.0
            ))
        except BaseException as exc:  # noqa: BLE001 - 线程内异常收集
            errors.append(exc)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    time.sleep(0.15)  # 等 hello / 初始 snapshot
    client.post(f"/api/session/{sid}/control", {"action": "start"})
    thread.join(timeout=20)
    assert not errors, f"SSE 读取异常: {errors}"

    names = [name for name, _ in events]
    assert "hello" in names
    assert "snapshot" in names
    assert "round_end" in names
    assert "match_end" in names
    assert names.count("snapshot") >= 5

    hello = json.loads(next(data for name, data in events if name == "hello"))
    assert set(hello.keys()) == {"session_id", "config"}
    assert hello["session_id"] == sid

    snapshots = [json.loads(data) for name, data in events if name == "snapshot"]
    last = snapshots[-1]
    for key in ("t", "status", "round_index", "round_time_left", "scores", "dogs",
                "believed", "events"):
        assert key in last
    assert isinstance(last["dogs"], list) and len(last["dogs"]) == 2

    round_end = json.loads(next(data for name, data in events if name == "round_end"))
    assert set(round_end.keys()) >= {"round_index", "outcome", "points", "reason"}
    match_end = json.loads(next(data for name, data in events if name == "match_end"))
    assert "result" in match_end and match_end["result"]["schema_version"]


def test_sse_heartbeat_ping(env, monkeypatch):
    import lite3_arena.web.server as server_module

    monkeypatch.setattr(server_module, "HEARTBEAT_S", 0.2)
    client, *_ = env
    sid = create_session(client)[2]["session_id"]  # 保持 ready，不产生 snapshot 广播

    events: list[tuple[str, str]] = []
    errors: list[BaseException] = []

    def reader() -> None:
        try:
            events.extend(_collect_sse(
                client, f"/api/session/{sid}/stream", {"ping"}, timeout=10.0
            ))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(timeout=10)
    assert not errors, f"SSE 读取异常: {errors}"
    names = [name for name, _ in events]
    assert "hello" in names
    assert "ping" in names
    assert json.loads(next(data for name, data in events if name == "ping")) == {}


# ---------------------------------------------------------------------------
# 并发 / 过期清理
# ---------------------------------------------------------------------------


def test_two_sessions_concurrently(env):
    client, *_ = env
    sid_a = create_session(client)[2]["session_id"]
    sid_b = create_session(client)[2]["session_id"]
    assert sid_a != sid_b
    assert client.post(f"/api/session/{sid_a}/control", {"action": "start"})[0] == 200
    assert client.post(f"/api/session/{sid_b}/control", {"action": "start"})[0] == 200
    state_a = wait_finished(client, sid_a, timeout=10)
    state_b = wait_finished(client, sid_b, timeout=10)
    assert state_a["status"] == state_b["status"] == "match_end"
    assert client.get(f"/api/session/{sid_a}/result")[0] == 200
    assert client.get(f"/api/session/{sid_b}/result")[0] == 200


def test_finished_session_expiry(tmp_path):
    server, client, _replay, _deps = start_server(tmp_path, finished_ttl=0.05)
    try:
        sid = create_session(client)[2]["session_id"]
        client.post(f"/api/session/{sid}/control", {"action": "start"})
        wait_finished(client, sid)
        time.sleep(0.12)
        removed = server.app.sessions.sweep_now()
        assert removed == 1
        status, _headers, data = client.get(f"/api/session/{sid}")
        assert status == 404 and data["error"]["code"] == "not_found"
    finally:
        close_server(server)


def test_session_removal_stops_thread(tmp_path):
    server, client, _replay, _deps = start_server(tmp_path)
    try:
        sid = create_session(client)[2]["session_id"]
        client.post(f"/api/session/{sid}/control", {"action": "start"})
        time.sleep(0.05)
        session = server.app.sessions.get(sid)
        assert server.app.sessions.remove(sid) is True
        with pytest.raises(KeyError):
            server.app.sessions.get(sid)
        assert session._thread is not None
        session._thread.join(timeout=3.0)
        assert not session._thread.is_alive()
    finally:
        close_server(server)


def test_two_sse_clients_do_not_block(env):
    """2 个 SSE 客户端同时 30Hz 拉流时，普通 API 仍应快速响应（慢客户端丢帧不阻塞）。"""
    client, server = env[0], env[1]
    sid = create_session(client, _long_body(round_seconds=60.0))[2]["session_id"]

    stop = threading.Event()
    counts = [0, 0]
    errors: list[BaseException] = []

    def reader(index: int) -> None:
        try:
            url = client.base + f"/api/session/{sid}/stream"
            with urllib.request.urlopen(url, timeout=20) as resp:
                event = None
                while not stop.is_set():
                    line = resp.readline()
                    if not line:
                        break
                    text = line.decode("utf-8").rstrip("\r\n")
                    if text.startswith("event: "):
                        event = text[len("event: "):]
                    elif text.startswith("data: ") and event == "snapshot":
                        counts[index] += 1
        except BaseException as exc:  # noqa: BLE001 - 关闭连接会触发，忽略
            if not stop.is_set():
                errors.append(exc)

    threads = [threading.Thread(target=reader, args=(i,), daemon=True) for i in range(2)]
    for thread in threads:
        thread.start()
    time.sleep(0.2)
    client.post(f"/api/session/{sid}/control", {"action": "start"})
    time.sleep(0.8)
    # 普通请求延迟（流式连接保持中）
    t0 = time.perf_counter()
    status, _headers, _meta = client.get("/api/meta")
    latency = time.perf_counter() - t0
    client.post(f"/api/session/{sid}/control", {"action": "pause"})
    stop.set()
    close_server(server)
    for thread in threads:
        thread.join(timeout=5.0)
    assert status == 200
    assert latency < 1.0, f"/api/meta 在 2 路 SSE 下延迟过高: {latency:.2f}s"
    assert not errors, f"SSE 读取异常: {errors}"
    assert counts[0] >= 10 and counts[1] >= 10, f"两路 SSE 快照数不足: {counts}"


def test_graceful_shutdown_with_running_session_and_sse(tmp_path):
    server, client, _replay, _deps = start_server(tmp_path)
    sid = create_session(client, _long_body(round_seconds=60.0))[2]["session_id"]
    opened = threading.Event()

    def reader() -> None:
        try:
            with urllib.request.urlopen(
                client.base + f"/api/session/{sid}/stream", timeout=20
            ) as resp:
                opened.set()
                while resp.readline():
                    pass
        except BaseException:  # noqa: BLE001 - 连接被服务端关闭属预期
            pass

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    assert opened.wait(5.0), "SSE 连接未建立"
    client.post(f"/api/session/{sid}/control", {"action": "start"})
    time.sleep(0.1)
    t0 = time.perf_counter()
    close_server(server)  # 应优雅停止线程/关闭 SSE/清理会话
    duration = time.perf_counter() - t0
    thread.join(timeout=5.0)
    assert duration < 5.0, f"close_server 耗时过长: {duration:.2f}s"
    assert not thread.is_alive(), "SSE 客户端线程未被服务端关闭"
    assert len(server.app.sessions) == 0

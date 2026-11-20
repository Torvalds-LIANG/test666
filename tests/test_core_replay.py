"""CORE 回放模块测试：JSON 存取/自动命名/自包含 HTML/Pillow GIF/录制器。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from lite3_arena.core import replay as replay_lib
from lite3_arena.core.match import MatchEngine
from lite3_arena.core.types import SCHEMA_REPLAY, Replay
from test_core_support import fast_rules, make_config, patch_dummy_strategies


@pytest.fixture(autouse=True)
def _isolated_strategy_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """用 monkeypatch 注入 Dummy 策略工厂，避免污染全局策略注册表。"""
    patch_dummy_strategies(monkeypatch)


@pytest.fixture()
def replay_data(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """跑一场短对局并返回 (replay, engine)；回放目录隔离到 tmp_path。"""
    monkeypatch.setattr(replay_lib, "RESULTS_DIR", tmp_path)
    config = make_config(rules=fast_rules(rounds=2, round_seconds=0.5,
                                          inter_round_seconds=0.1),
                         a="coretest_chase", b="coretest_stand", viz_hz=30.0)
    engine = MatchEngine(config)
    engine.run()
    return engine.build_replay(), engine


class TestReplayJson:
    def test_schema_and_fps(self, replay_data) -> None:
        replay, engine = replay_data
        assert replay.schema_version == SCHEMA_REPLAY == "lite3arena.replay.v1"
        assert replay.fps == pytest.approx(30.0)
        assert replay.frames
        assert replay.result["score"] == pytest.approx(list(engine.result.score))

    def test_save_load_roundtrip(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.save_replay(replay, tmp_path / "r.json")
        assert path.exists()
        loaded = replay_lib.load_replay(path)
        assert loaded.schema_version == replay.schema_version
        assert loaded.config.to_dict() == replay.config.to_dict()
        assert loaded.result == replay.result
        assert len(loaded.frames) == len(replay.frames)
        assert loaded.frames[0].t == pytest.approx(replay.frames[0].t)
        for first, second in zip(loaded.frames, replay.frames):
            assert first.dogs[0]["p"] == pytest.approx(second.dogs[0]["p"])
            assert first.events == second.events

    def test_save_adds_json_suffix(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.save_replay(replay, tmp_path / "no_suffix")
        assert path.suffix == ".json"
        assert path.exists()

    def test_gzip_roundtrip(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.save_replay(replay, tmp_path / "r.json.gz")
        assert path.exists()
        loaded = replay_lib.load_replay(path)
        assert len(loaded.frames) == len(replay.frames)

    def test_save_auto(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.save_replay_auto(replay)
        assert path.exists()
        assert path.parent == tmp_path / "replays"
        assert re.match(r"\d{8}_\d{6}_\d{6}_seed\d+\.json$", path.name)
        loaded = replay_lib.load_replay(path)
        assert loaded.replay_id
        assert loaded.created_at

    def test_replay_dir(self, replay_data, tmp_path: Path) -> None:
        directory = replay_lib.replay_dir()
        assert directory == tmp_path / "replays"
        assert directory.exists()
        assert directory.is_dir()

    def test_load_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            replay_lib.load_replay(tmp_path / "nope.json")


class TestReplayHtml:
    def test_self_contained(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.export_replay_html(replay, tmp_path / "replay")
        assert path.suffix == ".html"
        assert path.exists()
        text = path.read_text(encoding="utf-8")
        # 自包含：不引用任何外部资源
        assert "http://" not in text
        assert "https://" not in text
        assert "<canvas" in text
        assert "Lite3" in text
        # 帧数据内嵌
        assert '"frames":' in text
        assert f'"seed":{replay.config.seed}' in text
        assert len(text) > 5000

    def test_html_has_playback_controls(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.export_replay_html(replay, tmp_path / "replay.html")
        text = path.read_text(encoding="utf-8")
        for token in ("requestAnimationFrame", "scrub", "speed", "round-badge",
                      "toggle-believed", "事件流"):
            assert token in text, token

    def test_html_escapes_script_close(self, replay_data, tmp_path: Path) -> None:
        """帧数据若包含 </script> 必须转义，避免 HTML 提前闭合。"""
        replay, _ = replay_data
        path = replay_lib.export_replay_html(replay, tmp_path / "replay.html")
        text = path.read_text(encoding="utf-8")
        script_start = text.index("<script>")
        script_end = text.rindex("</script>")
        body = text[script_start:script_end]
        assert "</script>" not in body


class TestReplayGif:
    def test_gif_export(self, replay_data, tmp_path: Path) -> None:
        from PIL import Image

        replay, _ = replay_data
        path = replay_lib.export_replay_gif(replay, tmp_path / "r")
        assert path.suffix == ".gif"
        assert path.exists() and path.stat().st_size > 1000
        image = Image.open(path)
        try:
            assert image.size == (1280, 900)
            assert getattr(image, "n_frames", 1) >= 2
            # 第一帧时长 >0
            assert image.info.get("duration", 0) > 0
        finally:
            image.close()

    def test_gif_custom_size_and_fps(self, replay_data, tmp_path: Path) -> None:
        from PIL import Image

        replay, _ = replay_data
        path_low = replay_lib.export_replay_gif(replay, tmp_path / "low.gif",
                                                width=640, height=480, fps=10)
        image_low = Image.open(path_low)
        try:
            assert image_low.size == (640, 480)
            low_frames = getattr(image_low, "n_frames", 1)
        finally:
            image_low.close()
        path_high = replay_lib.export_replay_gif(replay, tmp_path / "high.gif",
                                                 width=640, height=480, fps=30)
        image_high = Image.open(path_high)
        try:
            high_frames = getattr(image_high, "n_frames", 1)
        finally:
            image_high.close()
        # fps=10 应比 fps=30 抽帧更少（时间轴一致但更稀疏）
        assert low_frames <= high_frames

    def test_empty_frames_raises(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        empty = Replay(schema_version=SCHEMA_REPLAY, config=replay.config,
                       result=replay.result, frames=(), fps=replay.fps)
        with pytest.raises(ValueError):
            replay_lib.export_replay_gif(empty, tmp_path / "empty.gif")

    def test_frame_selection_keeps_last(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        selected, durations = replay_lib._select_gif_frames(
            list(replay.frames), replay.fps, 10, max_frames=5)
        assert selected[-1] is replay.frames[-1]
        assert len(durations) == len(selected)
        assert all(d >= 20 for d in durations)


class TestReplayRecorder:
    def test_recorder(self, replay_data, tmp_path: Path) -> None:
        replay, engine = replay_data
        recorder = replay_lib.ReplayRecorder(engine.config)
        for frame in replay.frames:
            recorder.add_frame(frame)
        assert len(recorder.frames) == len(replay.frames)
        built = recorder.build_replay(engine.result, replay_id="test_id")
        assert built.schema_version == SCHEMA_REPLAY
        assert built.replay_id == "test_id"
        assert built.result == replay.result
        assert len(built.frames) == len(replay.frames)
        recorder.clear()
        assert recorder.frames == ()

    def test_recorder_accepts_result_dict(self, replay_data) -> None:
        replay, engine = replay_data
        recorder = replay_lib.ReplayRecorder(engine.config)
        built = recorder.build_replay(engine.result.to_dict())
        assert built.frames == ()
        assert built.result["score"] == pytest.approx(list(engine.result.score))


class TestPlaybackFidelity:
    def test_frames_time_monotonic(self, replay_data) -> None:
        replay, _ = replay_data
        times = [f.t for f in replay.frames]
        assert times == sorted(times)
        assert len(set(times)) == len(times)

    def test_running_frame_count_matches_fps(self, replay_data) -> None:
        replay, _ = replay_data
        running = sum(r["duration"] for r in replay.result["rounds"])
        assert len(replay.frames) / running == pytest.approx(replay.fps, rel=0.08)

    def test_json_payload_size_reasonable(self, replay_data, tmp_path: Path) -> None:
        replay, _ = replay_data
        path = replay_lib.save_replay(replay, tmp_path / "r.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema_version"] == SCHEMA_REPLAY
        assert isinstance(data["frames"], list)
        assert data["config"]["seed"] == replay.config.seed
        assert path.stat().st_size < 20 * 1024 * 1024  # 远小于 20MB

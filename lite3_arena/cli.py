"""lite3_arena 命令行入口。

用法::

    python -m lite3_arena app        [--host 127.0.0.1] [--port 8765] [--no-browser]
    python -m lite3_arena match      --a <id[:k=v,...]> --b <id[:k=v,...]> [--arena square_3m] ...
    python -m lite3_arena tournament --config <yaml|json> [--out <dir>] ...
    python -m lite3_arena training   --config <yaml|json> [--out <dir>] ...
    python -m lite3_arena bugfind    --victim <id> [--opponents a,b] ...
    python -m lite3_arena replay     <replay.json> [--gif out.gif] [--html out.html]
    python -m lite3_arena report     <tournament_result.json> [--out <dir>]
    python -m lite3_arena list       [strategies|arenas|presets|all]
    python -m lite3_arena selftest   [--quick]
    python -m lite3_arena bench      [--matches 8]
    python -m lite3_arena mujoco     calibrate|view|bench|render
    python -m lite3_arena doctor      # 环境自检

所有子命令都支持 ``--verbose``；退出码：0 成功、1 用户错误、2 环境错误。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

from lite3_arena import PROJECT_ROOT, RESULTS_DIR, __version__

# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


class CliError(Exception):
    """带退出码的用户/环境错误。"""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def _print(msg: str = "") -> None:
    try:
        print(msg)
    except UnicodeEncodeError:  # pragma: no cover - 极端终端环境
        print(msg.encode("utf-8", "replace").decode("utf-8", "replace"))


def _ensure_utf8_stdout() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        try:  # pragma: no cover - 取决于终端
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _default_out_dir(kind: str) -> Path:
    d = RESULTS_DIR / kind / _timestamp()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _parse_value(text: str) -> Any:
    """把 ``k=v`` 里的 v 转成 JSON 标量（失败则保留字符串）。"""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return json.loads(text)
    except Exception:
        return text


def parse_strategy_arg(text: str) -> Any:
    """解析 ``策略id[:k=v,k2=v2]`` → StrategySpec。"""
    from lite3_arena.core.types import StrategySpec

    text = text.strip()
    if not text:
        raise CliError("策略参数为空")
    if ":" in text:
        sid, rest = text.split(":", 1)
        params: dict[str, Any] = {}
        for piece in rest.split(","):
            piece = piece.strip()
            if not piece:
                continue
            if "=" not in piece:
                raise CliError(f"策略参数格式错误: {piece!r}（应为 key=value）")
            k, v = piece.split("=", 1)
            params[k.strip()] = _parse_value(v)
        return StrategySpec(id=sid.strip(), params=params)
    return StrategySpec(id=text, params={})


def _strategy_display(spec: Any) -> str:
    name = getattr(spec, "display_name", "") or spec.id
    if spec.params:
        p = ",".join(f"{k}={v}" for k, v in spec.params.items())
        return f"{name}({p})"
    return name


def _outcome_text(outcome: str, names: Sequence[str]) -> str:
    table = {
        "a_out": f"{names[0]} 出界，{names[1]} 得分",
        "b_out": f"{names[1]} 出界，{names[0]} 得分",
        "both_out": "双方同时出界（都不得分）",
        "collision": "发生碰撞（双方都不得分）",
        "a_fell": f"{names[0]} 摔倒/移动失效",
        "b_fell": f"{names[1]} 摔倒/移动失效",
        "timeout_draw": "超时（平局，都不得分）",
        "timeout_judge_a": f"超时，判 {names[0]} 胜",
        "timeout_judge_b": f"超时，判 {names[1]} 胜",
    }
    return table.get(outcome, outcome)


def _print_match_result(result: Any, names: Sequence[str]) -> None:
    _print("=" * 62)
    _print("  对局结果")
    _print("=" * 62)
    for r in result.rounds:
        _print(f"  第 {r.index + 1} 回合: {_outcome_text(r.outcome, names)}"
               f"  用时 {r.duration:.1f}s  得分 {r.points[0]:g}:{r.points[1]:g}")
        if r.reason:
            _print(f"      · {r.reason}")
    score = result.score
    _print("-" * 62)
    _print(f"  总比分: {names[0]} {score[0]:g} : {score[1]:g} {names[1]}")
    if result.winner is None:
        _print("  结果: 平局")
    else:
        _print(f"  胜者: {names[result.winner]}")
    _print(f"  仿真时长: {result.elapsed_sim_s:.1f}s")
    if result.replay_id:
        _print(f"  回放 ID: {result.replay_id}")
    _print("=" * 62)


# ---------------------------------------------------------------------------
# 配置构造
# ---------------------------------------------------------------------------


def build_match_config(args: argparse.Namespace) -> Any:
    """把 match 子命令参数组装成 MatchConfig。"""
    from lite3_arena.core import arenas, profiles
    from lite3_arena.core.types import AgentConfig, MatchConfig

    try:
        arena = arenas.get_arena(args.arena)
    except KeyError:
        avail = ", ".join(a.id for a in arenas.list_arenas())
        raise CliError(f"未知场地 {args.arena!r}；可用：{avail}")
    try:
        rules = profiles.get_rules(args.rules)
    except (KeyError, ValueError) as exc:
        raise CliError(f"规则配置无效 {args.rules!r}: {exc}")
    if args.rounds is not None or getattr(args, "round_seconds", None) is not None:
        rules = profiles.get_rules(rules)  # 复制一份，避免污染预设
        if args.rounds is not None:
            rules.rounds = max(1, int(args.rounds))
        if getattr(args, "round_seconds", None) is not None:
            rules.round_seconds = max(1.0, float(args.round_seconds))
        # 单回合变长后，总时长上限也要相应放宽，否则会在跑到 max_match_seconds 时提前结束
        rules.max_match_seconds = max(
            float(rules.max_match_seconds or 0.0),
            rules.rounds * (rules.round_seconds + float(rules.inter_round_seconds or 0.0)) + 10.0,
        )
    try:
        spawn = profiles.get_spawn(args.spawn)
    except (KeyError, ValueError) as exc:
        raise CliError(f"出生点配置无效 {args.spawn!r}: {exc}")
    try:
        robot = profiles.get_robot(args.robot)
        sensor_a = profiles.get_sensor(args.sensor_a or args.sensor)
        sensor_b = profiles.get_sensor(args.sensor_b or args.sensor)
    except (KeyError, ValueError) as exc:
        raise CliError(f"机器人/感知档案无效: {exc}")

    spec_a = parse_strategy_arg(args.a)
    spec_b = parse_strategy_arg(args.b)
    agents = (
        AgentConfig(strategy=spec_a, robot=robot, sensor=sensor_a, display_name=spec_a.id),
        AgentConfig(strategy=spec_b, robot=robot, sensor=sensor_b, display_name=spec_b.id),
    )
    # 回合变长时，引擎的 max_sim_seconds（默认 300s）也要同步放大，
    # 否则会在安全上限处提前结束整场（例如 5 回合 × 150 s = 750 s）。
    sim_limit = max(
        300.0,
        float(rules.max_match_seconds or 0.0) + 10.0,
        rules.rounds * (rules.round_seconds + float(rules.inter_round_seconds or 0.0)) + 10.0,
    )
    return MatchConfig(
        arena=arena, agents=agents, rules=rules, spawn=spawn, seed=int(args.seed),
        backend=args.backend, record=not args.no_record,
        max_sim_seconds=sim_limit, label=f"{spec_a.id}_vs_{spec_b.id}",
    )


# ---------------------------------------------------------------------------
# 子命令实现
# ---------------------------------------------------------------------------


def cmd_app(args: argparse.Namespace) -> int:
    try:
        from lite3_arena.web.server import serve
    except Exception as exc:  # pragma: no cover - 依赖 Web 层
        raise CliError(f"无法加载 Web 服务模块（lite3_arena.web.server）: {exc}", code=2)
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    from lite3_arena.core.match import make_engine
    from lite3_arena.core.replay import export_replay_gif, export_replay_html, save_replay_auto

    config = build_match_config(args)
    names = [config.agents[0].display_name, config.agents[1].display_name]
    t0 = time.perf_counter()
    engine = make_engine(config)
    result = engine.run()
    elapsed = time.perf_counter() - t0
    _print_match_result(result, names)
    _print(f"  实际耗时: {elapsed:.2f}s（{result.elapsed_sim_s / max(elapsed, 1e-9):.1f}x 实时）")

    out_dir = Path(args.out) if args.out else _default_out_dir("matches")
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = _write_json(out_dir / "match_result.json", result.to_dict())
    _print(f"  结果 JSON: {result_path}")
    if config.record:
        replay = engine.build_replay()
        # 保证 replay_id 与文件名一致
        replay_path = save_replay_auto(replay)
        _print(f"  回放: {replay_path}")
        if args.gif:
            gif_path = export_replay_gif(replay, Path(args.gif))
            _print(f"  GIF: {gif_path}")
        if args.html:
            html_path = export_replay_html(replay, Path(args.html))
            _print(f"  回放 HTML: {html_path}")
    if args.json:
        _print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _progress_writer(path: str | None):
    def _cb(done: int, total: int) -> None:
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(
                {"done": int(done), "total": int(total), "status": "running", "error": None},
                ensure_ascii=False), encoding="utf-8")
        except Exception:  # pragma: no cover - 进度文件写失败不影响主流程
            pass
    return _cb


def cmd_tournament(args: argparse.Namespace) -> int:
    from lite3_arena.analysis import tournament as T
    from lite3_arena.analysis.report import write_report

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise CliError(f"配置文件不存在: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise CliError("配置文件顶层必须是 object")
    if args.seeds is not None:
        data["seeds_per_pair"] = int(args.seeds)
    if args.workers is not None:
        data["max_workers"] = int(args.workers)
    if args.save_replays:
        data["save_replays"] = True
    out_dir = Path(args.out) if args.out else _default_out_dir("tournaments")
    out_dir.mkdir(parents=True, exist_ok=True)
    data["out_dir"] = str(out_dir)

    cfg = T.tournament_config_from_dict(data)
    progress = _progress_writer(args.progress_file)
    _print(f"锦标赛开始：输出目录 {out_dir}")
    result = T.run_tournament(cfg, progress=progress)
    result_path = _write_json(out_dir / "result.json", result.to_dict())
    report_path = write_report(result, out_dir)
    if args.progress_file:
        Path(args.progress_file).write_text(json.dumps(
            {"done": len(result.matches), "total": len(result.matches),
             "status": "done", "error": None}), encoding="utf-8")
    _print(f"完成：{len(result.matches)} 场，用时 {result.elapsed_s:.1f}s")
    _print(f"结果: {result_path}")
    _print(f"报告: {report_path}")
    _print("Elo 排名：")
    for name, info in sorted(result.ratings.items(), key=lambda kv: -kv[1].get("elo", 0)):
        _print(f"  {info.get('display_name', name):24s} Elo {info.get('elo', 0):7.1f}  "
               f"胜/负/平 {info.get('wins', 0)}/{info.get('losses', 0)}/{info.get('draws', 0)}")
    return 0


def cmd_training(args: argparse.Namespace) -> int:
    from lite3_arena.analysis import training as TR

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise CliError(f"配置文件不存在: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() in (".yaml", ".yml"):
        import yaml
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise CliError("配置文件顶层必须是 object")
    if args.seeds is not None:
        data["seeds_per_pair"] = int(args.seeds)
    if args.workers is not None:
        data["max_workers"] = int(args.workers)
    if args.save_replays:
        data["save_replays"] = True
    out_dir = Path(args.out) if args.out else _default_out_dir("trainings")
    out_dir.mkdir(parents=True, exist_ok=True)
    data["out_dir"] = str(out_dir)

    cfg = TR.training_config_from_dict(data)
    progress = _progress_writer(args.progress_file)
    _print(f"训练赛开始：训练者 {len(cfg.trainers)} 个，被训练者 {len(cfg.trainees)} 个；输出目录 {out_dir}")
    result = TR.run_training(cfg, progress=progress)
    result_path = _write_json(out_dir / "result.json", result.to_dict())
    report_path = TR.write_training_report(result, out_dir)
    if args.progress_file:
        Path(args.progress_file).write_text(json.dumps(
            {"done": len(result.matches), "total": len(result.matches),
             "status": "done", "error": None}), encoding="utf-8")
    _print(f"完成：{len(result.matches)} 场（计分 {result.scored_matches}，自对弈 {result.self_matches}），"
           f"用时 {result.elapsed_s:.1f}s")
    _print(f"结果: {result_path}")
    _print(f"报告: {report_path}")
    _print("被训练者排名（自对弈不计分）：")
    for item in result.rankings:
        _print(f"  {item['rank']}. {item['display_name']:24s} 期望得分 {item['expected_score']:.3f}  "
               f"胜/平/负 {item['wins']}/{item['draws']}/{item['losses']}  自对弈 {item['self_matches']} 场")
    return 0


def cmd_bugfind(args: argparse.Namespace) -> int:
    from lite3_arena.analysis.bugfinder import BugFindConfig, find_bugs
    from lite3_arena.core.types import StrategySpec

    victim = parse_strategy_arg(args.victim)
    opponents = []
    if args.opponents:
        opponents = [parse_strategy_arg(x) for x in args.opponents.split(",") if x.strip()]
    out_dir = Path(args.out) if args.out else _default_out_dir("bugfind")
    out_dir.mkdir(parents=True, exist_ok=True)
    sensors = tuple(x.strip() for x in (getattr(args, "sensors", "") or "").split(",") if x.strip())
    victim_sensor = str(getattr(args, "victim_sensor", "") or "").strip()
    opponent_sensor = str(getattr(args, "opponent_sensor", "") or "").strip()
    arena_ids = tuple(x.strip() for x in (getattr(args, "arenas", "") or "").split(",") if x.strip())
    spawn_modes = tuple(x.strip() for x in (getattr(args, "spawn_modes", "") or "").split(",") if x.strip())
    cfg = BugFindConfig(
        victim=victim,
        opponents=tuple(opponents),
        seeds=int(args.seeds),
        max_workers=int(args.workers),
        out_dir=str(out_dir),
        robot=getattr(args, "robot", "lite3_factory") or "lite3_factory",
        sensors=sensors or ("ideal", "realistic", "harsh"),
        victim_sensors=(victim_sensor,) if victim_sensor else (),
        opponent_sensors=(opponent_sensor,) if opponent_sensor else (),
        arena_ids=arena_ids,
        spawn_modes=spawn_modes or ("symmetric", "near_edge"),
    )
    progress = _progress_writer(args.progress_file)
    report = find_bugs(cfg, progress=progress)
    result_path = _write_json(out_dir / "bug_report.json", report.to_dict())
    if args.progress_file:
        Path(args.progress_file).write_text(json.dumps(
            {"done": 1, "total": 1, "status": "done", "error": None}), encoding="utf-8")
    _print(f"缺陷搜索完成：{result_path}")
    _print(str(report.summary()) if hasattr(report, "summary") else "")
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from lite3_arena.core.replay import (
        export_replay_gif, export_replay_html, load_replay, replay_dir,
    )

    path = Path(args.replay)
    if not path.exists():
        candidate = replay_dir() / args.replay
        if candidate.exists():
            path = candidate
        elif (replay_dir() / f"{args.replay}.json").exists():
            path = replay_dir() / f"{args.replay}.json"
        else:
            raise CliError(f"找不到回放文件: {args.replay}")
    replay = load_replay(path)
    _print(f"回放: {path}  帧数 {len(replay.frames)}  fps {replay.fps}")
    if args.gif:
        _print(f"GIF: {export_replay_gif(replay, Path(args.gif))}")
    if args.html:
        _print(f"HTML: {export_replay_html(replay, Path(args.html))}")
    if args.json:
        _write_json(Path(args.json), replay.to_dict())
        _print(f"JSON: {args.json}")
    if not (args.gif or args.html or args.json):
        _print("（未指定导出，仅校验。可用 --gif/--html/--json 输出）")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from lite3_arena.analysis.report import load_tournament_result, write_report

    path = Path(args.result)
    if not path.exists():
        raise CliError(f"找不到结果文件: {path}")
    result = load_tournament_result(path)
    out_dir = Path(args.out) if args.out else path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report = write_report(result, out_dir)
    _print(f"报告: {report}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    what = args.what
    if what in ("strategies", "all"):
        from lite3_arena.strategies.base import list_strategies, strategy_meta

        _print(f"策略（{len(list_strategies())}）：")
        for cls in list_strategies():
            meta = strategy_meta(cls)
            _print(f"  {meta['id']:20s} {meta['name']:16s} {meta['description']}")
            if meta["params"] and args.verbose:
                for p in meta["params"]:
                    _print(f"      - {p['key']}: {p['label']} = {p['default']} "
                           f"[{p.get('min')}, {p.get('max')}]")
    if what in ("arenas", "all"):
        from lite3_arena.core import arenas

        _print(f"\n场地（{len(arenas.list_arenas())}）：")
        for a in arenas.list_arenas():
            _print(f"  {a.id:22s} {a.name:14s} 面积 {a.area:.2f} m²  顶点 {len(a.polygon)}")
    if what in ("presets", "all"):
        from lite3_arena.core import profiles

        meta = profiles.presets_meta()
        for kind in ("robots", "sensors", "rules", "spawns"):
            _print(f"\n预设 {kind}:")
            for item in meta.get(kind, []):
                _print(f"  {item.get('id', '?'):20s} {item.get('name', '')}")
    return 0


def _strip_volatile(d: dict[str, Any]) -> dict[str, Any]:
    d = dict(d)
    d.pop("elapsed_sim_s", None)
    d.pop("replay_id", None)
    return d


def cmd_selftest(args: argparse.Namespace) -> int:
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, fn) -> None:
        try:
            msg = fn()
            checks.append((name, True, str(msg or "ok")))
        except Exception as exc:
            checks.append((name, False, f"{type(exc).__name__}: {exc}"))

    def _check_core_import() -> str:
        import lite3_arena.core.match as _m  # noqa: F401
        return "ok"

    def _check_strategies() -> str:
        from lite3_arena.strategies.base import list_strategies

        n = len(list_strategies())
        if n < 14:
            raise AssertionError(f"仅 {n} 个策略（期望 >= 14）")
        return f"{n} 个策略"

    def _check_arenas() -> str:
        from lite3_arena.core import arenas

        n = len(arenas.list_arenas())
        if n < 10:
            raise AssertionError(f"仅 {n} 个场地（期望 >= 10）")
        return f"{n} 个场地"

    check("导入核心模块", _check_core_import)
    check("导入策略库", _check_strategies)
    check("导入场地库", _check_arenas)
    if not args.quick:
        from lite3_arena.core import arenas, profiles
        from lite3_arena.core.match import make_engine
        from lite3_arena.core.types import AgentConfig, MatchConfig, StrategySpec

        def _run_once(seed: int):
            rules = profiles.get_rules("official_corrected")
            rules.rounds = 1
            rules.round_seconds = min(rules.round_seconds, 10.0)
            cfg = MatchConfig(
                arena=arenas.get_arena("square_3m"),
                agents=(AgentConfig(strategy=StrategySpec(id="hold_center"), sensor=profiles.get_sensor("ideal")),
                        AgentConfig(strategy=StrategySpec(id="keep_distance"), sensor=profiles.get_sensor("ideal"))),
                rules=rules, seed=seed, label="selftest")
            return make_engine(cfg).run().to_dict()

        def _match_check():
            res = _run_once(7)
            a = _strip_volatile(res)
            b = _strip_volatile(_run_once(7))
            if a != b:
                raise AssertionError("同种子两次结果不一致（determinism 失败）")
            return f"{len(res['rounds'])} 回合，比分 {res['score']}，确定性一致"

        check("短对局 + 确定性", _match_check)
    ok = all(c[1] for c in checks)
    _print("=" * 62)
    _print(f"  lite3-arena 自检  v{__version__}")
    _print("=" * 62)
    for name, passed, msg in checks:
        _print(f"  [{'PASS' if passed else 'FAIL'}] {name}: {msg}")
    _print("=" * 62)
    _print("  全部通过" if ok else "  存在失败项，请检查上方输出")
    return 0 if ok else 1


def cmd_bench(args: argparse.Namespace) -> int:
    import random

    from lite3_arena.core import arenas, profiles
    from lite3_arena.core.match import make_engine
    from lite3_arena.core.types import AgentConfig, MatchConfig, StrategySpec
    from lite3_arena.strategies.base import list_strategies

    strategies = [c.id for c in list_strategies()]
    if not strategies:
        raise CliError("没有可用策略")
    rules = profiles.get_rules("official_corrected")
    arena = arenas.get_arena("square_3m")
    total = 0.0
    sim_time = 0.0
    n = max(1, int(args.matches))
    rng = random.Random(0)
    for i in range(n):
        a, b = rng.sample(strategies, 2) if len(strategies) > 1 else (strategies[0], strategies[0])
        cfg = MatchConfig(arena=arena,
                          agents=(AgentConfig(strategy=StrategySpec(id=a)),
                                  AgentConfig(strategy=StrategySpec(id=b))),
                          rules=rules, seed=i, record=False, label=f"{a}_vs_{b}")
        t0 = time.perf_counter()
        res = make_engine(cfg).run()
        dt = time.perf_counter() - t0
        total += dt
        sim_time += res.elapsed_sim_s
        _print(f"  [{i + 1}/{n}] {a} vs {b}: {dt:.3f}s（{res.elapsed_sim_s / dt:.1f}x 实时）"
               f"  结局 {res.rounds[-1].outcome}")
    _print(f"\n共 {n} 场：平均 {total / n:.3f}s/场，平均加速 {sim_time / max(total, 1e-9):.1f}x")
    return 0


def cmd_mujoco(args: argparse.Namespace) -> int:
    try:
        from lite3_arena.mujoco import calibrate, view
    except Exception as exc:  # pragma: no cover - 可选依赖
        raise CliError(f"无法加载 MuJoCo 模块: {exc}", code=2)
    if args.action == "calibrate":
        fn = getattr(calibrate, "run_calibration", None) or getattr(calibrate, "main", None)
        if fn is None:
            raise CliError("MuJoCo 标定入口缺失（需要 calibrate.run_calibration）", code=2)
        fn()
        return 0
    if args.action == "bench":
        fn = getattr(calibrate, "run_bench", None) or getattr(calibrate, "bench", None)
        if fn is None:
            raise CliError("MuJoCo 性能测试入口缺失", code=2)
        fn()
        return 0
    if args.action == "view":
        fn = getattr(view, "main", None)
        if fn is None:
            raise CliError("MuJoCo 交互窗口入口缺失", code=2)
        fn()
        return 0
    if args.action == "render":
        try:
            from lite3_arena.mujoco import render as render_mod
        except Exception as exc:  # pragma: no cover - 可选依赖
            raise CliError(f"无法加载 MuJoCo 渲染模块: {exc}", code=2)
        fn = getattr(render_mod, "run_render", None)
        if fn is None:
            raise CliError("MuJoCo 3D 渲染导出入口缺失（需要 render.run_render）", code=2)
        fn()
        return 0
    raise CliError(f"未知 mujoco 子命令: {args.action}")


def cmd_doctor(args: argparse.Namespace) -> int:
    _print(f"lite3-arena v{__version__}")
    _print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    _print(f"项目根: {PROJECT_ROOT}")
    checks = [
        ("numpy", "numpy"), ("yaml", "yaml"), ("matplotlib", "matplotlib"),
        ("PIL", "PIL"), ("mujoco", "mujoco"),
    ]
    for name, mod in checks:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            _print(f"  [OK]   {name:12s} {ver}")
        except Exception as exc:
            _print(f"  [MISS] {name:12s} {type(exc).__name__}: {exc}")
    try:
        import mujoco  # noqa: F401
        _print("  MUJOCO 后端可用")
    except Exception:
        _print("  MUJOCO 后端不可用（planar 后端仍完全可用）")
    return 0


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lite3-arena",
        description="Lite3 机器狗对抗策略仿真平台（Game 2 Strategy Lab）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--version", action="version", version=f"lite3-arena {__version__}")
    p.add_argument("--verbose", "-v", action="store_true", help="详细输出（异常堆栈/完整参数）")
    sub = p.add_subparsers(dest="command", required=True)

    # app
    sp = sub.add_parser("app", help="启动本地 Web 界面")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8765)
    sp.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    sp.set_defaults(func=cmd_app)

    # match
    sp = sub.add_parser("match", help="跑一场 1v1 对局并保存结果")
    sp.add_argument("--a", required=True, help="A 策略：id 或 id:参数=值,...")
    sp.add_argument("--b", required=True, help="B 策略：id 或 id:参数=值,...")
    sp.add_argument("--arena", default="square_3m", help="场地 id（见 list arenas）")
    sp.add_argument("--robot", default="lite3_factory", help="机器人档案（默认原厂步态 lite3_factory）")
    sp.add_argument("--sensor", default="realistic", help="感知档案（A/B 共用）")
    sp.add_argument("--sensor-a", default="", help="A 感知档案（覆盖 --sensor）")
    sp.add_argument("--sensor-b", default="", help="B 感知档案（覆盖 --sensor）")
    sp.add_argument("--rules", default="official_corrected", help="规则预设")
    sp.add_argument("--spawn", default="symmetric", help="出生点预设")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--rounds", type=int, default=None, help="覆盖回合数")
    sp.add_argument("--round-seconds", type=float, default=None,
                    help="覆盖单回合时长（秒，即超时判定时间）")
    sp.add_argument("--backend", default="planar", choices=["planar", "mujoco"])
    sp.add_argument("--out", default="", help="输出目录（默认 results/matches/<时间戳>）")
    sp.add_argument("--gif", default="", help="导出 GIF 路径")
    sp.add_argument("--html", default="", help="导出回放 HTML 路径")
    sp.add_argument("--json", action="store_true", help="打印完整结果 JSON")
    sp.add_argument("--no-record", action="store_true", help="不保存回放")
    sp.set_defaults(func=cmd_match)

    # tournament
    sp = sub.add_parser("tournament", help="跑批量锦标赛并生成报告")
    sp.add_argument("--config", required=True, help="锦标赛配置 YAML/JSON")
    sp.add_argument("--seeds", type=int, default=None, help="每对种子数覆盖")
    sp.add_argument("--workers", type=int, default=None, help="并行进程数")
    sp.add_argument("--out", default="", help="输出目录")
    sp.add_argument("--progress-file", default="", help="进度 JSON 文件（Web 轮询用）")
    sp.add_argument("--save-replays", action="store_true")
    sp.set_defaults(func=cmd_tournament)

    # training
    sp = sub.add_parser("training", help="跑训练赛并生成报告")
    sp.add_argument("--config", required=True, help="训练赛配置 YAML/JSON")
    sp.add_argument("--seeds", type=int, default=None, help="每对种子数覆盖")
    sp.add_argument("--workers", type=int, default=None, help="并行进程数")
    sp.add_argument("--out", default="", help="输出目录")
    sp.add_argument("--progress-file", default="", help="进度 JSON 文件（Web 轮询用）")
    sp.add_argument("--save-replays", action="store_true")
    sp.set_defaults(func=cmd_training)

    # bugfind
    sp = sub.add_parser("bugfind", help="策略缺陷搜索")
    sp.add_argument("--victim", required=True, help="受害策略 id 或 id:参数=值")
    sp.add_argument("--opponents", default="", help="对手策略 id 列表（逗号分隔）")
    sp.add_argument("--seeds", type=int, default=20)
    sp.add_argument("--workers", type=int, default=0)
    sp.add_argument("--robot", default="lite3_factory", help="机器人能力档案（默认原厂步态）")
    sp.add_argument("--sensors", default="",
                    help="旧模式：两侧相同感知档，逗号分隔（默认 ideal,realistic,harsh）")
    sp.add_argument("--victim-sensor", default="",
                    help="受害者单独感知档（如 realistic/harsh）；不填则沿用 --sensors")
    sp.add_argument("--opponent-sensor", default="",
                    help="对手侧单独感知档；不填则沿用 --sensors")
    sp.add_argument("--arenas", default="", help="场地 id 列表（逗号分隔）")
    sp.add_argument("--spawn-modes", default="", help="出生模式列表（逗号分隔）")
    sp.add_argument("--out", default="")
    sp.add_argument("--progress-file", default="")
    sp.set_defaults(func=cmd_bugfind)

    # replay
    sp = sub.add_parser("replay", help="加载/导出回放")
    sp.add_argument("replay", help="回放 JSON 路径或 results/replays 下的文件名")
    sp.add_argument("--gif", default="")
    sp.add_argument("--html", default="")
    sp.add_argument("--json", default="")
    sp.set_defaults(func=cmd_replay)

    # report
    sp = sub.add_parser("report", help="由锦标赛结果生成 HTML 报告")
    sp.add_argument("result", help="TournamentResult JSON 路径")
    sp.add_argument("--out", default="")
    sp.set_defaults(func=cmd_report)

    # list
    sp = sub.add_parser("list", help="列出策略/场地/预设")
    sp.add_argument("what", nargs="?", default="all",
                    choices=["strategies", "arenas", "presets", "all"])
    sp.set_defaults(func=cmd_list)

    # selftest
    sp = sub.add_parser("selftest", help="自检（策略/场地/短对局/确定性）")
    sp.add_argument("--quick", action="store_true", help="只检查静态资源")
    sp.set_defaults(func=cmd_selftest)

    # bench
    sp = sub.add_parser("bench", help="性能基准")
    sp.add_argument("--matches", type=int, default=8)
    sp.set_defaults(func=cmd_bench)

    # mujoco
    sp = sub.add_parser("mujoco", help="MuJoCo 后端工具")
    sp.add_argument("action", choices=["calibrate", "view", "bench", "render"])
    sp.set_defaults(func=cmd_mujoco)

    # doctor
    sp = sub.add_parser("doctor", help="环境自检")
    sp.set_defaults(func=cmd_doctor)
    return p



def _load_default_plugins() -> None:
    """加载默认插件策略目录（``plugins/strategies``）。

    CLI 与 Web 的行为必须一致：Web 启动时会加载插件，所以 Web 策略列表里能看到
    ``example_shadow``；如果 CLI 的 match/tournament 不加载插件，就会出现
    "Web 里能选、命令行却报未知策略" 的问题（2026-11-22 修复）。
    """
    try:
        from lite3_arena.strategies.base import load_plugins
    except Exception:  # pragma: no cover - 策略库异常不应阻断 CLI 启动
        return
    plugin_dir = PROJECT_ROOT / "plugins" / "strategies"
    if not plugin_dir.is_dir():
        return
    try:
        load_plugins(str(plugin_dir))
    except Exception:  # pragma: no cover - 单个插件错误不阻断其它命令
        pass


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_utf8_stdout()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _load_default_plugins()
    try:
        return int(args.func(args) or 0)
    except CliError as exc:
        _print(f"[错误] {exc}")
        return exc.code
    except KeyboardInterrupt:
        _print("\n[已中断]")
        return 130
    except Exception as exc:  # pragma: no cover - 顶层兜底
        _print(f"[异常] {type(exc).__name__}: {exc}")
        if getattr(args, "verbose", False):
            traceback.print_exc()
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

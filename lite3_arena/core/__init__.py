"""lite3_arena.core —— 核心数据契约与仿真引擎。

`types.py` 是所有模块共享的数据契约（由 Lead 冻结）；其余模块由 CORE owner 实现：

    geometry.py   多边形/胶囊体几何
    arenas.py     场地预设、生成、校验、读写
    dynamics.py   PlanarDynamics（默认物理后端）
    sensors.py    感知/延迟/噪声/里程计漂移模型
    rules.py      回合/比赛判定与计分
    match.py      MatchEngine（编排、录制、指标）
    replay.py     回放序列化与导出
    profiles.py   robot/sensor/rules/spawn 预设档案
    rng.py        确定性随机流
"""

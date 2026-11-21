# Lite3 机器狗对抗策略仿真平台 · 设计文档（v1.0）

> 项目代号：`lite3-arena-lab`（包名 `lite3_arena`，中文名"Lite3 对抗策略仿真平台"）
> 本文档是**唯一权威接口契约**。所有并行开发模块必须按本文档实现；要改契约必须先通知 Lead（root agent）并同步更新本文档。
> 目标：为 Game 2（两只 Lite3 在不规则边界场地内互相逼迫出界、且禁止碰撞）提供一个**可配置、可批量、可回放、可统计分析**的策略对抗仿真软件。

---

## 0. 项目目标与非目标

### 0.1 目标（必须全部做到）
1. **可玩的对局仿真**：2 只 Lite3 级四足机器人，在不规则场地（凸/凹多边形）内对局；实时物理步进（规划 100 Hz），策略按 50 Hz 决策。
2. **规则与判分可实现**：越界判负、碰撞双方不得分、超时平局等；所有规则参数可配置；文档写清假设。
3. **策略插件化**：策略 = 实现 `act(obs) -> Action` 的 Python 对象；支持参数 schema（GUI 自动生成滑条）；内置 ≥12 个基线策略；支持用户插件目录；支持键盘真人控制。
4. **可视化 GUI**：本地 Web 应用（浏览器打开）：放置/拖拽机器狗、编辑不规则场地、选择与调参策略、实时观看对局、回放、记分板、调试叠加（FOV/预估位姿/边界危险区/轨迹）。
5. **批量实验**：多策略、多种子、多场地、多感知难度的锦标赛；产出 Elo 排名、胜率矩阵、结局分布、关键指标、可点击回放；导出 HTML/CSV/JSON 报告。
6. **缺陷（bug）搜索**：针对某个策略，自动搜索种子/初始条件/感知难度等，找出它最容易失败/碰撞/出界的场景，输出失败回放与报告——服务"卡对方 bug"这一核心玩法。
7. **可复现**：同配置 + 同种子 → 完全一致的结果（deterministic）；回放可独立重放。
8. **可扩展到真机**：策略输出的动作就是真机可执行的速度指令（vx, vy, wz，m/s 与 rad/s），并文档说明真机接口映射（不在本项目内实现真机驱动）。
9. **高质量工程**：pytest 全覆盖核心逻辑；CLI；中文文档；一键启动脚本；无网络依赖运行。

### 0.2 非目标（明确不做）
- 不实现"参赛策略/参赛算法"本身（那是比赛任务；本平台是工具）。
- 不实现真机部署驱动/UDP 收发（只做接口对齐与文档；预留适配层）。
- 不做高保真全身动力学作为默认后端（默认用标定过的平面运动学模型；MuJoCo 作为可选的物理校验/可视化后端）。
- 不依赖 AIStation/HPC/云服务；全部本机 CPU 可跑（RTX 5070 仅在可选 MuJoCo/RL 实验中使用）。
- 不实现多狗混战（>2）的正式规则（引擎按 N 狗设计，但 v1 只交付 1v1 规则与 UI；N>2 实验性支持）。

---

## 1. 对局规则的工程化定义（重要）

### 1.1 实际规则（以用户更正的版本为准）
- 两只狗各跑一套算法；**目标：把对方逼出（或骗出）边界，同时自己不越界、不撞到对方**。
- 若两狗发生**碰撞**：该回合双方都不得分（`0 : 0`）。
- 场地形状可以**不规则**，但**赛前已知**（本仿真中把场地多边形直接提供给策略；可用感知配置模拟定位误差）。
- 不存在"进攻方/防守方"回合制；两边同时行动。

### 1.2 一回合（Round）的终止与判分
每个物理步按以下**固定优先级**检查（顺序不可变，写进测试）：
1. **碰撞（contact）**：两狗胶囊体接触 → 回合立即结束，双方 `0` 分，`outcome="collision"`。（默认 `contact_mode="fault"`；"push" 模式仅作为实验选项，允许物理推挤）
2. **移动失效（mobility_failure）**：仅 MuJoCo 物理后端可能产生（摔倒/翻倒）；该狗 `0` 分，对方得 `1` 分，`outcome="a_fell"/"b_fell"`。
3. **越界（out）**：见 §1.3。单方越界 → 对方得 1 分；双方同一步越界 → 双方 0 分（`both_out`）。
4. **超时（timeout）**：达到 `round_seconds` → 默认双方 0 分（`timeout_draw`）；若配置 `timeout_outcome="judge_center"`，则"距场地质心更近者"得 1 分（近似裁判判罚）。

一回合的判分记为 `points=(p0, p1)`，回合胜者 `winner ∈ {0, 1, None}`。

### 1.3 越界判定（boundary_mode，可配置）
- `"center"`：狗体中心点越界算越界（最宽松）。
- `"body"`（默认）：狗体轮廓（胶囊体）任一点越界算越界（近似"身体压线即出界"）。
- `"margin"`：狗体中心越过"内缩 `boundary_margin_m` 米"的安全线算越界（模拟裁判留有余量/场地胶带宽度）。
- 场地多边形按 CCW（逆时针）存储，内部在多边形左侧；判定用点在多边形内测试 + 到边界的带符号距离。

### 1.4 一场比赛（Match）
- 默认：**3 回合**，每回合独立重置（初始位置按 `SpawnConfig` 采样），比分累加。
- 比赛胜者 = 总得分高者；平分则 `winner=None`（draw）。可选 `sudden_death=true`：平分时加赛直至分出胜负（上限 `max_match_seconds` 保护）。
- 回合之间切换有短暂间隔（`inter_round_seconds=1.0` 仿真时间，不计入回合计时）。
- 安全上限：整场 `max_match_seconds`（默认 240s），到时强制结束。

### 1.5 与"初版规则"的关系
初版规则（轮流指定目标、头槌）已被更正规则替代。本平台不做回合制攻防；但保留 `rules.contact_mode="push"`、`Action` 具备完整速度控制，可用来做其它玩法实验。文档中必须写明这一取舍。

---

## 2. 总体架构

```
                     ┌────────────────────────── 前端 Web UI ──────────────────────────┐
                     │  对战视图(Canvas) │ 场地编辑器 │ 策略实验室 │ 锦标赛 │ 回放/分析 │
                     └───────────────▲──────────────────────────────▲──────────────────┘
                                     │ JSON / SSE                   │ 静态文件
┌────────────────────────────────────┴──────────────────────────────┴─────────────────────┐
│                                    web/server.py  (stdlib http.server + SSE)            │
│   SessionManager（实时对局线程）      TournamentManager（进程池）      ReplayStore           │
└───────────────▲───────────────────────────────▲──────────────────────────────▲──────────┘
                │                               │                              │
┌───────────────┴───────────────┐  ┌────────────┴────────────┐  ┌──────────────┴──────────┐
│ core/match.py  MatchEngine    │  │ analysis/tournament.py  │  │ core/replay.py           │
│ 回合/比赛状态机、判分、录制   │  │ 批量对局、Elo、指标、报告│  │ 回放读写、GIF 导出       │
└──┬──────────┬──────────┬──────┘  └────────────┬────────────┘  └──────────────────────────┘
   │          │          │                      │
   │   ┌──────┴───────┐  │              analysis: metrics/ratings/report/bugfinder
   │   │ core/sensors │  │
   │   │ 感知/延迟/噪声│  │
   │   └──────▲───────┘  │
   │          │ true state
┌──┴──────────┴──────────┴──────┐        ┌─────────────────────────────────────────────┐
│ core/dynamics.py              │        │ strategies/  (策略库 + 插件加载 + 参数schema) │
│ DynamicsBackend 协议           │        │  builtins/*.py   plugins/strategies/*.py     │
│  ├─ PlanarDynamics（默认）     │        └────────────────────▲────────────────────────┘
│  └─ mujoco/backend.py（可选）  │                             │ act(Observation)->Action
└───────────────────────────────┘                   core/match.py 调用
```

- **单一物理真相**：`DynamicsBackend` 输出 "真实状态"；感知模型加噪/延迟后产生 `Observation` 给策略；规则引擎只看真实状态。
- **后端可替换**：默认 `planar`（快、确定、批量实验主力），`mujoco`（真物理、可视化/校验，可选）。
- **策略无状态泄漏**：策略只能拿到 `Observation`；不能读 Engine/真实状态。GUI 的调试叠加不属于策略接口。

---

## 3. 核心数据契约（`lite3_arena/core/types.py`，Lead 编写后冻结）

> 约定：所有长度单位 m，角度 rad（逆时针为正，+x 向右，+y 向上，俯视图），时间 s，速度 m/s。
> 狗体：胶囊体（capsule），沿朝向放置；`body_length_m=0.61`、`body_width_m=0.37` → 半径 `r=0.185`、半长 `hl=(0.61-2r)/2=0.12`。中心即 body center。

### 3.1 场地与机器人档案

```python
@dataclass(frozen=True)
class ArenaSpec:
    id: str                      # 稳定 id（预设名或 "custom_<hash8>"）
    name: str                    # 显示名（中文）
    polygon: tuple[tuple[float, float], ...]   # CCW 简单多边形，内部在左
    description: str = ""
    tags: tuple[str, ...] = ()   # ("preset", "irregular", ...)
    spawns: tuple[tuple[float, float], ...] | None = None  # 可选固定出生点（2 个）
    def to_dict() / @classmethod from_dict()
    def area() -> float

@dataclass
class RobotProfile:
    id: str = "lite3_pro"
    name: str = "Lite3 Pro（标定）"
    mass_kg: float = 12.9
    body_length_m: float = 0.61
    body_width_m: float = 0.37
    # 速度指令上限（真机可执行范围；平面模型默认值，可被标定结果覆盖）
    vx_max: float = 1.20;  vx_min: float = -0.60      # 前进 / 后退
    vy_max: float = 0.50                              # 横移（左右对称）
    wz_max: float = 2.60                              # 偏航角速度
    # 动力学
    a_forward_max: float = 5.0     # m/s^2
    a_backward_max: float = 4.0
    a_lateral_max: float = 3.5
    alpha_max: float = 10.0        # rad/s^2
    vel_tau: float = 0.12          # 线速度一阶跟踪时间常数
    yaw_tau: float = 0.08          # 角速度一阶跟踪时间常数
    brake_decel: float = 6.0       # 主动减速上限
    actuation_latency_s: float = 0.03   # 指令生效延迟（队列模拟）
    command_deadband: float = 0.015     # 线速度指令死区 m/s
    # 其它
    description: str = ""

@dataclass
class SensorProfile:
    id: str = "realistic"
    name: str = "真实感知"
    # 对方感知（前向相机）
    fov_deg: float = 150.0         # 水平视场角（全角）
    range_m: float = 6.0
    detect_hz: float = 20.0        # 对方检测/更新的频率
    detect_latency_s: float = 0.08 # 检测结果延迟
    pos_noise_std: float = 0.05    # 对方位置测量噪声（m）
    vel_noise_std: float = 0.10    # 对方速度测量噪声（m/s）
    heading_noise_std_deg: float = 6.0  # 对方朝向测量噪声
    # 自身状态估计（里程计漂移/陀螺零偏）
    odom_drift_mps: float = 0.03   # 位置估计随机游走强度 std/sqrt(s)
    gyro_bias_dps: float = 0.5     # 每个回合随机常量零偏
    self_pos_noise_std: float = 0.01
    self_vel_noise_std: float = 0.02
    self_heading_noise_std_deg: float = 0.3
    # 场地知识（比赛前已知；True=精确给定）
    exact_arena: bool = True
    description: str = ""

@dataclass
class SpawnConfig:
    mode: str = "symmetric"        # symmetric | random | fixed | near_edge
    separation_m: float = 1.6
    jitter_pos_m: float = 0.15
    jitter_heading_deg: float = 8.0
    min_boundary_clearance_m: float = 0.45
    fixed: tuple[tuple[float, float, float], ...] | None = None  # (x,y,heading)

@dataclass
class RulesConfig:
    contact_mode: str = "fault"      # fault | push
    boundary_mode: str = "body"      # center | body | margin
    boundary_margin_m: float = 0.0
    round_seconds: float = 45.0
    rounds: int = 3
    inter_round_seconds: float = 1.0
    timeout_outcome: str = "draw"    # draw | judge_center
    sudden_death: bool = False
    max_match_seconds: float = 240.0
    round_on_collision_snapshot: bool = True   # 碰撞瞬间录一帧（可视化）
    description: str = ""
```

### 3.2 动作、观测

```python
@dataclass
class Action:
    """策略输出：机体坐标系速度指令（不裁剪，engine 按 RobotProfile 裁剪）。"""
    vx: float = 0.0   # m/s 前向(+)
    vy: float = 0.0   # m/s 左向(+)
    wz: float = 0.0   # rad/s 逆时针(+)
    # 允许策略在 action 里携带 debug 信息（不进回放）
    debug: dict[str, float] = field(default_factory=dict)

@dataclass
class OpponentObservation:
    pos: tuple[float, float]          # 世界系估计位置（测量时刻）
    vel: tuple[float, float]          # 世界系估计速度
    heading: float | None             # 估计朝向；可能 None
    age: float                        # 距最后一次测量的时间（s）
    visible: bool                     # 当前是否在 FOV 内且有新测量
    # 数据不足时可为 None（例如从未探测到）

@dataclass
class Observation:
    t: float                          # 本局已用仿真时间
    round_index: int
    round_time_left: float            # 本回合剩余时间
    self_id: int                      # 0 / 1
    pos: tuple[float, float]          # 自身"认为"的位置（含漂移/噪声）
    heading: float                    # 自身"认为"的朝向
    vel_body: tuple[float, float]     # 自身"认为"的机体速度 (vx, vy)
    yaw_rate: float                   # 自身"认为"的角速度
    opponent: OpponentObservation | None
    arena: ArenaSpec                  # 已知场地（默认精确）
    own_score: float
    opp_score: float
    dt: float                         # 决策周期（s），= 1/control_hz
    # 便捷方法（core 提供实现）
    def dist_to_opponent() -> float | None
    def bearing_to_opponent() -> float | None   # 机体坐标系下方位角（0=正前）
    def boundary_clearance(self) -> float       # 用"认为的"位置到场地边界的带符号距离
    def to_opponent_world(self) -> tuple[float, float] | None
```

### 3.3 对局状态与结果

```python
@dataclass
class DogState:                       # 真实状态（引擎/渲染用，不给策略）
    id: int
    pos: tuple[float, float]
    heading: float
    vel_body: tuple[float, float]
    yaw_rate: float
    alive: bool = True                # mobility_failure 后 False
    mobility_ok: bool = True
    contact: bool = False             # 本步是否接触对方
    # v1.1 新增（Web 3D 用，均可选；平面后端为 None，MuJoCo 后端填真实值）：
    joint_pos: tuple[float, ...] | None = None          # 12 关节角（FL/FR/HL/HR × HipX/HipY/Knee）
    base_z: float | None = None                          # 基座中心真实高度（m）
    base_quat: tuple[float, float, float, float] | None = None  # 基座四元数 [w,x,y,z]（MuJoCo 世界系 z-up）

@dataclass
class RoundResult:
    index: int
    outcome: str            # "a_out"|"b_out"|"collision"|"both_out"|"a_fell"|"b_fell"|"timeout_draw"|"timeout_judge_a"|"timeout_judge_b"
    winner: int | None      # 0 / 1 / None
    points: tuple[float, float]
    duration: float
    reason: str             # 中文可读原因

@dataclass
class MatchResult:
    schema_version: str
    config: MatchConfig
    rounds: tuple[RoundResult, ...]
    score: tuple[float, float]
    winner: int | None
    stats: dict[str, Any]          # 见 §7 指标
    replay_id: str | None = None
    elapsed_sim_s: float = 0.0
    def to_dict() / from_dict()

@dataclass
class FrameRecord:               # 可视化帧（viz_hz，默认 30）
    t: float
    dogs: tuple[dict[str, Any], ...]   # {"p":[x,y],"h":..,"v":[vx,vy],"w":..,"alive":bool,"joint":[...]?}
    believed: tuple[tuple[float,float,float], ...] | None   # 每狗"认为"的 (x,y,h)，调试用
    events: tuple[dict[str, Any], ...]

@dataclass
class Replay:
    schema_version: str
    config: MatchConfig
    result: dict[str, Any]
    frames: tuple[FrameRecord, ...]
    fps: float
```

### 3.4 配置聚合

```python
@dataclass
class StrategySpec:
    id: str
    params: dict[str, Any] = field(default_factory=dict)
    display_name: str = ""

@dataclass
class AgentConfig:
    strategy: StrategySpec
    robot: RobotProfile = field(default_factory=RobotProfile)
    sensor: SensorProfile = field(default_factory=SensorProfile)
    display_name: str = ""            # 默认用策略名

@dataclass
class MatchConfig:
    arena: ArenaSpec
    agents: tuple[AgentConfig, AgentConfig]
    rules: RulesConfig = field(default_factory=RulesConfig)
    spawn: SpawnConfig = field(default_factory=SpawnConfig)
    seed: int = 0
    dt: float = 0.01                  # 物理步长（100 Hz）
    control_hz: float = 50.0          # 策略调用频率
    viz_hz: float = 30.0              # 回放/流帧频率
    backend: str = "planar"           # planar | mujoco
    record: bool = True
    max_sim_seconds: float = 300.0    # 引擎硬保护
```

---

## 4. 物理模型（默认 Planar 后端）

### 4.1 状态与积分
每只狗连续状态：`(x, y, θ, vx_body, vy_body, ω)`。物理步 `dt=0.01`；积分用半隐式欧拉：
```
a_des = clamp_towards((v_cmd - v_body)/vel_tau, a_max)   # 按方向使用 a_forward/backward/lateral
v_body += a_des * dt                                      # 再按 vx/vy 上下限 clamp
ω̇ = clamp((wz_cmd - ω)/yaw_tau, ±alpha_max); ω += ω̇ dt
θ += ω dt
[x,y] += R(θ) @ v_body * dt
```
- 指令先经过：延迟队列 `actuation_latency_s` → deadband（|vx|<deadband 置 0）→ 饱和裁剪。
- 减速：当目标速度低于当前速度时，使用 `brake_decel` 限制（保证"刹不住"的真实惯性；这是边界博弈的关键）。
- 可选过程噪声（`robot` 里的 `velocity_noise` 字段，默认 0；用于"机器人本身不稳"的实验）。
- 所有随机数来自每狗独立、可复现的 `numpy.random.Generator`（见 §9 确定性）。

### 4.2 碰撞
- 狗体用胶囊体：`p0 = pos - hl*dir(θ)`、`p1 = pos + hl*dir(θ)`、半径 `r`（由 body_length/width 推导）。
- 胶囊-胶囊：计算两条线段最近距离 `d`，若 `d < 2r` → 接触。法线 = 最近点连线方向；退化情况用中心连线。
- `contact_mode="fault"`：一旦接触，该回合立即 `collision` 结束（双方 0 分）。引擎在检测到的同一物理步内记录接触事件、渲染帧并结束，不再继续解析冲量。
- `contact_mode="push"`（实验）：施加法向冲量（等质量、恢复系数 0.0~0.1）+ 位置分离修正，接触不终止回合并计入 `contact_count`；高速对撞（相对法向速度 > 阈值，默认 0.8 m/s）仍可配置判罚。

### 4.3 边界
- 提供 `geometry.signed_distance_to_polygon(p, poly) -> float`（内部为正）。
- `boundary_mode="center"`：`signed_distance(pos) < 0` 判出界。
- `"body"`：对胶囊体采样点集（中心 ± 沿轴 5 点，向两侧法向各偏移 r 的 2 点，共若干点）求最小带符号距离，`< 0` 判出界。等价实现可做精确胶囊-多边形边界距离。
- `"margin"`：`signed_distance(pos) < boundary_margin_m` 判出界。
- 场地多边形必须是"简单多边形"（不自交），不要求凸。编辑器与加载器负责校验。

### 4.4 初始位置
- `symmetric`：两狗沿场地质心对称放置，间距 `separation_m`，朝向对方（加 `jitter_*` 随机扰动）；必须满足离边界最小净空 `min_boundary_clearance_m`，否则缩小间隔重采样（最多 N 次）。
- `random`：在多边形内按净空要求拒绝采样。
- `fixed`：使用 `SpawnConfig.fixed`。
- `near_edge`：用于 bug 搜索，把一只狗放在边界附近。
- 同一 `seed` 必须给出相同初始状态。

---

## 5. 感知与执行不完美模型（"卡 bug"的土壤）

默认 `realistic` 档案（可切换 `ideal`/`harsh`；两狗可独立设置）。
表中数值与 `core/profiles.py` 的预设一致；`types.py` 中 dataclass 字段的默认值只是通用兜底。

| 环节 | 默认（realistic） | 说明 |
|---|---|---|
| 对方检测 | 前向 FOV 120°，量程 4.0 m，20 Hz 更新，100 ms 延迟 | FOV 外只能拿到"最后一次测量 + age"；超过 2 s 未更新则 `opponent=None`（视为丢失） |
| 对方测量噪声 | 位置 σ=0.06 m，速度 σ=0.10 m/s，朝向 σ=6° | 高斯噪声，每狗独立 RNG |
| 自身位置估计 | 里程计漂移 0.04 m/√s 随机游走 + 0.01 m 噪声 | 越跑越漂；影响对边界的判断（会自己走出界！） |
| 自身速度/朝向 | 速度 σ=0.02 m/s，朝向 σ=0.3°，陀螺零偏 0.5°/s（每回合随机常量） | 低层控制环的典型误差 |
| 执行延迟 | 50 ms（`RobotProfile.actuation_latency_s`）+ 一阶惯性 0.12 s | 急停/急转会过冲 |
| 场地知识 | 精确已知（`exact_arena=True`） | 比赛前已知；可配置为带误差的实验 |

- `ideal`：无噪声、无延迟、FOV 360°、无漂移（用于算法调试与对照实验）。
- `harsh`：FOV 90°、量程 2.5 m、检测频率 15 Hz、延迟 180 ms、位置噪声 0.12 m、漂移 0.06 m/√s（执行延迟由机器人档案决定，不随感知档变化）。
- 感知模型必须做到：**策略无法读取真实状态**；测试通过 monkeypatch/检查 Observation 构造来保证。

---

## 6. 策略接口（`lite3_arena/strategies/base.py`，Lead 编写后冻结）

```python
@dataclass(frozen=True)
class ParamSpec:
    key: str
    label: str                  # 中文 UI 标签
    type: str                   # "float" | "int" | "bool" | "choice"
    default: Any
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: tuple[str, ...] | None = None
    description: str = ""

class Strategy:
    id: str = ""                # 全局唯一，snake_case
    name: str = ""              # 中文显示名
    description: str = ""       # 一句话说明 + 玩法定位
    tags: tuple[str, ...] = ()
    params_schema: tuple[ParamSpec, ...] = ()

    def __init__(self, **params):
        # base 负责：按 schema 合并默认值 + 校验；self.params = {...}
    def reset(self, ctx: "MatchContext") -> None:
        """每个回合开始时调用；ctx 提供 side/arena/robot/seed/round_index。"""
    def act(self, obs: Observation) -> Action: ...
    def close(self) -> None: ...

@dataclass
class MatchContext:
    self_id: int
    arena: ArenaSpec
    robot: RobotProfile
    seed: int                  # 本局总种子
    round_index: int
    control_hz: float
    opponent_name: str = ""    # 仅显示用，不含对手内部信息

# 注册与创建
def register_strategy(cls) -> cls                     # 装饰器
def list_strategies() -> list[type[Strategy]]         # 已加载的全部
def create_strategy(spec: StrategySpec) -> Strategy   # 校验 id + 参数
def strategy_meta(cls) -> dict                        # 给 UI 的元数据（含 params）
def load_plugins(dir: Path) -> int                    # 加载用户插件目录 *.py
```

- 策略实现**只能是纯 Python + numpy**；不得 import 引擎内部（`core.match` 等），只能 import `types` 与 `base` 的公开内容。
- 同一策略类会分别实例化两只狗（A/B 两个对象），对象状态互不共享；`reset()` 清空内部状态。
- 用户插件目录：`plugins/strategies/`（项目根），文件名任意，用 `@register_strategy` 注册；同名 id 冲突时后加载者拒绝并警告。
- 内置策略（≥12，见 §8 交付清单）：`hold_center`、`keep_distance`、`orbit`、`bulldoze`、`feint_bait`、`herd_edge`、`edge_guard`、`random_walk`、`mirror`、`tail_chase`、`panic_evader`、`pid_chaser`、`fsm_bait`、`human`。
- 参数 schema 供 Web UI 自动生成控件；策略参数以 JSON 保存/加载。

---

## 7. 指标与统计（每场对局、每只狗）

每场对局结束计算（引擎在 `MatchResult.stats` 里给出；分析层聚合）：
- 结果类：winner、score、每回合 outcome/duration/reason。
- 每狗行为指标：
  - `distance_traveled_m`、`avg_speed`、`max_speed`、`time_moving_ratio`
  - `min_boundary_clearance_m`、`time_in_danger_s`（< 0.30 m）、`danger_entries`（进入危险区次数）
  - `near_miss_count`（两狗最近距离 < 0.25 m 且未接触的次数）、`closest_approach_m`
  - `collision_count`（push 模式下）
  - `yaw_reversals_per_s`、`cmd_smoothness`（指令抖动，用于发现"抽风"类 bug）
  - `idle_time_s`（速度 < 0.05 m/s 且指令非零 → 可能卡住）
- 聚合（锦标赛层）：
  - 胜/负/平率、平均得分、平均回合时长、各 outcome 占比
  - Elo 评分（初始 1200，K=24；平局算 0.5）
  - 两两胜率矩阵（wins/losses/draws 计数 + 胜率）
  - 对感知难度（ideal/realistic/harsh）的鲁棒性曲线
- 报告：`results/<tournament_id>/` 下 `config.json`、`result.json`、`report.html`（自包含，内嵌 SVG 图表）、`matches.csv`、`replays/`（可选保存）。

---

## 8. 回放与导出

- 引擎在 `viz_hz` 频率抽样保存 `FrameRecord`。回放 JSON（`schema: "lite3arena.replay.v1"`）包含完整 `config`、`result`、`frames`。
- `core/replay.py`：`ReplayRecorder`、`save_replay(replay, path)`、`load_replay(path)`；压缩可选 `.json.gz`。
- CLI/Web 可回放；可导出：
  - `replay.json`（原始）
  - `replay.gif`（Python Pillow 逐帧绘制，30 fps，1800×1200 以内；不依赖 ffmpeg）
  - `replay.html`（自包含回放页，可直接双击打开，JS 内嵌帧数据）
- 回放渲染必须与 GUI 的对战视图复用同一套前端渲染代码（通过 HTML 导出时内嵌一份 `viz.js`），保证一致。

---

## 9. 确定性与随机数

- 每个 match 由 `MatchConfig.seed` 唯一决定：初始化 spawn、每只狗的感知噪声、过程噪声、策略内部 RNG（通过 `MatchContext.seed` 派生）。
- 随机流按用途分离：`rng_spawn`、`rng_dog0_sensor`、`rng_dog1_sensor`、`rng_proc`，使用 `np.random.SeedSequence(seed).spawn(...)`。
- 策略自己的随机数必须用 `ctx.seed` 派生（文档示例）；若策略用全局 `random`/`np.random`，确定性不受保证（文档警告）。
- 测试：同 seed 运行两次，`MatchResult.to_dict()` 完全一致（除耗时字段）。
- 浮点：不追求跨平台 bit 级一致；同机同版本保证一致。

---

## 10. Web 应用

### 10.1 启动
```
python -m lite3_arena app [--host 127.0.0.1] [--port 8765] [--no-browser] [--open]
```
- 默认绑定 127.0.0.1，端口被占用自动 +1 尝试（8765..8775）；启动后打印 URL，并 `webbrowser.open`（`--no-browser` 关闭）。
- 静态资源从 `lite3_arena/web/static/` 提供；所有 API 返回 JSON；错误统一 `{"error":{"code":str,"message":str}}` + 4xx/5xx。

### 10.2 HTTP/SSE API 契约

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/meta` | 版本、策略元数据列表、场地列表（含 polygon）、预设档案（robot/sensor/rules/spawn）、可选后端、文档链接 |
| GET | `/api/arenas` / `/api/arenas/<id>` | 场地列表 / 单个 |
| POST | `/api/arenas` | 保存自定义场地 `{name, polygon, description, tags}` → 返回 ArenaSpec（写入 `data/arenas/user_*.json`） |
| DELETE | `/api/arenas/<id>` | 仅允许删除用户自定义场地 |
| POST | `/api/session` | 创建实时对局会话，body 见 §10.3；返回 `{session_id, config}` |
| GET | `/api/session/<id>` | 会话信息 + 当前快照 |
| GET | `/api/session/<id>/stream` | SSE：`event: snapshot`（viz 帧，30 Hz）、`event: round_end`、`event: match_end`、`event: error`、`event: hello` |
| POST | `/api/session/<id>/control` | `{action: "start"|"pause"|"resume"|"step"|"reset"|"speed"|"human", value?: any}` |
| POST | `/api/session/<id>/input` | 真人策略输入 `{vx,vy,wz}`（仅 human 策略生效，20 Hz 调用） |
| GET | `/api/session/<id>/replay` | 完成后的完整回放 JSON |
| GET | `/api/session/<id>/result` | MatchResult JSON |
| POST | `/api/session/<id>/export` | `{format:"json"|"gif"|"html"}` → `{url:"/exports/..."}` |
| POST | `/api/tournament` | 创建锦标赛任务，body 见 §10.4；返回 `{tournament_id}` |
| GET | `/api/tournament/<id>` | `{status:"running"|"done"|"error", progress:{done,total}, result?:TournamentResult}` |
| POST | `/api/tournament/<id>/cancel` | 取消 |
| GET | `/api/tournament/<id>/report` | 下载自包含 HTML 报告 |
| GET | `/api/tournament/<id>/export?format=json|csv` | 下载结果 |
| POST | `/api/bugfind` | 缺陷搜索任务（同锦标赛的异步任务模式） |
| GET | `/api/bugfind/<id>` | 进度/结果（BugReport JSON） |
| GET | `/replays/<replay_id>.json` / `/exports/<file>` | 回放/导出文件静态下载 |
| GET | `/` `/static/*` | 前端页面 |

### 10.2.1 响应体形状（冻结，前端/验收脚本依赖）

统一约定：所有 JSON 为 UTF-8；错误响应 `{"error":{"code":"bad_request|not_found|conflict|internal|unavailable","message":"中文说明"}}` + 4xx/5xx。

```jsonc
// GET /api/meta  →
{"version":"1.0.0", "project_root":"C:/...",
 "strategies":[ /* strategy_meta() */ ], "arenas":[ /* ArenaSpec[] */ ],
 "presets":{"robots":[...],"sensors":[...],"rules":[...],"spawns":[...]},
 "backends":{"planar":true,"mujoco":false,"mujoco_error":""},
 "replays":[{"replay_id":"...","created_at":"...","path":"..."}]}

// GET /api/arenas → {"arenas":[ArenaSpec,...]}
// GET /api/arenas/<id> → ArenaSpec
// POST /api/arenas  body {"name","polygon","description"?,"tags"?} → ArenaSpec（id 由服务端生成 user_<hash8>）
// DELETE /api/arenas/<id> → {"ok":true}

// POST /api/session  body 见 §10.3 → {"session_id":"...","config":{MatchConfig},"status":"ready"}
// GET /api/session/<id> →
{"session_id":"...","status":"ready|running|paused|match_end|error","speed":1.0,
 "config":{MatchConfig}, "snapshot":{Snapshot}|null, "finished":false,
 "human":false, "result":{MatchResult}|null}

// GET /api/session/<id>/state →
{"session_id":"...","status":"running","snapshot":{Snapshot},"finished":false,"speed":1.0}

// GET /api/session/<id>/stream  (text/event-stream)
//   event: hello      data: {"session_id":"...","config":{MatchConfig}}
//   event: snapshot   data: {Snapshot}            // 约 30 Hz
//   event: round_end  data: {"round_index":0,"outcome":"a_out","points":[0,1],"reason":"..."}
//   event: match_end  data: {"result":{MatchResult}}
//   event: error      data: {"code":"internal","message":"..."}
//   event: ping       data: {}                    // 约 15 s 心跳（SSE 注释行亦可）

// POST /api/session/<id>/control  body {"action":"start|pause|resume|step|reset|speed","value":...}
//   → {"ok":true,"status":"running","speed":1.0}
// POST /api/session/<id>/input    body {"vx":0.5,"vy":0.0,"wz":0.3} → {"ok":true}

// GET /api/session/<id>/replay → Replay 对象（含 schema_version/config/frames/result/fps）
// GET /api/session/<id>/result → MatchResult 对象
// POST /api/session/<id>/export  body {"format":"json|gif|html"}
//   → {"ok":true,"url":"/exports/<file>","path":"C:/.../exports/<file>"}

// POST /api/tournament  body 见 §10.4 → {"tournament_id":"..."}
// GET /api/tournament/<id> →
{"tournament_id":"...","status":"running|done|error|cancelled",
 "progress":{"done":0,"total":42}, "result":{TournamentResult}|null,
 "report_url":"/api/tournament/<id>/report", "error":null}
// POST /api/tournament/<id>/cancel → {"ok":true}
// GET  /api/tournament/<id>/report → text/html（自包含报告）
// GET  /api/tournament/<id>/export?format=json|csv → 文件下载 content-disposition

// POST /api/bugfind  → {"bugfind_id":"..."}
// GET  /api/bugfind/<id> → {"bugfind_id":..,"status":..,"progress":{..},"report":{BugReport}|null,
//                            "report_url":"/api/bugfind/<id>/report","error":null}
```

- `Snapshot` 结构见 `lite3_arena/core/types.py`（`to_dict()`）；前端必须能容忍字段缺失（向前兼容）。
- 会话状态机：`ready → running ⇄ paused → match_end`；`reset` 回到 `ready`；`step` 仅在 paused/ready 下有效（推进一个控制周期）。
- SSE 每个连接独立队列，慢客户端丢帧不阻塞仿真；断线后前端重连并重新拉取 `/state`。

### 10.3 创建会话 body
```jsonc
{
  "arena": ArenaSpec | {"arena_id": "..."},
  "agents": [
    {"strategy": {"id": "hold_center", "params": {"aggression": 0.6}},
     "robot": "lite3_pro" | RobotProfile, "sensor": "realistic" | SensorProfile,
     "display_name": "A"},
    {"strategy": {"id": "feint_bait", "params": {}}, "sensor": "harsh", "display_name": "B"}
  ],
  "rules": RulesConfig, "spawn": SpawnConfig,
  "seed": 42, "backend": "planar" | "mujoco",
  "speed": 1.0                      // 回放倍速（0.25~8）
}
```

### 10.4 锦标赛 body
```jsonc
{
  "strategies": [{"id": "...", "params": {}, "display_name": "..."}, ...],
  "seeds_per_pair": 10,
  "arena_ids": ["square_3m", "lshape"],   // 为空则用默认场地池轮换
  "rules": RulesConfig, "sensor": "realistic" | SensorProfile | 逐个,
  "spawn": SpawnConfig,
  "max_workers": 0,                       // 0 = 自动（CPU 核数-1）
  "save_replays": false,                  // true 时保存每场回放（注意磁盘）
  "seed_base": 1000
}
```

### 10.5 前端页面（5 个视图，单页切换）
1. **对战**：Canvas 俯视图（场地/危险带/两狗/朝向/FOV 扇形/轨迹/事件）；顶部比分板、回合/计时；底部控制（开始/暂停/单步/重置/倍速/后端/种子）；调试叠加开关（真实位姿 vs 认知位姿、FOV、碰撞圈、指标实时值）；右侧事件流。
2. **场地**：预设列表 + 自定义多边形编辑器（拖拽顶点、加点/删点、校验简单多边形、缩放/平移、网格）；显示面积/周长/内切圆半径；保存到 arena 库；A/B 出生点拖动（可选）。
3. **策略实验室**：A/B 策略选择、参数滑条（由 schema 自动生成）、预设加载/保存、机器人档案与感知档案选择（A/B 可不同）、规则参数、场地选择、种子；"用此配置开战"。
4. **锦标赛**：策略多选（含参数配置）、种子数、场地池、感知难度、并行度；进度条；结果：Elo 排行、胜率矩阵热力图（点击可看该对阵的样本回放）、结局分布堆叠条、指标柱状图、下载报告/JSON/CSV。
5. **回放/分析**：会话回放或从结果打开；时间轴拖动、播放、逐帧、事件跳转；慢动作；导出 GIF/HTML；显示该场指标与判定原因。
6. （可选标签）**缺陷搜索**：选受害策略 + 对手池 + 场景变化维度，运行后列出最差场景、失败类型占比，点击载入回放。

前端要求：纯 vanilla JS（无外部 CDN 依赖，可离线）；深色主题；中文界面；使用 `devicePixelRatio` 适配高分屏；SSE 断线自动重连；布局在 1366×768 与 1920×1080 下都可用；不使用框架；代码分文件（`app.js` 主逻辑、`views/*.js` 可选、`styles.css`）。

---

## 11. MuJoCo 物理后端（可选，加分项）

目的：①用官方 Lite3 MJCF 做**参数标定**（用真物理测出平面模型该用的加速度/转向/刹车距离）；②提供 3D 可视化与"真物理"对局模式（摔倒=移动失效）；③验证平面模型与真物理在典型策略上的定性一致性。
- 资产：官方 MJCF 复制到 `assets/lite3_mjcf/`（`Lite3.xml` + `meshes/`），保留来源与说明。用脚本生成"两只狗 + 不规则围栏 + 地面"的 scene（不能有重名 body/geom/mesh/joint/actuator；建议用 ElementTree 程序化加前缀后合成，或 Mujoco MjSpec）。
- 控制：实现 `DynamicsBackend`；内部用基于 IK 的 trot 步态控制器跟踪 `(vx, vy, wz)` 指令（PD 到位；含姿态稳定）。若控制器无法覆盖横移/原地转，文档明确能力边界，策略动作仍会裁剪。
- 标定：`python -m lite3_arena mujoco calibrate` 输出 `data/mujoco_calibration.json`（最大加速度、最大转向角速度、1 m/s 急停距离、最大可持续 vx 等），并给出建议的 `RobotProfile` 数值。
- 可视化：验证 Windows 下离屏渲染（`mujoco.Renderer` + 隐藏 GLFW 窗口）是否可行：可行则 Web 端 `backend=mujoco` 时提供 `/api/session/<id>/frame.jpg` 帧流（JPEG，≥15 fps），前端切换为 3D 画面；不可行则提供本地 `python -m lite3_arena mujoco view` 交互窗口，Web 端禁选并说明。
- 失败即降级：所有 MuJoCo 代码必须 `try import mujoco` 优雅降级；`planar` 后端在没有 mujoco 的环境完全可用。

---

## 11.5 引擎 / 后端 / 分析层 / CLI 的精确 API 契约（并行开发用）

### 11.5.1 `core/match.py`（CORE 实现）

```python
class MatchEngine:
    def __init__(self, config: MatchConfig) -> None: ...
    def reset(self) -> Snapshot: ...
    def step(self) -> Snapshot: ...          # 推进一个物理步 dt
    def run(self, on_snapshot: Callable[[Snapshot], None] | None = None,
            max_steps: int | None = None) -> MatchResult: ...
    def snapshot(self) -> Snapshot: ...
    @property strategies(self) -> tuple[Strategy, Strategy]: ...
    @property dogs(self) -> tuple[DogState, DogState]: ...
    @property result(self) -> MatchResult | None: ...
    @property finished(self) -> bool: ...
    def build_replay(self) -> Replay: ...

def make_engine(config: MatchConfig) -> MatchEngine: ...      # 工厂（按 config.backend 选择后端）
def load_match_config(path: str | Path) -> MatchConfig: ...   # json/yaml 场景文件
```

- `step()` 语义：固定推进 `config.dt`；内部在控制周期（`round(1/control_hz/dt)` 步）调用两只狗策略；回合结束/比赛结束时置 `status` 与事件；`finished=True` 后继续调用 `step()` 不得再改变结果（幂等）。
- `Snapshot.events` = **本次 step 新增的事件**；`Snapshot.status ∈ {"ready","running","paused","round_end","match_end"}`（引擎自身不产生 "paused"，该值仅由 Web 层包装使用；引擎核心只会用 ready/running/round_end/match_end，也可忽略 paused）。
- 策略异常隔离：`act()` 抛异常 → 该步动作按 `Action()`（全零）处理，记录 `type="strategy_error"` 事件并 `logging.warning`；同一狗连续异常 >5 次 → 该狗 `mobility_ok=False`（按移动失效判负），回合结束后重置计数。对局不得因策略异常崩溃。
- 帧采样：按 `viz_hz` 在主循环内采样 `FrameRecord`；碰撞/越界等关键事件必须把**事件发生的物理步**补录一帧（即使不在采样边界）。
- `build_replay()` 在 `finished` 后调用，返回含全部帧+结果的 `Replay`；`MatchResult.replay_id` 由上层（CLI/Web）填写或保存时生成。

### 11.5.2 `core/dynamics.py`（CORE 实现，MUJOCO 对接）

```python
class DynamicsBackend(Protocol):
    def reset(self, config: MatchConfig,
              initial_poses: tuple[tuple[float, float, float], tuple[float, float, float]],
              rng: Any) -> None: ...
    def step(self, commands: tuple[Action, Action], dt: float) -> None: ...
    @property
    def dogs(self) -> tuple[DogState, ...]: ...
    def contact_pairs(self) -> tuple[tuple[int, int], ...]: ...   # 本步接触的狗对
    def close(self) -> None: ...

def create_backend(config: MatchConfig) -> DynamicsBackend:
    # "planar" -> PlanarDynamics(config)
    # "mujoco" -> 延迟 import lite3_arena.mujoco.backend.MuJoCoDynamics(config)
```

- 后端负责：执行延迟/死区/饱和/一阶动力学（Planar）或步态控制+物理（MuJoCo）、接触检测；**不负责**边界判负、计分、感知（这些在 engine/rules/sensors）。
- MuJoCo 后端契约：类 `MuJoCoDynamics`，构造 `MuJoCoDynamics(config: MatchConfig)`；`reset(config, initial_poses, rng)`；`step(commands, dt)` 内做 500 Hz 物理子步（`dt=0.01` → 5 子步）；`dogs` 中 `mobility_ok=False` 表示摔倒/翻倒；`joint_pos` 填 12 关节角；`contact_pairs()` 返回两狗碰撞体接触对（地面/自身接触不算）。不得抛未捕获异常；导入失败时 `create_backend("mujoco")` 抛 `RuntimeError("mujoco 不可用: ...")`，Web/CLI 负责降级提示。
- 后端只能 import `lite3_arena.core.types` / `lite3_arena.core.geometry` 等公开模块，不得 import `core.match`。

### 11.5.3 `core/profiles.py` + `core/arenas.py`（CORE 实现，Web/CLI 依赖）

```python
# profiles.py
ROBOT_PRESETS: dict[str, RobotProfile]      # 见附录 B
SENSOR_PRESETS: dict[str, SensorProfile]
RULES_PRESETS: dict[str, RulesConfig]
SPAWN_PRESETS: dict[str, SpawnConfig]
def get_robot(name_or_dict: str | dict) -> RobotProfile
def get_sensor(name_or_dict) -> SensorProfile
def get_rules(name_or_dict)  -> RulesConfig
def get_spawn(name_or_dict)  -> SpawnConfig
def presets_meta() -> dict   # 给 /api/meta 用：{"robots":[...],"sensors":[...],"rules":[...],"spawns":[...]}

# arenas.py
ARENA_PRESETS: list[ArenaSpec]              # 附录 B 至少 10 个
def list_arenas() -> list[ArenaSpec]        # 预设 + data/arenas/*.json（用户场地）
def get_arena(arena_id: str) -> ArenaSpec   # 找不到抛 KeyError
def save_arena(arena: ArenaSpec) -> ArenaSpec   # 写 data/arenas/<id>.json；用户场地 id 前缀 "user_"
def delete_arena(arena_id: str) -> None          # 仅允许 user_
def default_arena_pool() -> list[ArenaSpec]
```

### 11.5.4 `core/replay.py`（CORE 实现）

```python
def save_replay(replay: Replay, path: str | Path | None = None) -> Path
def load_replay(path: str | Path) -> Replay
def replay_dir() -> Path                      # results/replays/
def save_replay_auto(replay: Replay) -> Path  # 自动命名 <timestamp>_<id>.json
def export_replay_html(replay: Replay, path: str | Path) -> Path   # 自包含 HTML 回放（可双击打开）
def export_replay_gif(replay: Replay, path: str | Path, width: int = 1280,
                      height: int = 900, fps: int = 20) -> Path     # Pillow 逐帧绘制
```

### 11.5.5 `analysis/tournament.py`（ANALYSIS 实现，Web/CLI 依赖）

```python
@dataclass
class TournamentConfig:
    strategies: tuple[StrategySpec, ...]
    arena_ids: tuple[str, ...] = ()          # 空 = 默认场地池轮换
    seeds_per_pair: int = 10
    rules: RulesConfig | str = "official_corrected"
    sensors: tuple[SensorProfile | str, ...] = ("realistic",)  # 每个策略可不同（按索引循环）
    spawn: SpawnConfig | str = "symmetric"
    seed_base: int = 1000
    max_workers: int = 0                     # 0 = min(cpu-1, 8)
    save_replays: bool = False
    out_dir: str = ""                        # 结果输出目录（CLI 填）

@dataclass
class TournamentResult:
    schema_version: str
    config: dict
    matches: tuple[dict, ...]                # 每场 MatchResult 摘要（扁平 dict）
    ratings: dict[str, dict]                 # {strategy_key: {elo, wins, losses, draws, matches, ...}}
    matrix: dict[str, dict[str, dict]]       # {a: {b: {"wins","losses","draws","win_rate"}}}
    per_strategy: dict[str, dict]            # 聚合指标
    replay_ids: tuple[str, ...]
    elapsed_s: float
    out_dir: str
    def to_dict(self) -> dict: ...

def run_tournament(cfg: TournamentConfig,
                   progress: Callable[[int, int], None] | None = None,
                   is_cancelled: Callable[[], bool] | None = None) -> TournamentResult:
    """Windows 多进程: 真实对局在 `multiprocessing.get_context("spawn").Pool` 中跑；
    必须在 `if __name__ == "__main__"` 保护下由主进程调用（CLI 已保证）。
    progress(done, total) 每完成一场回调一次。"""

def tournament_config_from_dict(d: dict) -> TournamentConfig: ...

# bugfinder.py
@dataclass
class BugFindConfig: ...
@dataclass
class BugReport: ...
def find_bugs(cfg: BugFindConfig, progress=None, is_cancelled=None) -> BugReport: ...
```

报告与导出（`analysis/report.py`）：
```python
def write_report(result: TournamentResult, out_dir: str | Path) -> Path   # report.html + summary.csv + matches.csv + result.json
def load_tournament_result(path: str | Path) -> TournamentResult
```
- `report.html` 自包含（内嵌 SVG/PNG base64，不发外部请求），中文。
- `TournamentResult` 必须可 `to_dict()` JSON 序列化，供 Web 直接渲染。

### 11.5.6 CLI（Lead 实现，CLI 依赖以上全部）

```
python -m lite3_arena app       [--host 127.0.0.1] [--port 8765] [--no-browser]
python -m lite3_arena match     --a <id[:k=v,...]> --b <id[:k=v,...]> --arena <id>
                                [--seed N] [--sensor ideal|realistic|harsh]
                                [--rules <preset|json>] [--spawn <preset|json>]
                                [--backend planar|mujoco] [--rounds N]
                                [--out results/...] [--gif] [--html] [--quiet]
python -m lite3_arena tournament --config <yaml|json> [--seeds N] [--out <dir>]
                                [--workers N] [--progress-file <path>] [--save-replays]
python -m lite3_arena bugfind   --victim <strategy> [--opponents a,b] [--seeds N]
                                [--out <dir>] [--progress-file <path>]
python -m lite3_arena replay    <replay.json> [--gif <path>] [--html <path>] [--json <path>]
python -m lite3_arena report    <tournament_result.json> [--out <dir>]
python -m lite3_arena list      [strategies|arenas|presets|all]
python -m lite3_arena selftest  [--quick]
python -m lite3_arena bench     [--matches N]
python -m lite3_arena mujoco    calibrate|view|bench
```

- `--a/--b` 参数语法：`策略id` 或 `策略id:参数1=值,参数2=值`；值按 schema 类型自动转换。
- `tournament/bugfind` 必须支持 `--progress-file`：写 JSON `{"done":n,"total":m,"status":"running|done|error","error":null|str}`，供 Web 子进程轮询。
- 所有命令退出码：0 成功，1 用户错误，2 环境错误（缺依赖等）。

## 12. 目录与文件所有权（并行写作用）

> 所有路径相对项目根 `C:/Users/25504/Documents/lite3-arena-lab/`。**不要修改别人 scope 的文件**；需要接口变更先给 Lead 发消息。

| 所有者 | Scope |
|---|---|
| **Lead(root)** | `pyproject.toml` `requirements.txt` `README.md` `run_app.bat` `run_tests.bat` `.gitignore` `lite3_arena/__init__.py` `lite3_arena/__main__.py` `lite3_arena/cli.py` `lite3_arena/core/types.py` `lite3_arena/strategies/base.py` `lite3_arena/strategies/__init__.py` `tests/test_integration.py` `docs/DESIGN.md` `docs/用户手册.md` `docs/规则与计分说明.md` `docs/架构说明.md` `docs/验收报告.md` `scripts/`（保留）`assets/reference/`（recon 产物） |
| **CORE** | `lite3_arena/core/`（除 types.py）`data/arenas/*.json`（预设场地生成）`tests/test_core_*.py` `docs/物理模型与场地说明.md` |
| **STRAT** | `lite3_arena/strategies/`（除 base.py/__init__.py）`plugins/strategies/` `tests/test_strategies_*.py` `docs/策略开发指南.md` |
| **ANALYSIS** | `lite3_arena/analysis/` `tests/test_analysis_*.py` `docs/实验与锦标赛使用说明.md` |
| **WEB-BE** | `lite3_arena/web/`（除 `static/`）`tests/test_web_*.py` `docs/WebAPI说明.md` |
| **WEB-FE** | `lite3_arena/web/static/` `tests/test_frontend_smoke.py`（可选）`docs/界面使用说明.md`（截图放 `docs/images/`） |
| **MUJOCO** | `lite3_arena/mujoco/` `assets/lite3_mjcf/` `data/mujoco_calibration.json` `tests/test_mujoco_*.py` `docs/MuJoCo标定与3D说明.md` |

---

## 13. 依赖与环境

- Python **3.12**（已建 `.venv`，见 `scripts/setup_env.sh`）。
- 运行依赖：`numpy`、`pyyaml`；导出/报告：`matplotlib`、`pillow`；测试：`pytest`。
- 可选：`mujoco`（MuJoCo 后端）；不需要 torch/无 GPU 依赖也能完整运行所有核心功能。
- 代码风格：仅标准库 + 上述依赖；`from __future__ import annotations`；类型注解；中文 docstring 可接受。禁止引入 Web 框架（用 stdlib），禁止前端 CDN 依赖。
- Windows 注意：路径用 `pathlib`；不要假设 POSIX；子进程/多进程用 `spawn`；中文输出用 UTF-8（`sys.stdout.reconfigure(encoding="utf-8")` 或设置环境变量）。

---

## 14. 并行开发任务与验收标准

| 任务 | 负责人 | 依赖 | 验收（必须自测通过） |
|---|---|---|---|
| M0 骨架/契约 | Lead | — | 目录、types.py、base.py、venv、git、本文档 |
| M1 核心引擎 | CORE | M0 | `pytest tests/test_core_*.py` 全绿；determinism 20 次一致；`python -m lite3_arena selftest-core` 通过；arenas 预设 ≥8 个；`docs/物理模型与场地说明.md` |
| M2 策略库 | STRAT | M0（types/base） | 14 个内置策略可创建、参数校验、跑完一整场不报错；策略参数 schema 齐全；插件加载测试；`docs/策略开发指南.md`（含 30 行可复制模板） |
| M3 分析与锦标赛 | ANALYSIS | M1 | 小规模锦标赛（3 策略×2 种子）跑通；Elo 合理（强策略 > 弱策略）；报告 HTML 生成；bugfinder 能输出失败场景；测试全绿 |
| M4 Web 后端 | WEB-BE | M1/M2/M3 | `pytest tests/test_web_*.py`；curl 全 API 冒烟；SSE 流有帧；对局可开始/暂停/结束；锦标赛异步任务完成 |
| M5 Web 前端 | WEB-FE | M4 API 契约 | 5 个视图全部可用；能编辑不规则场地并保存；调参后开战；实时观战；回放拖动；锦标赛表格/热力图/报告链接；截图 ≤ 1920 宽；`docs/界面使用说明.md` |
| M6 MuJoCo | MUJOCO | M0/M1 | 双狗场景编译成功；控制器 5000 步无 NaN；标定 JSON 输出；离屏渲染可行性结论+证据；降级逻辑；`docs/MuJoCo标定与3D说明.md` |
| M7 集成/QA | Lead | 全部 | `pytest` 全绿；`run_app.bat` 一键启动；真实浏览器打开跑通对局+锦标赛+回放+报告；README/用户手册完成；示例结果入库；最终验收报告 |

---

## 15. 里程碑顺序与集成纪律

1. Lead 冻结 `types.py`、`strategies/base.py`、`cli.py` 骨架、Web API 契约（本文）→ 创建团队任务并 spawn 各 owner。
2. CORE 先交 geometry/dynamics/sensors/rules/match 的最小可用版本（不要求 MuJoCo）；STRAT/ANALYSIS 可并行基于契约开发，用 `DummyBackend`/自造假数据写单测。
3. WEB-BE 在 M1 最小版本可用后接入真实 engine；WEB-FE 先做静态页面 + mock 数据，再接 API。
4. Lead 每完成一个里程碑跑一次 `pytest` + `python -m lite3_arena selftest`，git commit 快照。
5. 所有跨模块改动由 Lead 在集成时统一处理；owner 不得改他人文件；接口歧义发消息给 Lead。
6. 最终交付前必须：全新 venv 按 `requirements.txt` 安装 → 跑通 `run_tests.bat` → 启动 app 用浏览器实测 → 生成 1 份锦标赛报告、2 个回放（含 GIF）→ 更新 README 截图。

---

## 16. 交付清单（最终给用户）
- 可运行软件：`run_app.bat`（自动建 venv/装依赖/启动 Web UI），浏览器内完成全部操作。
- 命令行走廊：`python -m lite3_arena match|tournament|replay|report|bugfind|selftest|bench`。
- 场地库（≥8 个不规则预设 + 编辑器自定义），策略库（≥14 个基线 + 插件模板），规则/感知/机器人档案可调。
- 文档：README、用户手册（含截图）、规则与计分说明、策略开发指南、实验说明、物理模型说明、MuJoCo 说明、WebAPI 说明、验收报告。
- 示例实验结果：1 份锦标赛报告、若干回放/GIF、基准性能数据。
- （加分）MuJoCo 3D 可视化与标定报告。

---

## 附录 A：坐标与几何约定速查
- 世界系：+x 右，+y 上，角度从 +x 逆时针。
- 机体速度：`vx` 沿机体前进方向，`vy` 沿机体左侧；`v_world = R(θ) @ [vx, vy]`。
- 场地：CCW 简单多边形，内部在左侧；`polygon` 首尾不重复。
- 胶囊体：`p0=pos-hl*dir(θ)`, `p1=pos+hl*dir(θ)`, 半径 `r`。
- 回合/比赛状态机：`idle → running → round_end → inter_round → running → ... → match_end`。

## 附录 B：预设档案
- Robot：`lite3_factory`（**默认**，原厂步态 + SDK 速度指令上限）、`lite3_pro`（自定义步态假设档，vx_max=1.0/wz=2.0）、`lite3_sdk`（严格 SDK 限幅）、`lite3_fast`（激进实验）、`lite3_slow`（对照组）。
- Sensor：`ideal`、`realistic`（默认）、`harsh`。
- Rules：`official_corrected`（默认：fault + body + 3×45s + draw）、`experiment_push`（push 模式，允许推挤）。
- Spawn：`symmetric`（默认）、`random`、`fixed`、`near_edge`。
- Arena 预设（至少）：`square_3m`、`square_4m`、`circle_4m`、`octagon_5m`、`rect_5x3`、`lshape`、`hourglass`、`dumbbell`、`star6`、`polygon6_irregular`。

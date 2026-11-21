# Lite3 MuJoCo 物理后端 · 标定与 3D 可视化说明（M6）

> ⚠️ **重要（2026-11-21 更正）**：本后端驱动狗运动的 IK-trot 控制器是我方一次**失败的自研步态尝试**，
> **不是比赛机器狗使用的原厂步态**。因此本后端仅用于 **3D 渲染/观感/答辩演示**；
> 其标定结果（`data/mujoco_calibration.json` 的 suggested profile）**不代表原厂步态/真机能力**，
> 不能作为机器人能力或战术物理可行性的依据。备赛训练请用 `planar` + `lite3_factory`（原厂步态）档案，
> 详见 `docs/备赛训练与步态说明.md`。

> 模块：`lite3_arena.mujoco`　资产：`assets/lite3_mjcf/`　标定：`data/mujoco_calibration.json`
> 环境：Windows 11 + Python 3.12 + **mujoco 4.0.1**（本机 CPU，无需 GPU）
> 关联契约：`docs/DESIGN.md` §11、§11.5.2、§14 M6

本文说明 MuJoCo 后端做了什么、怎么接入（`backend="mujoco"`）、能力边界、标定
方法与实测结果、离屏渲染可行性结论，以及已知限制。

---

## 1. 概览与入口

| 能力 | 入口 | 说明 |
|---|---|---|
| 双狗场景合成 | `lite3_arena.mujoco.scene.build_two_dog_model(arena)` | 官方 Lite3 MJCF × 2 + 不规则围栏 + 地面/光照/相机；缓存编译结果 |
| 步态控制器 | `lite3_arena.mujoco.controller.TrotGaitController` | 基于 IK 的 trot，跟踪 `(vx, vy, wz)`；内部 500 Hz |
| 物理后端 | `lite3_arena.mujoco.backend.MuJoCoDynamics(config)` | 实现 `DynamicsBackend` 协议（DESIGN §11.5.2） |
| 标定 | `python -m lite3_arena mujoco calibrate` / `calibrate.run_calibration()` | 写 `data/mujoco_calibration.json` |
| 吞吐基准 | `python -m lite3_arena mujoco bench` / `calibrate.run_bench()` | 双狗真实物理的 steps/s、实时倍率 |
| 离屏渲染验证 | `python -m lite3_arena.mujoco render --smoke` / `render.smoke_test()` | Windows 隐藏 GL 上下文出图（结论：**可行**） |
| **3D 展示渲染** | `python -m lite3_arena mujoco render` / `render.run_render()` | 用 MuJoCo 真物理导出双狗对局 **showcase.gif**（960×540/160 帧/≈3.8 MB）+ 关键帧 + 元数据 |
| 本地 3D 观看 | `python -m lite3_arena mujoco view` / `view.main()` | `mujoco.viewer.launch_passive` + 键盘控制 A 狗 |
| 场景/模型摘要 | `python -m lite3_arena.mujoco info` | JSON 摘要（nq/nu/质量/两狗映射） |

**优雅降级**：`lite3_arena.mujoco` 顶层模块在无 `mujoco` 环境仍可 import；只有
真正构造 `MuJoCoDynamics` / 调用场景/渲染函数时抛
`RuntimeError("mujoco 不可用: ...")`。默认 `backend="planar"` 完全不受影响；
`core.dynamics.create_backend("mujoco")` 会把导入/构造异常统一包装成上述
`RuntimeError`，供 Web/CLI 降级提示。

---

## 2. 模型与资产（`assets/lite3_mjcf/`）

### 2.1 来源与许可

- 上游：`https://github.com/DeepRoboticsLab/deep_robotics_model` 的 `Lite3/mjcf/`
  （`Lite3.xml` + 4 个 STL：`hip/shank/thigh/torso.STL`，共 3.4 MB）。
- **许可证：BSD 3-Clause License，Copyright (c) 2024, DeepRoboticsLab**，
  全文见 `assets/lite3_mjcf/LICENSE.txt`。
- 原始文件**未修改**；双狗前缀、围栏、灯光、碰撞掩码等全部在运行时程序化生成。
- 复制进项目内的原因：原始路径含全角字符「｜」，MuJoCo 的 C++ 层无法打开
  含非 ASCII 的绝对路径；项目内 ASCII 路径 + 编译时临时 `chdir` 到模型目录，
  彻底规避该坑（详见 `assets/lite3_mjcf/README.md`）。

### 2.2 官方模型关键参数（实测）

| 项 | 值 |
|---|---|
| 总质量（单狗） | **11.9376 kg** |
| nq / nv / nu | 19 / 18 / 12（6 自由基座 + 12 关节，12 个**力矩**电机） |
| 关节顺序 | FL, FR, HL, HR × (HipX, HipY, Knee)，与 SDK/URDF 一致，无需重排 |
| 关节限位 | HipX ±0.523、HipY [-2.67, 0.314]、Knee [0.524, 2.792] rad |
| 标称站立 | HipX=0、HipY=-0.80、Knee=+1.40 rad → 足端下沉 0.31276 m，基座高 ≈0.335 m |
| 物理步长 | 0.002 s（500 Hz，与 Game1 MJX 训练/部署一致） |
| 官方碰撞几何 | `contype=0, conaffinity=1`（**两狗默认互穿**，必须改掩码） |

---

## 3. 双狗场景合成（`scene.py`）

### 3.1 命名空间化

用 `xml.etree.ElementTree` 把官方单狗子树复制两份，分别加 `a_` / `b_` 前缀：

- **name**：body、geom、mesh、joint（含 freejoint）、actuator、site、camera、sensor
  全部前缀化；未命名的 `accelerometer`/`gyro` 补名为 `a_accelerometer` 等；
- **引用同步修正**：`geom@mesh`、`actuator@joint`、`sensor@site/objname`、
  `contact@body1/body2`、`body@childclass`（default class 共享，不前缀）；
- **mesh 复用**：两套 mesh 资产指向同一份 `meshes/*.STL` 文件（MuJoCo 会各自编译，
  内存代价 3.4 MB 可接受），保留官方 `scale="1 -1 1"` 等属性；
- **视觉材质**：A 狗蓝、B 狗红（便于 3D 区分）；碰撞几何沿用官方 `collision` class。

生成的完整 MJCF 可由 `build_scene_xml(arena)` 得到（调试/测试用），
`build_two_dog_model()` 在 ASCII 模型目录下用 `MjModel.from_xml_string` 编译并按
`(arena.id, polygon, 墙参数, 碰撞模式, 时间步)` 缓存（首次 ≈0.1 s）。

### 3.2 场地围栏与地面

- 场地来自 `ArenaSpec.polygon`（CCW 简单多边形）。每条边生成一段**薄 box 墙**：
  沿边方向长度 = 边长 + 墙厚（封闭转角缝隙），厚 0.06 m，**高 0.35 m**（可配
  0.3~0.5），中心向外偏移半个墙厚使内表面与多边形边界对齐。
- 地面：平面，尺寸 `max(6, 0.5·场地跨度+3)` m，摩擦 `μ=0.9`；足端碰撞 class 摩擦
  同步 0.9（MuJoCo 取两 geom 逐元素最大 → 有效 μ≈0.9，满足 DESIGN 要求的 0.8~1.0）。
- 光照：主方向光 + 补光；相机：`arena_camera`（斜俯视全景）、`top_camera`（顶视），
  以及两狗各自的 `front_camera`/`side_camera`（原模型自带）。
- `home` keyframe：两狗站立姿态 + 分开的默认位姿，供渲染/查看器直接使用。
- 由多边形生成墙的函数 `polygon_walls()` 可单独测试（L 形/五边形等不规则场地均有测试）。

### 3.3 狗-狗碰撞（关键坑，已解决）

官方碰撞几何 `contype=0/conaffinity=1` 使两只狗**永远互相穿过**；且 MuJoCo 的
`geom_contype` 在 `compile()` 之后修改对"狗-狗"不生效，必须在编译前设置。
场景合成时给两只狗设置**互补掩码**：

| 对象 | contype | conaffinity | 结果 |
|---|---|---|---|
| 狗 A 碰撞 geom | 1 | 4 | A↔A 不碰（1&4=0），A↔B 碰（1&1=1） |
| 狗 B 碰撞 geom | 4 | 1 | B↔B 不碰，B↔A 碰 |
| 地面 / 墙 | 1 | 1 | 与两只狗都碰 |

**碰撞模式**（`collision_mode`）：

- `"torso_feet"`（默认）：只保留**躯干 mesh + 4 个足端球**碰撞。官方 `shank` mesh
  实际包含足端球（两者同时触地），保留全部 mesh 会造成 4 点/足的接触噪声并显著
  变慢；`torso_feet` 与 recon 报告对 Game 2 的建议一致，狗-狗碰撞仍由躯干 mesh 负责。
- `"full"`：保留官方全部 17 个碰撞 mesh/狗（保真对照/实验用，ngeom 49→73）。

**实测**（`tests/test_mujoco_scene.py`）：两狗躯干重叠 0.25 m 时可检测到狗-狗接触；
同一只狗的连杆不会自碰撞。编译结果：**nq=38, nv=36, nu=24, nbody=35,
ngeom=49（torso_feet）/73（full）, 总质量 23.8752 kg**。

---

## 4. 步态控制器（`controller.py`）

### 4.1 结构

```
(vx,vy,wz) 指令 ──> 能力包络/限速(backend) ──> 速度闭环 P ──> 触地点参考足端轨迹(4×3)
                                              │
                                              └──> 2 连杆 + HipX 外摆 IK ──> 12 关节目标角
                                                                             │
                     关节空间 PD：τ = kp⊙(q_des−q) − kd⊙q̇ ，按 τ_peak 截断 <──┘
```

- **底层 PD**：`kp=[35,45,60]×4`、`kd=[1,1.5,2]×4`、峰值力矩 `[24,24,36] N·m`
  沿用 Game1 已验证值；但实测发现**手工 IK 步态需要更硬的关节位置跟踪**（Game1 是
  RL 策略在小幅动作空间内），因此默认再加 `kp_scale=2.0`、`kd_scale=1.0`
  （即 kp=[70,90,120]），**力矩峰值不变**（仍是硬件/训练限幅）。标定 JSON 中同时
  记录标称 Game1 增益与缩放系数，便于对照。
- **运动学**（从 MJCF 推导）：大腿 `L1=0.20 m`、小腿 `L2=0.21012 m`、足端球
  `r=0.022 m`、HipX→HipY 侧向偏移 `0.09735 m`、髋关节 x=±0.1745 / y=±0.062。
  逆解：先在 y-z 平面求 HipX 外摆角，再在腿平面 2 连杆解 HipY/Knee
  （`leg_inverse_kinematics` / `leg_forward_kinematics`，工作空间内往返误差 <1e-15）。
- **trot 相位**：对角腿同相（FL+HR 一组，FR+HL 一组，相差 0.5 周期），
  步频 2 Hz、支撑相占空比 0.6、抬腿 0.06 m（均可调）。
- **足端轨迹（触地点参考）**：支撑相足端在**机体系**按
  `(−vx_eff + wz·y, −vy_eff − wz·x)` 积分后退（对应世界系踩住不动）；离地时按
  Raibert 规则计算下一落点（名义点 + 半个支撑相行程），摆动相用**三次 Hermite**
  （位置+速度在离地与触地两端连续，触地足速≈支撑相速度，减小冲击）；
  抬腿用 `sin²` 曲线（触地竖直速度=0）。站立起步时有 0.12 s 足端速度斜坡。
- **速度闭环**：`v_eff = cmd + k·(cmd − 实测机体速度)`（`kvx=0.5, kvy=0.5,
  kwz=1.5`），用 MuJoCo 真值测量（后端内部使用，不涉及感知）。
- **姿态稳定（默认开启）**：用基座四元数求 roll/pitch、用 IMU 角速度求角速度，
  按"腿长差动"给四条腿叠加足端 dz 修正（`k_roll=k_pitch=0.30,
  kd_roll=kd_pitch=0.03`，单项限幅 9 cm）。这条对"持续前进 + 航向微调"类指令
  很关键：实测无姿态反馈时俯仰会缓慢漂移最终侧翻，开启后 45 s 全回合摔倒率从
  3/27 降到 **1/27**。
- **启停**：零指令持续 0.12 s 后停止相位推进，足端目标指数收敛到四腿站立位
  （四脚支撑），因此"急停/零指令"是稳定站立而不是冻结摆动腿。
- **安全**：所有输入/输出 `nan_to_num`、关节限位、力矩峰值、足端行程限幅
  （前后 ±0.17 m、左右 ±0.12 m、偏航弧长 ±0.25 rad）；5000 步（10 s 仿真）测试
  无 NaN、不摔。

### 4.2 能力边界（实测，详见 §6 标定）

- 前进：可持续 **≈0.6 m/s**（0.5 指令跟踪 84%，0.8 指令仍能到 0.64 m/s ≈80%），
  0.8 m/s 以上姿态波动增大；后退 **≈0.4 m/s**（−0.6 指令实测 −0.54）。
- 转向：原地角速度 **≈1.0~1.1 rad/s**（0.8 指令跟踪 87%），转向位置漂移小
  （1.3~3.9 cm）；急停时航向漂移 ≈9°。
- 横移：**≈0.2 m/s**（0.2 指令跟踪 81%，0.3 指令实测 0.27 m/s 但侧向漂移增大）。
- 组合指令（高速+大横移+大转向同时）能力更弱；后端用"能力包络"按比例收缩，
  并叠加姿态保护（见 §5.2）。
- 与平面模型 `RobotProfile` 默认值（vx_max=1.2, wz_max=2.6）相比仍偏低；
  这正是 DESIGN 说的"若控制器无法覆盖，文档明确能力边界，策略动作仍会裁剪"。

### 4.3 与 RL 训练环境的差异

Game1 的 `lite3_env.py` 用同一 MJCF + 同一 PD/力矩限幅训练策略（46 维观测、
500 Hz、decimation=10）。本控制器不是 RL 策略，而是**解析式 IK 步态**：
响应慢一些、能力低一些，但无需 checkpoint、可解释、可标定，适合作为"真物理
校验/可视化后端"。若未来要提升，可把训练好的策略接进来替换 `TrotGaitController.update`。

---

## 5. 后端契约（`backend.py`）

### 5.1 `MuJoCoDynamics`（实现 DESIGN §11.5.2 协议）

```python
class MuJoCoDynamics:
    def __init__(self, config: MatchConfig) -> None
    def reset(self, config, initial_poses, rng) -> None
    def step(self, commands: tuple[Action, Action], dt: float) -> None
    @property
    def dogs(self) -> tuple[DogState, DogState]
    def contact_pairs(self) -> tuple[tuple[int, int], ...]
    def close(self) -> None
```

- **构造**：按 `config.arena` 编译/缓存双狗场景，创建 `MjData` 与两只狗各自的
  `TrotGaitController`；预计算两狗 qpos/qvel/actuator 地址与 geom→dog 映射。
  额外可读 `config.backend_options`（`physics_dt`, `wall_height`,
  `collision_mode`, `settle_seconds`, `gait`, 能力包络/限速/姿态保护参数等）。
- **reset**：写两只狗 freejoint 的 qpos（x, y, heading, 站高 0.3348 m）与 12 个
  标称关节角，速度清零、控制器 reset、`mj_forward`；默认再做 **0.4 s 零指令
  站立预热**（`settle_seconds`，可配）——引擎 reset 后先让狗站稳，策略指令到达时
  不会"一边落地一边走"。预热对位置影响 <1 cm。
- **step**：内部 500 Hz 物理子步（`dt=0.01` → 5 步）：每子步对两只狗做
  指令裁剪 → 能力包络 → 速率限制 → 姿态保护 → 步态控制器 → PD 力矩 → `mj_step`；
  子步全部结束后统一做接触扫描与 DogState 更新。
- **dogs**：`pos`/`heading` 来自 freejoint qpos；`vel_body` 由世界系线速度经
  旋转矩阵转机体系；`yaw_rate` 为世界系角速度 z；`joint_pos` 为 12 关节角
  （顺序 FL/FR/HL/HR × HipX/HipY/Knee）；`contact` 为本步是否与对方接触。
- **contact_pairs()**：遍历 `data.contact`，用预计算 geom→dog 映射过滤，
  只返回**两只狗之间**的接触对 `((0, 1),)`；地面/墙/自身接触不计。
- **mobility_ok（摔倒判定）**：基座高度 < **0.12 m** 或机体 z 轴与竖直夹角 > 66°
  （`up_z < 0.4`），且**持续 0.15 s** 才判 False（滤掉接触冲击/落地瞬态）；
  一旦判 False 在 reset 前保持，且此后指令清零。正常行走时最大瞬时倾角约 10~20°，
  不会误判。
- **close**：释放引用，之后再调用 reset/step 抛 `RuntimeError`。

### 5.2 指令处理（引擎 → 步态控制器）

策略输出的是平面模型语义的速度指令（最高 vx=1.2 m/s、wz=2.6 rad/s），而本控制器
能力有限，因此后端在内部依次做：

1. **RobotProfile 裁剪**（DESIGN 契约，引擎/后端都可做，这里双保险）；
2. **能力包络**：`cap_vx_forward=0.55`、`cap_vx_backward=0.35`、`cap_vy=0.18`、
   `cap_wz=1.1`（与标定结果一致、略保守）；组合指令按"最大归一化比例"等比收缩，
   避免同时要求高速+大横移+大转向；
3. **速率限制**：vx 3 m/s²、vy 2 m/s²、wz 5 rad/s²（模拟执行器爬升，把 50 Hz
   策略阶跃指令平滑给 500 Hz 控制器）；
4. **姿态保护**：roll/pitch 超过 14° 后线性衰减指令、超过 26° 指令清零，
   让四腿站立把机身拉回（"遇到大误差限幅"）。

> 这些参数都可用 `backend_options` 覆盖（标定时会放开包络/限速测量真实上限）。
> Web/CLI 的 `backend` 选择逻辑不需要改动：`core.dynamics.create_backend` 会延迟
> import 本类；不可用时抛 `RuntimeError("mujoco 不可用: ...")`。

### 5.3 性能（本机单线程 CPU）

| 场景 | 吞吐 | 实时倍率 |
|---|---|---|
| 后端 `step()`（双狗+围栏+步态控制器+接触扫描） | **≈670 engine steps/s**（5 s 仿真 0.75 s 墙钟） | **≈6.7× 实时** |
| 单次场景编译（缓存未命中） | ≈0.1 s | — |
| `reset`（含 0.4 s 站立预热） | ≈0.05 s | — |

45 s 一回合（4500 引擎步 + 策略计算）实测墙钟 **7~16 s**（本机 27 场平均 ≈9.9 s，视局势/接触量），满足单机对局/观战
需求（Web 端非实时严格同步，回放走 2D 俯视）。`data/mujoco_calibration.json` 中
`run_bench` 部分给出可复现的实测值。

---

## 6. 标定（`calibrate.py` → `data/mujoco_calibration.json`）

### 6.1 方法

在 10 m 大场地里，用**本后端 + 步态控制器**（放开能力包络/限速，保留姿态保护）
执行一系列**分离的**测试段，只观测 A 狗（B 狗放远处站立），从 MuJoCo 真值状态
统计：

| 测试 | 指令 | 统计量 |
|---|---|---|
| 站立稳定性 | 0 | 平均基座高度、最大倾角、漂移、mobility_ok |
| 起步加速 | `vx=0.7` 1.2 s | 平滑速度峰值加速度、稳态速度、一阶时间常数 |
| 急停 | 0，1.2 s | 进速、停止时间、停止距离/路径长度、最大减速度、航向漂移 |
| 速度跟踪 | vx ∈ {0.2,0.35,0.5,0.65,0.8} ×1.4 s | 稳态速度、跟踪率、平均误差、侧向漂移、是否摔倒 |
| 后退 | vx ∈ {−0.3,−0.6} | 同上 |
| 转向 | wz ∈ {0.4,0.8,1.2,1.6} ×1.6 s | 平均角速度、跟踪率、位置漂移、转弯半径、侧向漂移、角加速度 |
| 横移 | vy ∈ {0.1,0.2,0.3} ×1.4 s | 跟踪率、前进/航向漂移、横移起步加速度 |

一条命令可复现（约 5 s 墙钟）：

```bat
.venv\Scripts\python.exe -m lite3_arena mujoco calibrate
```

也支持 `run_calibration(quick=True)`（测试用，约 4 s）与自定义输出路径。
JSON 结构：`schema_version / created_at / engine / model / collision_mode /
controller / measurements / suggested_robot_profile / notes / elapsed_s`。
产物已入库：`data/mujoco_calibration.json`。

### 6.2 实测结果（摘要，完整数值见 JSON）

| 指标 | 实测 |
|---|---|
| 站立 | 基座高 **0.3233 m**，最大倾角 **0.33°**，2 s 漂移 ≈0（<1 mm） ✅ |
| 前进最大加速度 | **≈4.4 m/s²**（峰值，含接触冲击；指令限速放开） |
| 急停（进速 0.51 m/s） | 停止时间 0.64 s，**停止距离 0.217 m**（路径长 0.251 m），最大减速度 **≈6.4 m/s²**，航向漂移 8.9° |
| 速度跟踪 | 0.2→0.197 (99%)；0.35→0.332 (95%)；0.5→0.420 (84%)；**0.65→0.564 (87%)；0.8→0.639 (80%)** |
| 后退 | −0.3→−0.261 (87%)；−0.6→−0.542 (90%) |
| 转向 | 0.4→0.337 (84%)；0.8→0.698 (87%)；1.2→1.030 (86%)；1.6→1.080 (68%)；位置漂移 1.3~3.9 cm |
| 横移 | 0.1→0.080 (80%)；0.2→0.162 (81%)；0.3→0.270 (90%，侧向漂移略增) |
| 约束 | 双狗互撞可检测；站立/急停/低速行走不摔；27 场 45 s 策略对局仅 1 场物理摔倒 |

> 注意：`1.0 m/s` 急停距离一项——本控制器实际最大可持续 vx≈0.6 m/s，达不到
> 1.0 m/s；因此 JSON 里报告的是"目标 0.7 m/s 指令下进速 0.51 m/s 的实测停止距离
> 0.217 m"，并在 `notes` 中说明换算方式（按进速平方外推）。不伪造达不到的指标。

### 6.3 建议的 `RobotProfile`（`suggested_robot_profile`）

```jsonc
{
  "id": "lite3_pro", "name": "Lite3 Pro（MuJoCo 标定）",
  "mass_kg": 11.938, "body_length_m": 0.61, "body_width_m": 0.37,
  "vx_max": 0.6, "vx_min": -0.4, "vy_max": 0.2, "wz_max": 1.2,
  "a_forward_max": 4.35, "a_backward_max": 4.0, "a_lateral_max": 3.19,
  "alpha_max": 10.0, "vel_tau": 0.15, "yaw_tau": 0.1,
  "brake_decel": 5.99, "actuation_latency_s": 0.03, "command_deadband": 0.015
}
```

使用建议：**只把与 MuJoCo 后端配对时**用这份 profile（`agents[i].robot` 换成标定值），
这样平面/真物理两种后端的速度上限语义一致；默认平面后端现在用 `lite3_factory`（原厂步态）
（vx_max=1.2）以保持游戏节奏。`mass_kg` 是 MJCF 实测单狗质量（11.938 kg，
DESIGN 默认 12.9 kg 为名义值）。

---

## 7. 离屏渲染可行性结论（P2）

**结论：Windows 11 + MuJoCo 4.0.1 下可行，不需要可见窗口。**

- 方法：先创建 **`mujoco.GLContext(width, height)`**（隐藏 GL 上下文）并
  `make_current()`，再 `mujoco.Renderer(model, height, width)`；
  `renderer.update_scene(data, "arena_camera"); frame = renderer.render()`
  得到 `(H, W, 3) uint8` RGB 帧；Pillow 保存 PNG/JPEG。
- 实测（640×480，双狗+围栏场景）：首帧 ≈0.26 s（含上下文创建），
  **≈357 fps** 连续渲染；1280×720 亦可（模型 `visual/global offwidth/offheight=1280×720`）。
- 证据：`assets/lite3_mjcf/evidence/offscreen_render_frame.png`（蓝/红两狗+橙色
  围栏的真实渲染帧）与 `assets/lite3_mjcf/evidence/render_report.json`（fps/分辨率/
  RGB 统计）；本地复跑 `python -m lite3_arena.mujoco render` 会写
  `results/mujoco_render/`（首帧 PNG、末帧 JPEG、4 帧拼图、报告 JSON）。
- 备用方法（本机未使用）：`glfw.create_window(w, h, ..., visible=False)` +
  `mujoco.Renderer`；或本地交互 `mujoco.viewer.launch_passive`（见 §8）。
- **范围说明**：Web 前端 v1 继续用 2D 俯视 Canvas 渲染；`backend=mujoco` 只替换
  物理后端。离屏渲染证明"3D 帧流"技术上可行（≥15 fps 要求轻松满足），但按 Lead
  的范围收敛要求，本期**不做** Web 端 JPEG 帧流/3D 画面，仅保留离线截图能力与
  本地查看器。

### 7.1 3D 物理对局展示渲染（showcase GIF）

在离屏渲染可行性基础上，`render.py` 增加了 **`run_render()`**：用 MuJoCo **真物理**
（500 Hz，官方 Lite3 MJCF × 2 + IK-trot 步态控制器）驱动两只狗做一段脚本化对局，
逐帧隐藏 GL 上下文离屏渲染，用 Pillow 合成 GIF——这是"3D 效果"的交付证据之一。

```bat
:: 默认：8 s / 960×540 @ 20 fps / 160 帧，输出 results/mujoco_render/showcase.gif
.venv\Scripts\python.exe -m lite3_arena mujoco render
:: 等价函数调用（Lead 的 cli.py 里 mujoco render action 直接调用它，可无参）
.venv\Scripts\python.exe -c "from lite3_arena.mujoco.render import run_render; run_render()"
:: 离屏渲染冒烟测试（旧功能保留）
.venv\Scripts\python.exe -m lite3_arena.mujoco render --smoke
```

可选参数：`--out <目录>`、`--seconds 8`、`--fps 20`、`--width 960`、`--height 540`、
`--no-caption`（不叠加角标）、`--no-evidence`（不写 assets 证据帧）。
函数签名：`run_render(out_dir=None, seconds=8, width=960, height=540, fps=20, *,
verbose=True, caption=True, evidence=True, max_gif_bytes=8_000_000)`。

**脚本化的对局内容**（纯展示用途，不对应正式规则/计分）：两狗从相向而立开始 →
0.5~4.2 s 相向行走并错身（侧向间距 1.8 m）→ 4.6~7.0 s 各自反向绕圈 → 7.0~7.6 s
反向绕半圈 → 7.6 s 后急停、四腿站立。全程由步态控制器输出关节力矩，MuJoCo 真实
积分；两只狗都**不穿模、不摔倒、无接触**（展示"真实物理"，而非 2D 假动画）。

**产物**（默认 `results/mujoco_render/`，该目录被 .gitignore 忽略，可随时重跑）：

| 文件 | 说明 |
|---|---|
| `showcase.gif` | **960×540、160 帧、20 fps、8 s、≈3.8 MB（≤8 MB 上限）**，循环播放 |
| `frame_000.png` / `frame_053.png` / `frame_106.png` | 3 张关键帧（起始/错身/绕圈），960×540 RGB |
| `render_meta.json` | 尺寸/fps/帧数/总耗时/渲染 fps/物理推进倍率/GIF 体积与编码耗时/引擎版本/对局运动统计（最小间距、最大倾角、是否摔倒、接触步数）等 |
| `assets/lite3_mjcf/evidence/physics_render_frame.png` | 代表性证据帧（随仓库提交，中期绕圈画面） |
| `assets/lite3_mjcf/evidence/showcase.gif` | GIF 证据副本（`run_render` 自动同步；注意当前 `.gitignore` 的 `*.gif` 规则会忽略它，如需入库要由 Lead 调整 .gitignore 或把 GIF 放到允许路径） |

**实测（本机 Windows 11 + mujoco 4.0.1，`run_render()` 默认参数，两次运行）**：
- GIF 3.5~3.8 MB / 160 帧 / 960×540 / 20 fps，GIF 编码 ≈0.5 s（256 色，Pillow MEDIANCUT 量化）；
- 离屏渲染 **≈165~270 fps**（960×540，双狗+围栏；受机器负载影响），8 s 物理推进
  **4.0~7.1× 实时**；
- 整段导出墙钟 **≈8~13 s**（含场景编译/物理/渲染/GIF 编码），记录在
  `render_meta.json` 的 `total_elapsed_s`；
- 运动统计：最小间距 ≈1.08 m、最大倾角 ≈4.4°、无摔倒、无狗-狗接触。

**实现要点 / 限制**：
- 相机为"自由相机"逐帧脚本：跟踪两狗中点、依间距动态缩放（2.6~4.2 m）、
  方位角缓慢摆动，保证两只狗与围栏始终在画面内；
- MuJoCo 无 skybox 时远处背景为纯黑，`render.py` 做了**深色渐变背景替换**与
  左下角英文角标（避开中文字体缺失问题）；均为后处理，不影响物理；
- 展示脚本是**固定分镜**，不是策略对局，因此没有策略决策/感知/FOV 叠加；
  要输出真实策略对局，需要接 `core.match` 回放数据（当前范围未做）；
- GIF 体积超 `max_gif_bytes` 时会自动逐级降色（256→192→128→96→64），
  仍保证 ≤8 MB；无 Pillow 时无法导出 GIF（会抛清晰的 RuntimeError/ImportError）；
- 依赖 GL 环境：无 GPU/GL 的机器上 `run_render` 会返回 `ok=False` 与错误信息，
  不会崩溃；`--smoke` 冒烟测试用于先验证环境。

---

## 8. 本地 3D 查看器（P3）

```bat
.venv\Scripts\python.exe -m lite3_arena mujoco view
```

- 用 `mujoco.viewer.launch_passive(model, data)` 打开双狗场景（5 m 场地），
  相机跟踪 A 狗。
- 键盘：`W/S` 前进/后退、`A/D` 横移、`Q/E` 转向、`空格` 急停（四腿站立）、
  `R` 重置；B 狗始终站立。指令在松开按键后指数衰减到 0。
- 无图形环境时窗口创建失败会打印清晰错误并给出替代（离屏渲染 / 本机桌面运行），
  退出码 2，不影响其它功能。

---

## 9. 如何接入 `backend="mujoco"`

### 9.1 CLI / 代码

```bat
:: 对局（CLI 契约见 DESIGN §11.5.6）
.venv\Scripts\python.exe -m lite3_arena match --a hold_center --b keep_distance ^
    --arena square_3m --seed 1 --backend mujoco
```

```python
from lite3_arena.core.types import MatchConfig
from lite3_arena.core.dynamics import create_backend

backend = create_backend(config)      # config.backend == "mujoco"
backend.reset(config, initial_poses, rng)
for _ in range(4500):
    backend.step((action_a, action_b), config.dt)
    dogs = backend.dogs               # 真实状态（含 joint_pos）
    pairs = backend.contact_pairs()
backend.close()
```

- 引擎（`core/match.py`）负责边界/越界/计分/感知；本后端只负责物理、步态、
  接触检测与 `mobility_ok`。
- 一回合结束（含摔倒）后引擎会再次调用 `reset()`；`reset` 自带 0.4 s 站立预热。
- 若想换能力参数：`MatchConfig(backend_options={"cap_vx_forward": 0.45,
  "settle_seconds": 0.5, "gait": {"gait_hz": 1.8}}) `。
- 若想用标定后的能力语义：`AgentConfig(robot=RobotProfile(**calib["suggested_robot_profile"]))`。
- Web：`/api/meta` 可用 `lite3_arena.mujoco.available()` 判断是否允许选择
  `backend=mujoco`；不支持时应禁用该选项并提示。

### 9.2 后端集成验证（本机）

- `create_backend("mujoco")` → `MuJoCoDynamics` 正常；`reset/step/dogs(12 joint_pos)/
  contact_pairs/close` 全可用。
- 与 CORE `MatchEngine` 的端到端冒烟：`tests/test_mujoco_backend.py::test_engine_integration_smoke`
  以及 9 组策略对 × 3 种子的 45 s 全回合矩阵（见 §10）。
- 提前暴露并修复的集成问题：**策略 50 Hz 激进指令 + 无站立预热**会导致开局约
  1 s 内摔倒；已通过"reset 0.4 s 站立预热 + 指令速率限制 + 能力包络 +
  轻度姿态反馈 + 姿态保护 + mobility_ok 迟滞"解决。
- 45 s 全回合集成矩阵（9 组策略对 × 3 seed，square_3m，均带 CORE 引擎完整
  规则/感知）：**26/27 回合未发生物理摔倒**（多数回合被越界/碰撞/超时正常
  判定结束），平均墙钟 ≈9.9 s/回合。`hold_center vs keep_distance`（Lead
  报告的起始摔倒场景）全部 3 个 seed 跑满 45 s 不摔。

---

## 10. 测试与复现

```bat
:: 全部 MuJoCo 测试（无 GPU，约 16 s）
.venv\Scripts\python.exe -m pytest tests/test_mujoco_*.py -q
```

| 文件 | 覆盖 |
|---|---|
| `test_mujoco_scene.py` | 编译/统计（nq=38, nu=24, 质量 23.875 kg）、双 freejoint、前缀唯一性、mesh/joint/actuator/sensor 引用、围栏数量、keyframe 站位、狗-狗碰撞掩码、full 模式、缓存、默认场地 |
| `test_mujoco_controller.py` | IK/FK 往返 <1e-15、标称姿态一致性、工作空间裁剪、PD 限幅/NaN、四元数工具、**5000 步无 NaN + 站立稳定**、前进/转向/横移方向正确、急停稳定、非法输入鲁棒 |
| `test_mujoco_backend.py` | 构造/reset/step/dogs/contact_pairs/close、模拟步数/时间、狗-狗接触检测、`mobility_ok` 摔倒判定、未 reset 报错、close 后报错、换场地重建、超大/NaN 指令、性能冒烟、无 mujoco 降级、`create_backend("mujoco")`、MatchEngine 端到端冒烟 |
| `test_mujoco_calibration.py` | 标定 JSON 结构/无 NaN、建议 RobotProfile 可直接构造且数值有限、默认 `data/mujoco_calibration.json` 已生成、bench 冒烟 |
| `test_mujoco_render.py` | 离屏渲染报告结构/fps/非空帧（无 GL 环境时 skip 并记录原因） |

无 `mujoco` 的环境：所有测试 `pytest.importorskip("mujoco")` 自动 skip，
`planar` 后端的测试与功能不受影响。

---

## 11. 已知限制与后续可做

1. **能力偏低**：解析式 trot 在高速/大转向/组合指令下能力明显低于平面模型和
   Game1 的 RL 策略（最大 vx≈0.5、wz≈1.0、vy≈0.2）。Web/CLI 选择 `mujoco` 时
   应提示"物理更真实但更慢、动作更笨重"。若要提升，可接入训练好的 RL 策略。
2. **不建模的不完美因素**：未模拟指令延迟队列的精确时序（用速率限制近似）、
   关节摩擦/间隙、电机热/电压限制、地面不平整；`body_length/width` 沿用设计值。
3. **摔倒后不自动爬起**：`mobility_ok=False` 后回合即结束（按规则），
   后端不做自恢复。
4. **双狗物理推挤**：`contact_mode="fault"` 时回合在接触即结束；`"push"` 实验
   模式下 MuJoCo 会真实推挤，但两狗互相卡住/翻倒可能发生，属真物理预期。
5. **性能**：单线程 ≈7.5× 实时；45 s 回合墙钟 7~16 s。若要实时 1× 观战/批量
   实验，仍需默认 `planar` 后端（MuJoCo 适合校验/可视化）。
6. **碰撞模式默认 `torso_feet`**：为性能与接触质量牺牲了小腿/髋部 mesh 碰撞；
   需要保真时用 `collision_mode="full"`。
7. **离屏渲染**：已验证可行，但 Web 端本期未接 3D 帧流（范围收敛），
   本地/离线截图与查看器可用。

---

## 12. 交付物清单（本任务）

| 路径 | 内容 |
|---|---|
| `assets/lite3_mjcf/` | 官方 Lite3 XML + meshes + `LICENSE.txt`（BSD-3）+ README + 渲染证据（`evidence/offscreen_render_frame.png`、3D 展示证据帧 `evidence/physics_render_frame.png`） |
| `lite3_arena/mujoco/scene.py` | 双狗 + 不规则围栏 + 地面/光照/相机场景合成（缓存、碰撞掩码、两种碰撞模式、模型映射） |
| `lite3_arena/mujoco/controller.py` | 运动学 IK + trot 步态 + PD 力矩 + 姿态/速度反馈 + 启停/安全限幅 |
| `lite3_arena/mujoco/backend.py` | `MuJoCoDynamics` 契约实现（500 Hz 子步、指令裁剪/限速/能力包络/姿态保护、接触检测、摔倒判定、降级） |
| `lite3_arena/mujoco/calibrate.py` | 标定 + bench + 建议 RobotProfile（CLI/函数） |
| `lite3_arena/mujoco/render.py` | 离屏渲染可行性（GLContext + Renderer）+ **3D 物理对局展示渲染 `run_render()`**（导出 showcase GIF/关键帧/元数据） |
| `lite3_arena/mujoco/view.py` | 本地交互 3D 查看器（键盘控制 A 狗） |
| `lite3_arena/mujoco/{__init__,__main__}.py` | 对外导出 / 子命令入口 |
| `data/mujoco_calibration.json` | 标定输出（已生成，可复跑） |
| `tests/test_mujoco_*.py` | 5 个测试文件 / 40 个用例，全部通过（≈16 s，无 GPU） |
| `docs/MuJoCo标定与3D说明.md` | 本文档 |

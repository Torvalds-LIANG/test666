# Lite3 机器狗对抗策略仿真平台（Game 2 Strategy Lab）

> 为 **AIE1901 Game 2** 定制的 1v1 对抗策略仿真与实验软件：把两只 Lite3 级四足机器狗放进不规则场地，
> 让它们按各自的算法互相"逼出界"、同时避免碰撞；支持**实时观战、策略调参、批量锦标赛、缺陷搜索、回放分析**。
> 全部功能在本机 CPU 上离线运行（可选 MuJoCo 物理后端），不依赖 AIStation / 云服务。

![对战界面：两只 Lite3 在 ≈Φ5 m 场地内对抗](docs/images/ui_match.png)

![3D 视角：官方 Lite3 网格 + 12 自由度真实关节（MuJoCo 物理后端）](docs/images/ui_3d_real.png)

> 更多界面截图见 [`docs/界面使用说明.md`](docs/界面使用说明.md)（含 3D 观战章节）；3D 技术细节见 [`docs/3D渲染说明.md`](docs/3D渲染说明.md)。

![状态](https://img.shields.io/badge/status-active-brightgreen) ![python](https://img.shields.io/badge/python-3.12-blue) ![license](https://img.shields.io/badge/license-MIT-green)

---

## 1. 这是什么，能做什么

Game 2 更正后的规则是"各用一套算法，把对方逼出界、且不能撞到对方；碰撞则双方都不得分；场地可以是不规则的、但赛前已知"。
这个软件把规则工程化，提供：

- 🥊 **可配置的 1v1 对局仿真**：两只 Lite3 级机器人（胶囊体运动学 + 标定过的速度/加速度/转向/执行延迟模型）；
  不规则多边形场地（凸/凹）；越界、碰撞、超时、摔倒等判定与计分；回合制比赛。
- 🧠 **策略插件化**：策略 = 实现 `act(obs) -> Action` 的 Python 类，输出真机同款速度指令 `(vx, vy, wz)`；
  内置 **14 个基线策略**（守中/控距/环绕/压迫/佯攻诱骗/驱赶/边界防守/绕后/镜像/随机/过度反应/ PID / 状态机 / 键盘真人），
  支持参数 schema（GUI 自动生成滑条）与用户插件目录。
- 👁 **感知不完美模型**：前向相机 FOV/量程/检出延迟/位置噪声、里程计漂移、陀螺零偏、执行延迟/死区——
  这里是"卡对方 bug"的土壤；可切换 ideal / realistic / harsh，也可 A/B 分别设置（做鲁棒性对比）。
- 🖥 **本地 Web 界面**：浏览器内完成放置机器狗、编辑不规则场地、选择与调参策略、实时观战（调试叠加 FOV/认知位姿/边界危险带/轨迹）、回放、锦标赛看板。
- 🧬 **策略分级 + 训练赛报告重做（v1.5）**：28 个自主策略按 **优秀 10 / 陪练 10 / 淘汰 8** 分级（`lite3_arena/strategies/catalog.py`），策略选择、策略实验室、锦标赛、训练赛与报告统一显示「优秀/陪练/淘汰」彩色徽章并支持按分级筛选；训练赛报告升级为锦标赛同款视觉（实验配置、策略清单与完整描述、总览卡片、期望得分图、训练者×被训练者热力图），所有宽表加横向滚动容器，**训练者数据按不同被训练者拆分**（新增 `trainers_by_trainee.csv`），不再混算合计；**v1.5.1 起训练赛也支持规则预设、回合数与单回合时长覆盖**；v1.5.2 修复锦标赛报告 Elo 排行“平均得分”列与 Elo 95% CI 的口径错误；v1.5.3 统一锦标赛/训练赛/缺陷搜索的算法池与显示名（排除真人遥控 human）；v1.5.4 支持大结果锦标赛（result_summary.json，Web 不再因加载 1GB+ JSON 而 OOM）；v1.5.5 支持从服务重启后的历史结果恢复（历史下拉/`?task=<id>`）。
- 🧹 **正式备赛版（v1.4）**：策略描述在策略卡/锦标赛结果/导出报告/CSV 中完整展示；策略实验室多参数布局修复（20+ 参数不再被遮挡）；Web 异步任务用 Windows Job Object 管理，关闭控制台/服务异常退出不再残留 CLI/worker 进程，启动时自动回收旧孤儿任务（`python scripts/cleanup_orphan_tasks.py` 可手动清理）。
- 🏟️ **统一尺度的场地库（v1.3）**：10 个预设场地（正方形/六边形/圆形/八边形/长方形/L 形/沙漏/哑铃/六角星/不规则六边形）**面积统一≈直径 5 m 圆（≈19.63 m²）**，只改变形状、不改变大小；
  锦标赛支持 **「每个场地分别打」**（每对在每个场地各打 N 场）与 **自定义回合数/单回合时长（超时）**，并提供 14 策略×10 场地×300 场的大规模实验模板。
- 🧊 **真 3D 视角（v1.1）**：three.js + 官方 Lite3 STL 网格 + 12 自由度真实关节骨架实时渲染；`backend=mujoco` 时显示该物理引擎里的关节/基座姿态（**注意：其内置步态是我方失败的自研方案，非原厂步态，仅用于 3D 观感，不能作为能力依据**）；平面后端用 IK 运动学步态演示；支持相机轨道/跟随、阴影、3D 场地/FOV/轨迹。另提供 MuJoCo 3D 渲染导出（`mujoco render`，示例 [docs/images/mujoco_3d_showcase.gif](docs/images/mujoco_3d_showcase.gif)）。详见 `docs/3D渲染说明.md`。
- 🏆 **批量实验**：多策略 × 多种子 × 多场地 × 多感知难度的锦标赛；Elo 排行、胜率矩阵、结局分布、指标图表、
  自包含 HTML 报告（可离线分享）。
- 🎯 **训练赛**：分别选择训练者与被训练者；每个被训练者与所有训练者、所有被训练者
  （含自己）对练，训练者之间不打；自对弈只做稳定性分析、不计入得分/排名。
  训练者表现按**每个被训练者**分组统计（同一训练者对 A/B 学员分别计分），并支持分级筛选与描述展示。
- 🐞 **缺陷搜索**：针对某个策略自动搜索种子/场地/初始条件/感知难度，找出最容易被"卡 bug"的失败场景并给出回放。
- 🎞 **回放与导出**：JSON 回放、自包含 HTML 回放、GIF 动图。
- 🧪 **可复现**：同配置 + 同种子 → 完全一致的结果；几十个单元测试覆盖几何/动力学/感知/规则/引擎/分析/Web。

可选的 **MuJoCo 物理后端**：用官方 Lite3 MJCF 模型在真物理里跑（双狗 + 围栏 + 地面），用于参数标定、
3D 可视化与"摔倒/极限动作"的物理校验；不装也完全不影响核心功能。

---

## 2. 快速开始

### 2.1 一键启动（推荐）

双击项目根目录的 **`run_app.bat`**：
首次运行会自动创建 `.venv` 并安装依赖，然后启动本地 Web 服务并打开浏览器。
关闭命令行窗口即退出。

> 若双击后窗口一闪而过/没反应：说明系统 `cmd` 解析脚本异常（旧版脚本曾因 LF 换行出现此问题，已修复）。
> 可改为：在项目目录地址栏输入 `cmd` 回车后执行 `run_app.bat`，或直接运行
> `.venv\Scripts\python.exe -m lite3_arena app`。详见用户手册 FAQ。

也可手动：

```bat
cd /d C:\Users\25504\Documents\lite3-arena-lab
run_app.bat
```

### 2.2 手动命令

```bash
cd C:/Users/25504/Documents/lite3-arena-lab
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m lite3_arena app          # 打开 http://127.0.0.1:8765
```

> 需要 Python 3.11+（本机已验证 Python 3.12.10 / Windows 11）。

### 2.3 测试

双击 **`run_tests.bat`**，或：

```bash
.venv/Scripts/python.exe -m pytest tests -q
.venv/Scripts/python.exe -m lite3_arena selftest
```

---

## 3. 命令行速览

```bash
# 环境自检
python -m lite3_arena doctor
python -m lite3_arena list all

# 跑一场：A=守中 打 B=佯攻诱骗，3 回合，保存回放
python -m lite3_arena match --a hold_center --b "feint_bait:aggression=0.8" ^
       --arena square_3m --seed 42 --gif results/demo.gif

# 批量锦标赛（配置见 data/scenarios/）
python -m lite3_arena tournament --config data/scenarios/quick_tournament.yaml --out results/tournaments/demo

# 训练赛：训练者/被训练者对练（自对弈不计分）
python -m lite3_arena training --config data/scenarios/training_template.yaml --out results/trainings/demo

# 缺陷搜索：找出 hold_center 最容易输的场景
python -m lite3_arena bugfind --victim hold_center --seeds 30 --out results/bugfind/hold_center

# 回放导出
python -m lite3_arena replay results/replays/xxx.json --gif out.gif --html out.html

# 性能基准
python -m lite3_arena bench --matches 8
```

---

## 4. 目录结构

```
lite3-arena-lab/
├── run_app.bat / run_tests.bat          一键启动 / 测试
├── lite3_arena/
│   ├── cli.py                           命令行入口（app/match/tournament/bugfind/...）
│   ├── core/                            ★ 仿真核心（契约 types.py + 几何/动力学/感知/规则/引擎/回放）
│   ├── strategies/                      ★ 策略框架与内置策略（含陪练/策略2.0/3.0）
│   ├── analysis/                        锦标赛 / Elo / 指标 / 报告 / 缺陷搜索
│   ├── web/                             本地 Web 服务（stdlib HTTP+SSE）与前端 static/
│   └── mujoco/                          可选 MuJoCo 物理后端 / 标定 / 3D
├── data/
│   ├── arenas/                          场地库（预设 + 用户自定义）
│   └── scenarios/                       实验/锦标赛配置示例
├── plugins/strategies/                  ★ 放你自己的策略（自动加载）
├── assets/                              Lite3 MJCF 模型等
├── docs/                                设计/规则/用户手册/策略指南/实验说明/API/验收
├── results/                             回放、报告、基准输出
└── tests/                               单元测试
```

---

## 5. 示例结果与截图

运行 `scripts/generate_examples.py` 会在 `results/demo/` 生成一套完整示例（本次已生成，可直接查看）：

- **锦标赛报告**：`results/demo/tournament/report.html`（8 策略 × 5 种子 × 4 场地，140 场对局；自包含 HTML，含 Elo 排行、胜率矩阵热力图、结局分布、指标图、明细与回放链接）
- **展示对局**：`results/demo/showcase.gif`（带中文标注的动图）、`results/demo/showcase.html`（自包含回放页）、`results/demo/match/match_result.json`
- **缺陷搜索**：`results/demo/bugfind/bug_report.{json,html}`（对 `hold_center` 的 270 场场景扫描：找出它最容易被 `herd_edge` 逼出界的场景 + 最差 12 场回放）
- **验收证据**：`results/_accept/`（37 项端到端检查 JSON/日志/junit/截图）、`results/smoke_tournament_real/`、`results/bugfind_demo/`

界面截图见 [`docs/images/`](docs/images/)：
- 2D：对战/场地/策略实验室/锦标赛/回放/缺陷搜索（`ui_*.png`）
- 3D：`ui_3d_mock.png`（Mock）、`ui_3d_real.png`（真实 MuJoCo 物理关节）、`ui_3d_real_planar.png`（真实 planar）、`ui_3d_replay.png`（3D 回放）
- MuJoCo 真物理 3D 渲染：`mujoco_3d_frame.png` / `mujoco_3d_showcase.gif`（`python -m lite3_arena mujoco render` 导出）

> 🌐 浏览器直达 3D：`http://127.0.0.1:8765/?view3d=1#match`（真实后端自动开赛可加 `&autostart=1`；Mock 演示 `?mock=1&view3d=1#match`）。

## 6. 文档索引

| 文档 | 内容 |
|---|---|
| [docs/用户手册.md](docs/用户手册.md) | 从零上手：概念、典型工作流、参数建议、FAQ（**推荐从这里开始**） |
| [docs/界面使用说明.md](docs/界面使用说明.md) | Web 界面逐页使用说明（含 8 张截图） |
| [docs/规则与计分说明.md](docs/规则与计分说明.md) | 规则工程化：判定优先级、三种边界模式、计分/回合/比赛、可配置项与假设 |
| [docs/策略开发指南.md](docs/策略开发指南.md) | 30 行写一个策略、参数 schema、内置策略风格、调试、确定性、插件目录 |
| [docs/策略分级说明.md](docs/策略分级说明.md) | **v1.5 策略分级**：优秀 10 / 陪练 10 / 淘汰 8、分级依据、UI/报告使用方式与修改入口 |
| [docs/物理模型与场地说明.md](docs/物理模型与场地说明.md) | 平面动力学参数来源与标定、场地格式、确定性 |
| [docs/3D渲染说明.md](docs/3D渲染说明.md) | 3D 渲染管线：官方 STL/12DOF 骨架、FK 与 MuJoCo 对拍、两种 3D 模式、相机/降级/性能 |
| [docs/架构说明.md](docs/架构说明.md) | 模块分层、数据流、扩展点、测试地图 |
| [docs/WebAPI说明.md](docs/WebAPI说明.md) | REST/SSE API 契约与示例 |
| [docs/MuJoCo标定与3D说明.md](docs/MuJoCo标定与3D说明.md) | MuJoCo 后端、步态控制器、标定结果、3D 可视化 |
| [docs/备赛训练与步态说明.md](docs/备赛训练与步态说明.md) | **备赛训练主文档**：原厂步态 + 自写策略、`lite3_factory` 档案、训练流程、标定清单、MuJoCo 误用警告 |
| [docs/实验与锦标赛使用说明.md](docs/实验与锦标赛使用说明.md) | 锦标赛参数、`arena_mode`、自定义规则、大规模实验（14 策略×10 场地×300 场）建议 |
| [docs/真机迁移说明.md](docs/真机迁移说明.md) | 策略→Lite3 实机：UDP 速度指令映射、感知对齐、标定流程、安全清单 |
| [docs/资料调研_Lite3资产.md](docs/recon/01_lite3_assets.md) | 本机 Lite3 资料与 Game1 经验调研（规格/接口/MuJoCo/RL/实测数据） |
| [docs/资料调研_Game2课程镜像.md](docs/recon/02_game2_image.md) | 课程镜像静态分析：官方只提供训练脚手架，无对抗仿真/规则 |
| [docs/DESIGN.md](docs/DESIGN.md) | 完整设计文档（接口契约、并行开发规范） |
| [docs/验收报告.md](docs/验收报告.md) | 最终验收：环境、574 项测试、性能实测、示例结果、已知限制 |
| [docs/验收报告.md](docs/验收报告.md) | 最终验收：环境、测试、实测数据、限制 |

---

## 7. 硬件与环境说明

- 开发/运行机：Windows 11，AMD 12 核，64 GB RAM，RTX 5070 Laptop 8 GB（GPU 非必需）。
- 核心仿真为纯 CPU（numpy），单场 30~60 秒仿真通常 1~3 秒内跑完，适合批量实验。
- MuJoCo 物理后端为可选增强：安装 `mujoco` 后可用；不装则自动降级（Web 界面会禁用该选项）。
  **用途仅限 3D 观感/演示**：其内置步态是我方失败的自研方案（非原厂），不用于策略评估/能力标定（见 `docs/备赛训练与步态说明.md`）。
- 不依赖 AIStation / HPC / 云；不需要联网（pip 安装依赖除外）。

---

## 8. Game 2 背景与定位

- Game 2 初版规则（轮流指定目标、头槌命中、被击中方闪避）已被**更正规则**取代：没有攻防回合，
  双方各跑一套算法，目标是把对方逼出边界、且不撞到对方；碰撞则双方都不得分。
- **课程方没有提供官方对抗仿真**：我们静态分析了课程镜像 `game2-student:0.2.8`（8 GB docker 归档），
  里面只有 PPO 训练脚手架 + 一个单智能体 2D 跟随示例（`FollowEnv`）+ 策略工件格式
  （`policy.zip` / `config.json` / `metrics.json`），**没有 Lite3 模型、对抗环境、场地、规则或评测 harness**，
  并且镜像自己写明"在赛制明确后补充 Lite3 物理仿真"。因此**场地、双狗规则、观测/动作空间、对手策略、
  评分与真机部署契约都由本平台自定义并文档化**（详见 `docs/recon/02_game2_image.md`）。
- 本软件的定位是**策略对抗仿真与实验工具**，不是参赛算法本身，也不包含真机部署驱动。
  **比赛机器狗的移动由原厂步态执行**，我方只写上层策略；策略输出 `(vx, vy, wz)` 与真机速度指令接口同构，
  备赛请用默认档案 `lite3_factory`（原厂步态 + SDK 速度指令上限），详见 `docs/备赛训练与步态说明.md`。
- "卡 bug"在本平台上的具体含义：利用对手的感知盲区（FOV/延迟/噪声）、定位漂移、控制延迟、
  过度反应/振荡、边界判断失误等弱点，骗其出界或诱其碰撞。
- 本机 Game1（100m 竞速）资料提供的真机事实：UDP 速度指令上限 1.0 m/s / 横移 0.5 m/s / 偏航 1.5 rad/s，
  轴指令有死区（最小可动 ≈0.2 m/s），指令 ≥20 Hz、250 ms 断流自动停；真机只实测过 0.2/0.3 m/s 两档。
  本平台的默认机器人档案是"合理假设 + 可配置"，比赛前应按实机标定（详见 `docs/物理模型与场地说明.md`）。

> ⚠️ 规则以赛事组织方最终版本为准；本平台的规则参数全部可配置，见 `docs/规则与计分说明.md`。

---

## 9. 致谢与来源

- Lite3 官方 MJCF/STL 模型：`DeepRoboticsLab/deep_robotics_model`（MuJoCo 格式，详见 `assets/lite3_mjcf/README.md`；Web 3D 使用官方 STL 网格）。
- Web 3D 渲染：[three.js](https://threejs.org/) r160.1（MIT，离线内置，许可证见 `lite3_arena/web/static/js/lib/THREE_LICENSE.txt`）。
- 本机 Game 1（100m 竞速）开发资料：`C:/Users/25504/Desktop/Lite3/`（运动学/步态/部署经验被用于参数标定与设计参考）。
- 课程资料：AIE1901 Game 2 Student Guide（AIStation 工作流）。

## 10. 许可证

MIT（代码）；第三方模型/资料遵循其原始许可。

# Lite3 官方 MuJoCo 模型资产（assets/lite3_mjcf/）

本目录是**官方 Lite3 MJCF 模型**的项目内副本，供 `lite3_arena.mujoco`（MuJoCo
物理后端 / 双狗场景合成 / 标定 / 3D 可视化）使用。

复制到项目内有两个原因：

1. **路径 ASCII 化**：原始模型在本机位于
   `C:/Users/25504/Desktop/Lite3/04_Dev Environment ｜ 开发环境/sim/models/Lite3/`，
   目录名含全角字符「｜」（U+FF5C）；MuJoCo 的 C++ 层**无法打开含非 ASCII 的
   绝对路径**（会报 `Error opening file`）。项目内路径全 ASCII，`from_xml_path`
   可直接使用；同时 `scene.py` 编译场景时仍会临时 `chdir` 到本目录，
   保证即使项目被复制到含中文的路径下、用相对 `meshes/...` 也能加载。
2. **可复现**：平台交付不依赖本机 Desktop 上的外部资料。

## 来源

| 项 | 值 |
|---|---|
| 上游仓库 | `https://github.com/DeepRoboticsLab/deep_robotics_model` |
| 上游路径 | `Lite3/mjcf/`（`Lite3.xml` + `meshes/{hip,shank,thigh,torso}.STL`） |
| 本机来源 | `04_Dev Environment ｜ 开发环境/sim/models/Lite3/`（官方仓库副本） |
| 许可证 | **BSD 3-Clause License**，Copyright (c) 2024, DeepRoboticsLab（见同目录 `LICENSE.txt`） |
| 修改情况 | **原始文件未修改**（`Lite3.xml`、4 个 STL 与上游一致）。程序化改造（双狗前缀、围栏、灯光、碰撞掩码等）全部在运行时由 `lite3_arena/mujoco/scene.py` 完成，不落盘修改本目录文件。 |

`assets/lite3_mjcf/evidence/` 下是离屏渲染可行性证据（本机实测，见
`render_report.json`）：`offscreen_render_frame.png` 为 640×480 一帧
（蓝/红两狗 + 橙色围栏）。

## 文件

```
assets/lite3_mjcf/
├── Lite3.xml           # 官方单狗 MJCF（12 力矩电机，总质量 11.94 kg）
├── LICENSE.txt         # 上游 BSD 3-Clause 许可证
├── meshes/             # 4 个 STL（hip/shank/thigh/torso，共 3.4 MB）
│   ├── hip.STL
│   ├── shank.STL
│   ├── thigh.STL
│   └── torso.STL
├── evidence/           # 离屏渲染证据（本项目生成）
│   ├── offscreen_render_frame.png
│   └── render_report.json
└── README.md           # 本文件
```

## 关于模型本身的要点（与官方一致）

- **12 个执行器都是力矩 `motor`**（`ctrlrange=±30`，场景合成时按 Game1 标定的
  峰值力矩收紧为 HipX/HipY ±24 N·m、Knee ±36 N·m），所以必须外接 PD 控制器，
  不能直接给关节角。
- 总质量 **11.9376 kg**（单狗），基座高 ≈0.335 m，物理步长 0.002 s（500 Hz）。
- 关节顺序 **FL, FR, HL, HR × (HipX, HipY, Knee)**，与官方 SDK/URDF 完全一致，
  执行器顺序相同，不需要重排。
- 标称站立姿态：HipX=0、HipY=-0.80、Knee=+1.40 rad（官方 `sim_lite3.py` 标定）。
- 官方 `Lite3.xml` 的碰撞几何是 `contype=0, conaffinity=1`：**两只狗默认会互相
  穿过**。`scene.py` 在编译前给两只狗设置互补碰撞掩码（a: `1/4`、b: `4/1`），
  保持"自身不互撞"的同时让狗-狗接触可被检测。

## 场景合成（不修改本目录文件）

```python
from lite3_arena.mujoco.scene import build_two_dog_model, default_arena
model = build_two_dog_model(default_arena())   # 2 狗 + 围栏 + 地面/灯光/相机
```

生成场景的细节、碰撞模式（默认 `torso_feet`：躯干 mesh + 4 足端球；可选
`full` 保留官方全部碰撞 mesh）与双狗前缀命名约定见
`docs/MuJoCo标定与3D说明.md`。

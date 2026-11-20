# AIE1901 Game 2 课程镜像静态分析（`game2-student:0.2.8`）

> **分析对象**：`C:/Users/25504/Downloads/10.27.130.24_5000_other_game2-student-122090466_0.2.8.tar`
> （docker save 归档，8,588,323,328 B ≈ 8.0 GiB；镜像 tag `10.27.130.24:5000/other/game2-student-122090466:0.2.8`；配置摘要 `a3801df52667…0a85.json`；镜像内 `created: 2025-10-15T17:24:23Z`）
>
> **分析方式**：Python `tarfile` 以 `r:`（可 seek）模式打开外层归档，把每个 `layer.tar` 当作可 seek 的子文件再以 `r:` 模式打开（`tarfile._FileInFile`），因此可以只读 tar 头、按需仅解出指定成员；**未解压 `/opt/conda`，未运行镜像内任何二进制/脚本，未联网**。脚本见 `assets/tools/recon/00_manifest.py` … `04_followups.py`。
>
> **分析时间/证据强度**：2026-11-21，纯静态阅读。已对 9 个课程层做全量成员列举（8,964 + 8 + 2 + 20 + 3 + 157 + 5 + 2 + 3 项）、全量文本提取与关键词检索、无 whiteout 检查；第 5 节「没有官方对抗仿真」的结论对**本镜像**是确定的。
>
> **一句话结论**：这个镜像**不是 Lite3 对抗仿真环境**，而是一套「训练脚手架 + 单智能体 2D PPO 示例 + 课程千问/AI 助手 + AiStation/SSH 平台适配」学生镜像。镜像自己写明「在赛制明确后，补充 Lite3 物理仿真和跨随机种子评估」，**截至 0.2.8 课程方尚未提供官方对抗仿真、场地、规则或评测 harness**；这部分必须由我们（以及课程后续版本）自己定义。

---

## 0. 结论速览（TL;DR）

1. **没有官方 Lite3 环境/模型/仿真器**：全部 9 个课程层中没有 URDF/XML 机器人模型、没有 MuJoCo/Isaac/PyBullet 依赖、没有 Lite3 SDK、没有 `/opt/game2` 之外的仿真代码；`/workspace` 是空目录。
2. **没有 Game 2 对抗规则/场地/评分文件**：没有任务书、规则、场地尺寸、评测脚本、比赛 harness、示例工程。`arena`/`collision`/`out_of_bounds` 只出现在内置 2D 示例里，是单智能体跟随时用的边界/近距标志。
3. **唯一的官方环境是 `FollowEnv`（单智能体 2D 运动学跟踪）**：5 维观测、2 维归一化「前进+转向」动作、方形场地（`arena=3.0`）、跟踪一个沿椭圆运动的虚拟目标；目标距离 0.35 m 视为 `collision`、`|x|` 或 `|y| ≥ 3.0` 视为 `out_of_bounds`、连续 30 步保持 0.9 m 跟随且朝向对齐视为 `success`。它是「上层速度策略」的占位示例，**与 Lite3 动力学/接触/双狗无关**。
4. **课程真正提供的「契约」是训练产物三件套**：`policy.zip`（Stable-Baselines3 2.7.0 PPO zip）、`config.json`（严格 3 字段 `seed`/`total_timesteps`/`follow_distance`）、`metrics.json`（`episodes` + `success_rate`/`collision_rate`/`out_of_bounds_rate`）。这三件套 + `info` 字典三键（`success`/`collision`/`out_of_bounds`）最值得对齐。
5. **训练栈固定**：Python 3.11（由 vendored `.so` 的 `cpython-311` ABI 判定）、PyTorch 2.9.0 + CUDA 12.8.1（基础镜像）、gymnasium 1.2.0、stable-baselines3 2.7.0、numpy 2.2.6、pandas 2.2.3、matplotlib 3.10.3，全部 vendored 在 `/opt/game2/deps`（`PYTHONPATH=/opt/game2/deps:/opt/game2`）。
6. **Lite3 部署只有两句文字**：readme 说「将选定的策略和配置交给 Lite3 一侧的部署程序，在受控场地低速验证」；首版 readme 说「观测来自简化仿真，得到的策略须经过 Lite3 物理仿真和实机验证」。镜像内**没有**观测定义、动作限幅、控制频率、硬件注意事项、部署脚本或 `game2 deploy` 子命令。
7. **`policy.zip` 不能直接上机器人**：它是 SB3 的 zip（`data` + `policy.pth` + `policy.optimizer.pth` + `pytorch_variables.pth` + `_stable_baselines3_version` + `system_info.txt`），推理需要 SB3+torch 环境；镜像未提供 TorchScript/ONNX 导出或 Lite3 控制接口。
8. **对我们自制平台的含义**：定位应是「参考课程脚手架的接口形状」，而不是「复现官方规则」。我们可在 gymnasium/SB3 接口、CLI 形状、产物命名、指标键上对齐，但**场地、双狗规则、胜负判定、双智能体观测/动作空间、对手策略、评分、真机部署契约都必须自己定义**（详见第 6 节）。

---

## 1. 镜像结构与课程方组件清单

### 1.1 docker save 层结构（共 14 个 `layer.tar`）

`manifest.json` 的 `Layers` 顺序（也即 `rootfs.diff_ids` 顺序）与 `history` 一一对应：

| # | 层 ID（前 12 位） | 压缩大小 (B) | 成员数 | 内容 / 归属 |
|---|---|---:|---:|---|
| 01 | `9fc304cfd812` | 80,420,352 | 3,518 | 基础层：Ubuntu 22.04 rootfs（`ADD file:…`，2025-10-01） |
| 02 | `129743fa1113` | 27,603,968 | 2,264 | 基础层：`apt install ca-certificates libjpeg-dev libpng-dev` |
| 03 | `db5886a324b3` | **7,969,357,824** | 79,020 | 基础层：`COPY /opt/conda /opt/conda`（conda 环境，**本报告未解压**） |
| 04 | `77c5bc786305` | 1,024 | 0 | 基础层：gcc 安装条件分支（空层） |
| 05 | `096352da4b15` | 1,536 | 1 | 基础层：`WORKDIR /workspace` |
| 06 | `2496c2680fae` | 251,033,600 | 8,964 | **课程 L06**：`/opt/game2` 全部（game2.py、readme、progress、requirements、vendored deps 8,955 项）、空 `/workspace`、`/tmp/game2-mpl` 缓存 |
| 07 | `c2fd827ce081` | 252,876,800 | 8 | **课程 L07**：`/usr/local/bin/opencode`（252,848,304 B，OpenCode 2.3.2 单文件二进制）、`game2`、`game2-env-check`、`/etc/opencode/*`、`/opt/game2-harness/chat.py` |
| 08 | `262d2636e92d` | 20,480 | 2 | **课程 L08**：更新 `chat.py`、readme（加入「Game 2 训练流程」） |
| 09 | `ba665145dd3d` | 307,200 | 20 | **课程 L09**：安装 `iputils-ping`、`libcap2-bin`（ping/capsh）；更新 readme、progress |
| 10 | `6bfb0acee36d` | 30,720 | 3 | **课程 L10**：`chat.py` 更新 + 新增 `web.py`、readme |
| 11 | `70986ca2487e` | 5,632,000 | 157 | **课程 L11**：安装 OpenSSH server/client 及其依赖；`game2-entrypoint` 首版；readme |
| 12 | `f63d542a3751` | 942,080 | 5 | **课程 L12**：`/usr/sbin/sshd` 改为 146 B 包装脚本 + `sshd.distrib`（921,288 B）；`game2-entrypoint` 定稿 |
| 13 | `53b3b7d5b04a` | 10,240 | 2 | **课程 L13**：`game2` CLI 包装脚本定稿（显式设置 deps/线程/MPL 环境变量） |
| 14 | `f0484bda8bde` | 30,720 | 3 | **课程 L14**：`/etc/opencode/opencode.json` 定稿（放开权限）、`chat.py` 定稿、readme 定稿 |

- 基础层合计 8,077,384,704 B（其中 conda 层占 7.97 GB）；**课程 9 层合计 510,883,840 B ≈ 487 MiB**，其中 252.8 MB 是 opencode 二进制、244.3 MB 是 vendored Python 依赖，真正与 Game 2 相关的代码/文档只有约 **50 KB**。
- 归档里还有 `repositories`（tag → 顶层 `f0484bda8bde`）与顶层 config `a3801df52667….json`；已原样保存到 `assets/reference/game2_image/docker_save_manifest.json` 与 `image_config.json`。
- 课程 9 层的 `history` 条目只有 `created_by: "AIE1901 Game 2 student image"`（无时间戳），说明它们是课程方流水线追加的层；镜像 `created` 时间 2025-10-15。

### 1.2 最终镜像运行配置（`image_config.json` 摘录）

```json
"Env": [
  "PATH=/usr/local/nvidia/bin:/usr/local/cuda/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
  "NVIDIA_VISIBLE_DEVICES=all", "NVIDIA_DRIVER_CAPABILITIES=compute,utility",
  "LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
  "PYTORCH_VERSION=2.9.0",
  "PYTHONPATH=/opt/game2/deps:/opt/game2",
  "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1",
  "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=1",
  "MPLBACKEND=Agg", "MPLCONFIGDIR=/tmp/game2-mpl"
],
"Cmd": ["bash"],
"WorkingDir": "/workspace",
"User": "0",
"Entrypoint": ["/usr/local/bin/game2-entrypoint"],
"ExposedPorts": {"22/tcp": {}}
```

### 1.3 课程方提供的组件清单（全部实际存在于最终 rootfs）

| 路径 | 大小 | 作用 |
|---|---:|---|
| `/opt/game2/game2.py` | 9,901 B | **唯一官方环境 + 训练/评估 CLI**：`FollowEnv`（gymnasium）、`train()`、`evaluate()`、`check`/`train`/`propose` 子命令、千问配置客户端 |
| `/opt/game2/readme.md` | 4,941 B（终版） | 学生使用说明：chat/check/train/SSH/构建命令；「Game 2 训练流程」 |
| `/opt/game2/progress.md` | 1,996 B（终版） | 课程方镜像开发进度：0.2.0–0.2.8 变更、验证状态、后续计划 |
| `/opt/game2/requirements.txt` | 404 B | vendored 依赖固定版本清单 |
| `/opt/game2/deps/` | 244.3 MB / 8,955 项 | vendored pip 包（见下）：gymnasium 1.2.0、stable_baselines3 2.7.0、numpy 2.2.6、pandas 2.2.3、matplotlib 3.10.3、pillow 12.2.0 等；`.so` 为 `cpython-311` ABI → **Python 3.11** |
| `/opt/game2-harness/chat.py` | 11,779 B（终版） | `game2 chat` 实现：识别 AiStation 挂载的个人目录、启动 OpenCode `serve`、可选自签名 TLS 网页入口、读取 `GAME2_QWEN_*` 配置 |
| `/opt/game2-harness/web.py` | 3,008 B | `game2 chat` 的 HTTPS Basic-Auth 反向代理（TLS 终止） |
| `/usr/local/bin/game2` | 500 B（终版） | shell 包装：`chat` → `chat.py`；其它 → `python -P /opt/game2/game2.py` |
| `/usr/local/bin/game2-entrypoint` | 516 B | 容器入口：root 时启动 sshd，然后 `chroot --userspec=1000:1000` 降权执行 Cmd |
| `/usr/local/bin/game2-env-check` | 226 B | 干净的 `env -i` 环境下跑 `game2 check`（构建自检用） |
| `/usr/local/bin/opencode` | **252,848,304 B** | OpenCode 2.3.2 AI 终端（课程千问前端），与训练/仿真无关 |
| `/etc/opencode/opencode.json` | 988 B（终版） | OpenCode 配置：`course/game2-qwen`（Qwen3.8 27B，16,384 ctx/4,096 out）、全 allow 权限、禁用 workspace-guard 插件 |
| `/etc/opencode/plugins/workspace-guard/index.js` | 2,304 B | 0.2.x 早期的文件访问限制插件（**终版配置已用 `-aie1901.workspace-guard` 禁用**，属遗留代码） |
| `/usr/sbin/sshd` + `/usr/sbin/sshd.distrib` | 146 B + 921,288 B | sshd 包装脚本（生成主机密钥后 exec 真 sshd）+ 真 sshd 改名 |
| `/etc/ssh/sshd_config(.d/00-game2.conf)` | 3,254 B + 44 B | `PermitRootLogin yes` / `PermitEmptyPasswords no` |
| `/workspace` | — | 空目录（0.2.1 起改用 AiStation 个人卷 `/<学号>`，不再要求挂载到 workspace） |
| `/tmp/game2-mpl/fontlist-v390.json` | 24,399 B | matplotlib 字体缓存（构建时预热） |

依赖清单（`requirements.txt` 原文，PyTorch/CUDA 由基础镜像提供）：
`gymnasium==1.2.0, stable-baselines3==2.7.0, numpy==2.2.6, cloudpickle==3.1.1, farama-notifications==0.0.4, pandas==2.2.3, matplotlib==3.10.3, contourpy==1.3.2, cycler==0.12.1, fonttools==4.59.2, kiwisolver==1.4.9, packaging==25.0, pillow==12.2.0, pyparsing==3.2.3, python-dateutil==2.9.0.post0, pytz==2025.2, six==1.17.0, typing-extensions==4.15.0, tzdata==2025.2`

### 1.4 镜像中明确**没有**的东西（检索结论）

| 预期内容 | 是否存在 | 证据 |
|---|---|---|
| Lite3 SDK / 模型 / URDF / MJCF / ONNX | 无 | 9 个课程层全量成员清单中无 `.urdf/.xml/.mjcf/.onnx/.pt`；关键词 `lite3` 仅出现在 readme 文字 |
| 物理仿真器（MuJoCo / Isaac / PyBullet / Gazebo） | 无 | `/opt/game2/deps` 顶层 45 个条目中只有 gymnasium、SB3、numpy、pandas、matplotlib 及依赖，无任何物理引擎 |
| Game 2 任务书 / 规则 / 场地定义 / 评分表 | 无 | 无相关文件；全部课程层成员清单已在 `assets/reference/game2_image/layer_inventory/` |
| 双狗/对抗/出界/碰撞规则代码 | 无 | 关键词扫描：`opponent/adversar/对手/两只/赛制/规则/评分` 均无命中 |
| 评测 harness / 比赛脚本 | 无 | 无 `eval*.py`、`judge*.py`、`manager.py` 之类文件 |
| 示例工程 / demo / notebook | 无 | 只有单文件 `game2.py` |
| Dockerfile / 构建配方 | 无 | 构建命令只在 readme 的「构建」一节，配方不在镜像内 |
| 课程 `references/`、`datasets/` 资料 | 无 | 0.2.x 中一段 readme 曾提到，但镜像里没有这些目录；终版 readme 已删掉该描述 |

### 1.5 版本演进（从 readme/progress 的跨层差异还原）

- **L06（0.1.0）**：首个学生镜像。readme 自述「首版示例是二维无接触跟踪，用于验证 PPO 实验流程和上层速度策略。观测来自简化仿真，得到的策略须经过 Lite3 物理仿真和实机验证。」
- **L07–L08（0.2.1–0.2.2；OpenCode 2.3.2 自 0.2.0 起引入）**：接入课程千问网关；工作区改为 AiStation 个人卷；引入 `game2 chat`；readme 增加「Game 2 训练流程」（第 4 步把策略交给「Lite3 一侧的部署程序」）。
- **L09（0.2.3）**：加 `ping`（内网连通性自检）。
- **L10（0.2.4）**：`game2 chat` 支持「终端 + 网页（自签名 TLS）」双入口（`web.py`）。
- **L11–L12（0.2.5–0.2.6）**：加 OpenSSH server、`sshd` 包装、入口脚本降权到 UID 1000；AiStation 通过 SSH 使用。
- **L13（0.2.7）**：`game2` CLI 从 `python -m game2` 改为直接执行 `game2.py` 并显式注入 `PYTHONPATH=/opt/game2/deps`。
- **L14（0.2.8）**：OpenCode 权限全放开（可执行命令/改文件，root 启动保留 root 身份）；上下文 8k→16k、输出 1k→4k；禁用 workspace-guard；readme 定稿。

---

## 2. `game2` CLI 与训练管线

### 2.1 入口链路

容器镜像 `Entrypoint=/usr/local/bin/game2-entrypoint`：

```sh
#!/bin/sh
set -eu
if [ "$(id -u)" -eq 0 ]; then
    pid=$(cat /run/sshd.pid 2>/dev/null || true)
    case "$pid" in ''|*[!0-9]*) pid=0 ;; esac
    case "$(cat "/proc/$pid/comm" 2>/dev/null || true)" in
        sshd|sshd.distrib) ;;
        *) /usr/sbin/sshd ;;
    esac
    if [ "${HOME:-/root}" = /root ]; then
        home=$(getent passwd 1000 | cut -d: -f6)
        export HOME="${home:-/workspace}"
    fi
    exec /usr/sbin/chroot --skip-chdir --userspec=1000:1000 --groups='' / "$@"
fi
exec "$@"
```

最终版 `/usr/local/bin/game2`（L13 起）：

```sh
#!/bin/sh
set -eu
case "${1:-}" in
    chat) shift; exec /opt/conda/bin/python /opt/game2-harness/chat.py "$@" ;;
    *)
        export PYTHONPATH="/opt/game2/deps${PYTHONPATH:+:$PYTHONPATH}"
        export MPLBACKEND="${MPLBACKEND:-Agg}"
        export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/game2-mpl}"
        export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
        export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
        exec /opt/conda/bin/python -P /opt/game2/game2.py "$@"
        ;;
esac
```

> 注意：`game2` 的 argparse `prog` 被硬编码为 `"python -m game2"`（`game2.py:177`），所以 `game2 --help` 的 usage 行仍显示 `python -m game2 …`；`chat` 子命令**不在** argparse 里，由 shell 包装拦截后交给 `chat.py`。

### 2.2 `game2` 命令与参数（由 `game2.py:176-223` 与 `chat.py:227-230` 静态还原）

顶层：`game2 [-h] {check,check-qwen,propose,train} …`（子命令必填；`chat` 由包装脚本处理）。
异常处理：捕获 `ValueError/OSError/KeyError/IndexError`，`parser.exit(1, f"Game 2: {exc}\n")`；argparse 自身错误退出码 2。

| 命令 | 参数 | 行为 | 副作用 |
|---|---|---|---|
| `game2 check` | `--require-cuda`（flag） | `stable_baselines3.common.env_checker.check_env(FollowEnv())` 校验 gymnasium API；打印 `torch=<ver> cuda-runtime=<cuda> cuda-available=<bool>`；带 `--require-cuda` 时要求 CUDA 可用，并在 GPU 上 `assert ones(2).sum()==2` 后打印 `torch.cuda.get_device_name(0)` | 无文件输出 |
| `game2 check-qwen` | 无 | `GET $GAME2_QWEN_BASE_URL/models`，校验模型列表里有 `game2-qwen`；然后用 `propose("Generate the default training configuration.")` 请求一次配置并打印 | 无文件输出 |
| `game2 propose` | `<prompt>`（位置参数）、`--out PATH`（必填） | 调课程千问 `/chat/completions`，用 JSON-Schema 约束其只输出 `{seed,total_timesteps,follow_distance}`；校验后写入 `PATH`（`open("x")`，文件已存在则失败），打印 "Review … before starting training." | 写 1 个 JSON |
| `game2 train` | `--config PATH`、`--out PATH`（必填）、`--device {cpu,cuda}`（默认 `cpu`）、`--smoke`（flag） | 见 2.3。`--smoke` 与 `--config` 互斥（argparse error）；`--smoke` 把 `total_timesteps` 改为 256；无 `--config` 时用默认配置 | 新建输出目录，写 `policy.zip`/`config.json`/`metrics.json` |
| `game2 chat` | `--web-only`（flag，`chat.py`） | 启动/连接容器内 OpenCode 服务，打印工作区、网页 URL、登录口令、证书指纹；默认 3 秒后进入 OpenCode TUI；`--web-only` 只打印地址 | 在个人卷下建 `.game2-agent/` 状态目录、口令/TLS 证书/日志 |
| `game2-env-check` | 无 | `env -i` 干净环境直接跑 `/opt/game2/game2.py check`（构建自检） | 无 |

**训练配置校验**（`game2.py:19-45`）——严格的「恰好三个字段」模式：

```python
DEFAULT = {"seed": 42, "total_timesteps": 16384, "follow_distance": 0.9}
SCHEMA = {
  "type": "object",
  "properties": {
    "seed": {"type": "integer", "minimum": 0, "maximum": 2147483647},
    "total_timesteps": {"type": "integer", "minimum": 256, "maximum": 262144},
    "follow_distance": {"type": "number", "minimum": 0.6, "maximum": 1.5},
  },
  "required": list(DEFAULT),
  "additionalProperties": False,
}
def validate(config):
    # 类型检查：seed/total_timesteps 必须是 int，follow_distance 必须是 int/float
    # set(config) != set(DEFAULT) → "Configuration must contain exactly seed, total_timesteps, follow_distance"
    # 逐字段范围检查 → "<key> is out of range"
```

### 2.3 `train` 管线（`game2.py:162-173`，逐行）

```python
def train(config, output, device):
    output.mkdir(parents=True, exist_ok=False)      # 输出目录必须不存在
    torch.set_num_threads(2)                        # 固定 2 线程
    env = FollowEnv(config["follow_distance"])      # 单环境，无 VecEnv
    model = PPO("MlpPolicy", env, seed=config["seed"], device=device,
                n_steps=256, batch_size=64)         # 只覆盖这两个超参
    model.learn(total_timesteps=config["total_timesteps"])
    model.save(output / "policy.zip")               # SB3 zip
    metrics = evaluate(model, config["follow_distance"])
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    env.close()
    print(json.dumps(metrics, indent=2))
```

特征：
- **PPO，SB3 `MlpPolicy`**（两层 `[64,64]` tanh 的 actor/critic，默认正交初始化），其余超参用 SB3 2.7.0 默认：`learning_rate=3e-4, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, normalize_advantage=True, target_kl=None`。
- **无并行**：单环境 → SB3 内部 `DummyVecEnv`（n_envs=1）；无 `SubprocVecEnv`、无 `n_envs` 参数。
- **无回调/检查点/TensorBoard/课程内评估**：`n_steps=256`，默认 16,384 步 → 64 次 rollout 更新；`verbose` 未设置（=0），训练期间 stdout 基本无日志。
- **CPU 默认**；`--device cuda` 只是把模型放到 GPU（不涉及 AMP/多卡）。
- **评估**（`game2.py:146-159`）：固定 8 个 episode、固定种子 `10000+i`（与训练 seed 无关）、`model.predict(..., deterministic=True)`；按 `info` 累计 `success/collision/out_of_bounds` 次数，得到比率。评估结果不写入 `metrics.json` 之外的地方。
- **可复现性**：训练种子由 config 控制（`PPO(seed=…)` + `FollowEnv.reset(seed=…)`）；评估种子写死。无 `torch` 确定性配置。

### 2.4 输出物格式

#### 2.4.1 `policy.zip`（SB3 2.7.0 zip）

由 `PPO.save(path)`（`stable_baselines3/common/base_class.py:819-867`）调用 `save_to_zip_file`（`common/save_util.py:294-340`）生成。`PPO` 的 `_get_torch_save_params()` 返回 `["policy", "policy.optimizer"]`（`common/on_policy_algorithm.py:343-346`），因此 zip 成员为：

| 成员 | 内容 |
|---|---|
| `data`（JSON 文本） | 算法/策略类名、全部构造超参（learning_rate、n_steps、batch_size、gamma、gae_lambda、clip_range…）、`observation_space`/`action_space`（base64+cloudpickle 的非 JSON 值）、seed、device 等；不含 `policy`/`env`/`rollout_buffer`/`_logger` 等被排除项 |
| `policy.pth` | `torch.save(policy.state_dict())`：MLP 特征提取器 + actor/critic 头权重 |
| `policy.optimizer.pth` | Adam 优化器状态（可继续训练；部署推理用不到） |
| `pytorch_variables.pth` | 额外 torch 变量（PPO 下为空 dict） |
| `_stable_baselines3_version` | `2.7.0` |
| `system_info.txt` | `get_system_info()` 的 python/torch/OS/CPU/GPU 文本摘要 |

加载方式：`model = PPO.load("policy.zip"); action, _ = model.predict(obs, deterministic=True)`；依赖 gymnasium 的 `observation_space` 与 `torch`——即 **SB3 兼容的推理环境**，不是可直接交机器人执行的格式。

#### 2.4.2 `config.json`

训练配置原文（可为默认或 `--config`/`propose` 产物）。示例：

```json
{"seed": 42, "total_timesteps": 16384, "follow_distance": 0.9}
```

#### 2.4.3 `metrics.json`

```json
{"episodes": 8, "success_rate": 0.0, "collision_rate": 0.0, "out_of_bounds_rate": 0.0}
```

- 键固定：`episodes`（=8）与三个率；没有每 episode 明细、没有平均回报/距离误差、没有训练耗时。
- 与 readme 的表述「结果包含成功、碰撞和越界的比例」一致；「碰撞」「越界」在示例里只是单智能体对目标和方形边界的标志。

### 2.5 `game2 chat` / `check-qwen` / `propose`（课程 AI 辅助，与博弈无关）

- `game2 chat` = 容器内 **OpenCode 2.3.2 + 课程千问 Qwen3.8 27B** 的启动器（`chat.py`）：
  - 从 `/proc/self/mountinfo` 找出唯一「顶层纯数字目录」（如 `/122090466`）作为学生个人卷；普通用户必须已是该卷的 Linux 属主（否则报错），**root 启动时保留 root 身份**并把状态放在 `/root/.game2-agent`，不改 uid。
  - 状态目录（普通用户 `/<学号>/.game2-agent/`，root `/root/.game2-agent/`）：`0600` 口令 `web-password`、配置 `course-api.json`、TLS 证书 `web-tls/<ip>/`、日志 `web.log`/`https.log`。
  - 启动 `opencode serve --hostname 127.0.0.1 --port 4096`（普通用户）/`4097`（root）；如果需要网页入口，用 `web.py` 在容器内网 IPv4 上终止 TLS + Basic Auth。
  - 课程千问配置：环境变量 `GAME2_QWEN_BASE_URL`（HTTPS，必须以 `/v1` 结尾）、`GAME2_QWEN_API_KEY`；或个人卷下 `course-api.json`（`base_url`、`api_key`、可选 `private_ca:true` 时读 `course-api-ca.pem`）。模型固定 `game2-qwen`（Qwen3.8 27B，16,384 ctx / 4,096 输出，`chat_template_kwargs.enable_thinking=false`）。
  - `--web-only` 只打印地址；TUI 退出方式 `Ctrl+X` 松开后按 `q`。
- `check-qwen` / `propose` 复用 `qwen_request()`（`game2.py:103-143`）：强制 HTTPS（仅 localhost 允许 http）、拒绝重定向以免泄漏 Bearer token、`temperature=0`、`max_tokens=192`、`response_format=json_schema(strict)`。
- 结论：AI 助手只是「配置生成/代码咨询」外围能力，**不参与训练或仿真**；我们的平台不需要它。

### 2.6 运行环境细节

- `/opt/conda/bin/python` 为 Python 3.11（依据 deps 中 `*.cpython-311-*.so`）；PyTorch 2.9.0 + CUDA 12.8.1 来自基础镜像 `COPY /opt/conda` 层。
- 训练默认 CPU；`OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=1`、`torch.set_num_threads(2)` 三重固定，适合小示例。
- 首次运行 matplotlib 可能写 `/tmp/game2-mpl`（`MPLCONFIGDIR`，构建时已预热 `fontlist-v390.json`）。

---

## 3. 内置 2D PPO 示例：`FollowEnv`

### 3.1 定位（课程自己的措辞）

- 首版 readme（L06，`by_layer/L06_2496c2680fae/opt/game2/readme.md:3`）：
  > 「首版示例是**二维无接触跟踪**，用于验证 PPO 实验流程和**上层速度策略**。观测来自简化仿真，得到的策略须经过 **Lite3 物理仿真和实机验证**。」
- 终版 readme（`final_rootfs/opt/game2/readme.md:3,44`）：
  > 「镜像保留**可选的二维 PPO 示例，用于检查训练环境**。」「`game2.py` 的 docstring 是 `AIE1901 Game 2 velocity-policy starter for a 2D training exercise`。」
- 因此它**不是** Game 2 任务本体，也不是 Lite3 模型；只是「训练流程/工件格式」的示例 + 「上层速度策略」的占位。

### 3.2 环境实现（`game2.py:48-100`，逐段）

```python
class FollowEnv(gym.Env):
    """Body-frame target offset, heading error and clearance in a square arena."""
    observation_space = gym.spaces.Box(-1.0, 1.0, (5,), dtype=np.float32)
    action_space      = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
    arena = 3.0

    def __init__(self, follow_distance=0.9):
        super().__init__(); self.follow_distance = follow_distance

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.position = np.zeros(2)
        self.target = np.array([self.np_random.uniform(1.0, 2.0),
                                self.np_random.uniform(-1.0, 1.0)])
        self.yaw = 0.0
        self.phase = self.np_random.uniform(0, 2 * math.pi)
        self.steps = self.hold = 0
        return self.observation(), {}

    def observation(self):
        dx, dy = self.target - self.position
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        forward, lateral = c * dx + s * dy, -s * dx + c * dy       # 目标在机体坐标系的偏移
        bearing = math.atan2(lateral, forward)
        clearance = self.arena - np.max(np.abs(self.position))      # 到方形边界最近距离
        return np.clip([forward / 6, lateral / 6,
                        math.sin(bearing), math.cos(bearing),
                        clearance / self.arena], -1, 1).astype(np.float32)

    def step(self, action):
        advance, turn = np.clip(action, -1, 1)
        self.steps += 1
        self.yaw += float(turn) * 0.12                            # 每步最大 0.12 rad
        self.position += float(advance) * 0.045 * np.array(
            [math.cos(self.yaw), math.sin(self.yaw)])             # 每步最大 0.045 m
        phase = self.phase + self.steps * 0.025
        self.target = np.array([1.5 + 0.5 * math.cos(phase), 0.9 * math.sin(phase)])
        distance = float(np.linalg.norm(self.target - self.position))
        error = abs(distance - self.follow_distance)
        obs = self.observation()
        collision = distance < 0.35
        out_of_bounds = bool(np.max(np.abs(self.position)) >= self.arena)
        aligned = obs[3] > 0.8                                    # cos(bearing) > 0.8
        self.hold = self.hold + 1 if error < 0.25 and aligned else 0
        success = self.hold >= 30
        terminated = collision or out_of_bounds or success
        reward = 0.6 - error + 0.2 * float(obs[3]) - 0.02 * float(np.square(action).sum())
        reward += 5 if success else -5 if collision or out_of_bounds else 0
        return obs, reward, terminated, self.steps >= 250 and not terminated, {
            "success": success, "collision": collision, "out_of_bounds": out_of_bounds,
        }
```

### 3.3 观测 / 动作 / 奖励 / 终止

| 项 | 定义 |
|---|---|
| **观测空间** | `Box(-1, 1, (5,), float32)`：`[forward/6, lateral/6, sin(bearing), cos(bearing), clearance/arena]`（机体坐标系目标偏移 + 方位角正余弦 + 到方形边界的归一化余量）；所有分量裁剪到 `[-1,1]` |
| **动作空间** | `Box(-1, 1, (2,), float32)`：`[advance, turn]`；`yaw += turn*0.12 rad`，`position += advance*0.045 m * [cos(yaw), sin(yaw)]`（每步位移 ≤ 0.045 m，未定义控制频率/单位是 m 还是任意单位） |
| **奖励** | `r = 0.6 − |distance − follow_distance| + 0.2·cos(bearing) − 0.02·‖a‖²`；成功 `+5`；碰撞或出界 `−5` |
| **终止** | `terminated = collision(距离<0.35) or out_of_bounds(max(|x|,|y|)≥3.0) or success(连续 30 步误差<0.25 且 cos(bearing)>0.8)` |
| **截断** | `truncated = steps ≥ 250`（仅当未终止；即合法 episode 最长 250 步） |
| **info** | 始终返回 `{"success": bool, "collision": bool, "out_of_bounds": bool}` —— 评测指标的数据源 |
| **场地** | 以原点为中心的**正方形**，半边长 `arena=3.0`（即 6×6，若按米理解）；目标沿椭圆 `(1.5+0.5cos φ, 0.9 sin φ)` 移动，`φ` 每步 +0.025 rad |

### 3.4 训练配置（示例本身）

| 项 | 值 | 出处 |
|---|---|---|
| 算法 | PPO（SB3 2.7.0），`MlpPolicy` | `game2.py:166` |
| 覆盖超参 | `n_steps=256`, `batch_size=64` | 同上 |
| 其余超参 | SB3 默认（见 2.3） | `vendor_notes/…/ppo/ppo.py` |
| 默认训练量 | `total_timesteps=16384`（=64 次 rollout） | `game2.py:19` |
| 默认 seed / 跟踪距离 | `seed=42` / `follow_distance=0.9` | 同上 |
| 环境数 | 1（无并行） | `game2.py:165` |
| 评估 | 8 episodes，固定 seed 10000–10007，deterministic | `game2.py:146-159` |
| 产物 | `policy.zip`、`config.json`、`metrics.json` | `game2.py:168-171` |

### 3.5 它到底模拟什么？与 Lite3 的关系

- **是一个二维运动学点质量（point-mass）跟踪任务**：没有腿、没有关节、没有接触/摩擦、没有地形、没有第二个智能体；观测是「目标相对本体的偏移 + 方位 + 边界余量」，不是机器人传感器（IMU/关节/力矩/足端）。
- 「碰撞」在本示例里指**离目标太近（<0.35）**，是「别顶到目标」的近似；「出界」指**正方形边界**；两者只是为 `metrics.json` 演示「成功/碰撞/越界比例」这一报告格式。
- **与 Lite3 的关系仅是「概念占位」**：课程把它称为「上层速度策略」starter，并明确要求「须经过 Lite3 物理仿真和实机验证」；但镜像**没有**给出该速度策略与 Lite3 的观测/动作接口、单位、频率、限幅或部署程序。因此不能从示例代码推导出 Lite3 侧契约。
- 对我们要做的「两只狗互推出界 + 不碰撞」：该示例只提供了**单智能体 env 的写法模板**和**评估/产物形状**，任务逻辑（对手、双狗接触、不规则场地、胜负）完全不存在。

---

## 4. Lite3 部署相关内容（镜像内仅有的信息）

### 4.1 镜像内与「Lite3 部署」有关的全部文字

| 位置 | 原文 |
|---|---|
| `final_rootfs/opt/game2/readme.md:28`（终版，L08 起出现） | 「4. 用未参与训练的场景和随机种子评估策略。将选定的策略和配置交给 **Lite3 一侧的部署程序**，在受控场地低速验证。实机记录可带回集群用于分析和下一轮实验。」 |
| `by_layer/L06_…/opt/game2/readme.md:3`（首版） | 「首版示例是二维无接触跟踪，用于验证 PPO 实验流程和**上层速度策略**。观测来自简化仿真，得到的策略须经过 **Lite3 物理仿真和实机验证**。」 |
| `final_rootfs/opt/game2/progress.md:23`（终版「后续」） | 「**在赛制明确后，补充 Lite3 物理仿真和跨随机种子评估。**」 |

除此之外：**没有** Lite3 SDK 路径、部署脚本、`game2 deploy`、观测空间定义、动作限幅、控制频率、硬件注意事项、安全策略、policy 导出方式、真机日志格式。

### 4.2 容器/平台侧的「部署」机制（不是机器人部署）

- AiStation 创建容器后通过 SSH/在线终端进入：镜像 `ExposedPorts 22`，`/usr/sbin/sshd` 包装脚本在 root 下 `install -d /run/sshd && ssh-keygen -A` 后 exec `sshd.distrib`；`game2-entrypoint` 在 root 容器启动时拉起 sshd，再把默认命令降权到 UID 1000 执行（`chroot --userspec=1000:1000`），`HOME` 回退到 `/workspace`（注意 `/etc/passwd` 中**没有 UID 1000 的账号**，`getent passwd 1000` 为空，因此 HOME 落到 `/workspace`）；`sshd_config` 允许 root 登录、不允许空密码（镜像无预设密码，凭据由平台管理）。
- 学生个人持久卷自动挂载为 `/<学号>`（0.2.1 起）；`game2 chat` 会识别它并在其中保存 `.game2-agent`。
- 这些只是**实验环境的运行/接入**，与 Lite3 真机部署无关。

### 4.3 结论

镜像把「真机部署」定义为 **Lite3 一侧的程序**（课程/机器人侧），本镜像只到「产出 `policy.zip` + `config.json` + `metrics.json`」为止。若我们的平台要覆盖部署，需要自己定义：
- 策略导出（TorchScript/ONNX/纯权重）与推理运行时；
- 观测管线（真机传感器 → 与训练 obs 完全一致的张量）与动作反归一化（→ Lite3 速度/关节指令）；
- 控制频率、时延、限幅、急停与安全校验；
- 「受控场地低速验证」的流程与日志回放。

---

## 5. Game 2 任务 / 规则 / 场地 / 评测（镜像内检索结果）

### 5.1 检索方式与结果

- 对 9 个课程层的**全量成员路径**做了关键词扫描：`lite3 / arena / opponent / adversar / collision / out.of.bound / rule / task / score / match / duel / robot / dog / 对抗 / 对手 / 两只 / 出界 / 碰撞 / 场地 / 赛制 / 规则 / 评分`。命中的只有：
  - `/opt/game2/game2.py` 里的 `arena = 3.0`、`out_of_bounds`、`collision`（示例自用）；
  - readme/progress 的上述 3 段 Lite3 文字；
  - vendored 包内部的无关同名文件（如 pytz 时区 `America/Punta_Arenas`、`Scoresbysund`，不是规则）。
- 对全量成员做了 `.wh.`（whiteout）扫描：课程层**无删除操作**（纯追加），所以不存在「被删掉的规则/仿真代码」。
- 结论：**镜像内没有任何 Game 2 任务/规则/场地/评分/评测文件**。

### 5.2 与任务相关、可逐条摘录的官方文字（全部）

1. 终版 readme「Game 2 训练流程」（`final_rootfs/opt/game2/readme.md:23-28`）：
   > 1. 学生用自己的 AiStation 账号从课程镜像创建容器，将代码、配置和结果放在自动挂载的个人目录。
   > 2. 从在线终端运行 `game2 chat`，请千问协助编写**环境、奖励函数和训练代码**。学生确认修改后，在在线终端运行自己的脚本。
   > 3. 用短跑验证**观测、动作、奖励和日志**。准备正式训练时，按实验需要申请 GPU，保存配置、随机种子、检查点和评估指标。
   > 4. 用未参与训练的场景和随机种子评估策略。将选定的策略和配置交给 Lite3 一侧的部署程序，在受控场地低速验证。实机记录可带回集群用于分析和下一轮实验。
2. 终版 readme「可选的 PPO 示例」（`readme.md:44-52`）：
   > 「`check-qwen` 和 `propose` 读取模板提供的 API 环境变量。`propose` 为 PPO 示例生成配置。配置校验接受 seed、总训练步数、跟踪距离三个字段。」
3. 终版 readme 训练结果说明（`readme.md:42`）：
   > 「每轮使用新的输出目录，生成 `policy.zip`、`config.json` 和 `metrics.json`，结果包含**成功、碰撞和越界**的比例。」
4. progress 终版「后续」（`progress.md:23`）：
   > 「**在赛制明确后，补充 Lite3 物理仿真和跨随机种子评估。**」
5. 首版 readme（`by_layer/L06_…/opt/game2/readme.md:3`）：
   > 「首版示例是二维无接触跟踪，用于验证 PPO 实验流程和上层速度策略。观测来自简化仿真，得到的策略须经过 Lite3 物理仿真和实机验证。」

### 5.3 旁证：本机课程学生指南（**不来自镜像**，仅用于交叉验证）

本机 `C:/Users/25504/Downloads/AIStation Game 2 Student Guide (1).md`（以及同名无后缀版）是课程发给学生的 AIStation 使用指南。其对「Game 2 实验」的定义与镜像一致：

> 「For your Game 2 experiment: 1. **Build the simulation task.** Define what the policy observes, what actions it can take and how it is rewarded. Check that reset, actions and episode termination behave as intended. … 4. **Validate on Lite3.** Follow the course's deployment procedure and verify that the policy's observations and actions match the robot interface before a supervised hardware trial. **The bundled 2D PPO example is a check of the training environment.**」

即：**仿真任务由学生自建**，2D 示例只是环境自检；部署遵循「course's deployment procedure」（该文件未给出细节）。这从侧面印证镜像内没有官方对抗仿真/规则。

### 5.4 结论（对第 5 个问题的回答）

- **课程方没有提供官方对抗（两只狗）仿真环境**，也没有提供 Game 2 的任务定义/场地/规则/评分/评测 harness。
- 官方提供的只是**与任务无关的训练脚手架**：固定训练栈 + 一个单智能体 2D 跟踪示例 + 训练/评估 CLI + 产物格式 + 课程千问 AI 助手 + AiStation/SSH 适配。
- 截至镜像 0.2.8（2025-10-15 构建），课程方自己写着「赛制明确后再补 Lite3 物理仿真」——说明**赛制/对抗环境当时尚未定稿**。
- 因此我们自制「Lite3 机器狗对抗策略仿真平台」的定位应是：**参考其脚手架接口 + 自定义完整对抗仿真与赛制**，而不是对齐一个已存在的官方环境。

---

## 6. 对自制仿真平台的对齐建议

### 6.1 可直接对齐/复用的接口（低成本、高一致性）

| # | 对齐点 | 具体建议 |
|---|---|---|
| 1 | **训练库与版本** | gymnasium 1.2.0 + stable-baselines3 2.7.0 + PyTorch 2.9.0（CPU 可跑，CUDA 12.8 可选）；策略用 SB3 `PPO`/`MlpPolicy`，这样现有课程脚本、`PPO.load`、`check_env` 都能直接工作 |
| 2 | **空间约定** | 每个「狗」的观测/动作都用 `Box(low=-1, high=1, shape=(n,), dtype=np.float32)` 归一化边界；观测放在**本体坐标系**（相对目标/对手/边界），动作是**归一化上层速度指令**（如 `[vx, vy, wz]`）。示例的 5 维 obs / 2 维 action 可以作为最少可用形状 |
| 3 | **`info` 三键** | 环境 `step()` 的 `info` 至少含 `success`、`collision`、`out_of_bounds`（bool）；双狗时扩展为每方/全局键（如 `red_success`、`blue_out_of_bounds`、`collision`），并保留旧键做单狗视图兼容 |
| 4 | **产物三件套 + 命名** | 每轮训练输出到**新目录**（已存在即失败），固定写 `policy.zip`（SB3 zip）、`config.json`、`metrics.json`；策略名 `policy.zip` 保持，便于沿用课程习惯/脚本 |
| 5 | **`metrics.json` 结构** | 保留 `episodes` + `success_rate`/`collision_rate`/`out_of_bounds_rate`；扩展 `win_rate`/`loss_rate`/`draw_rate`、每方犯规率、平均回合时长、评估种子列表。所有率用「次数/局数」，与示例一致 |
| 6 | **配置严格校验** | 学 `validate()` 的「恰好出现规定字段 + 类型 + 范围」模式；我们的 config 可保留 `seed`、`total_timesteps`（或 `total_steps`）并新增场地/规则随机化、对手类型、评估种子等字段，`additionalProperties:false` |
| 7 | **CLI 形状** | 对齐 `check` / `train` / `check-qwen` / `propose` 的命名与 `--smoke`、`--config`、`--out`、`--device {cpu,cuda}` 语义；可提供 `game2ain`（或兼容 `game2`）包装；`--smoke` 用最小 timesteps 跑通全链路 |
| 8 | **种子与评估** | 训练 seed 来自 config；评估用**未参与训练的固定种子清单**（示例 10000+，我们可显式写进 config 如 `eval_seeds`），评估 deterministic 推理；文档中记录该约定 |
| 9 | **离线依赖布局**（可选） | 若要复刻课程镜像体验，可把依赖 vendored 到 `/opt/game2/deps` 并用 `PYTHONPATH` 注入，避免污染 conda；Python 3.11 + 上述固定版本 |
| 10 | **环境自检** | 训练前调用 `stable_baselines3.common.env_checker.check_env(env)`；对双狗环境做 per-agent wrapper 后用单 agent 视图检查 |

### 6.2 可直接借鉴的设计

- **单文件 env + CLI**（`game2.py` 一个文件同时放 env、train、eval、propose）：快速迭代、低心智负担；我们的平台可以保留「单文件最小可跑示例 + 模块化主实现」两层结构。
- **奖励模式**：`常数项 − 跟踪误差 + 对齐项 − 动作惩罚 + 终止大奖励/大惩罚`；对应到对抗任务可改成 `占位项 − 被推距离/被逼近程度 + 面向对手的推进项 − 动作抖动惩罚 + 出界/被推出/碰撞大奖励或惩罚`。
- **成功判定用「连续保持」**（`hold >= 30`），可借鉴到「把对手逼到边界外并保持 N 步」或「安全对峙 N 步」的胜利条件。
- **截断时界**（250 步）与 `terminated/truncated` 分离（SB3 的 GAE 正确处理）；我们的对抗回合也应有 `max_steps` 截断并单独统计「超时」。
- **评估函数**集中在 `evaluate()`：固定 episode 数、固定种子、从 `info` 聚合比率；建议做成我们评测 harness 的基线实现。
- **CLI 错误处理**：`Game 2: <中文原因>` + 退出码 1，便于自动化脚本判断。
- **快速自检三件套**：`check`（依赖/API/CUDA）、`--smoke`（最小训练）、`env-check`（干净环境下跑）——我们可直接沿用这套「冒烟」思路。

### 6.3 课程未提供、我们必须自己定义的部分（重点）

| 类别 | 必须自定义的内容 |
|---|---|
| **场地** | 场地形状/尺寸/坐标系/单位；不规则边界与障碍（位置、尺寸、材质）；场地随机化（种子、分布）；初始站位与朝向；边界/出界线是「几何线」还是「判定规则」（例如整只狗出界、质心出界、四足出界、出界保持 N ms） |
| **对抗规则/胜负** | 单局时长/回合数/加时；双出界或无接触僵持如何判；「把对方逼出界」的判定（谁施加的力/位移如何归因）；碰撞定义（接触力阈值/包围盒重叠/安全距离）与犯规处罚；reset/发球/重开规则；平局与积分 |
| **双狗接口** | 每只狗的观测：本体（IMU、关节角/角速度、足端力、基座速度）还是上层速度指令？维度、单位、噪声、延迟、频率（policy 频率 vs 低层控制频率）；动作：归一化 `[vx,vy,wz]` 还是关节目标/力矩，限幅与速率限制；两只狗是共享策略还是各自策略（self-play 对称策略） |
| **对手与自博弈** | 脚本对手（规则化/启发式）、历史策略池/league、对手随机化、训练课程（curriculum）、评估用对手集合；如何避免过拟合与循环克制 |
| **仿真实现** | 物理引擎选型（课程镜像**没有** MuJoCo/Isaac/PyBullet，需自选）；Lite3 模型（URDF/MJCF，需从 Lite3 侧获得）；接触/摩擦参数；`sim2real` 域随机化；并行环境（SB3 `SubprocVecEnv`）与吞吐 |
| **评测/评分** | 胜率、被推出率、碰撞/犯规率、平均回合时长、推进效率、鲁棒性（不同场地/随机种子/对手）；评估种子清单、局数、置信区间；比赛/评分脚本与报告格式；replay 保存与可视化 |
| **真机部署契约** | 策略导出格式（TorchScript/ONNX/权重）；推理运行时；观测管线对齐（真机传感器 → 训练 obs）；动作反归一化与安全限幅；控制频率/时延；急停、低速验证流程、实机日志回放；与 Lite3 SDK/ROS 接口 |
| **工程化** | 实验管理（配置文件/种子/代码版本/指标快照）、断点续训、日志、多实验对比、失败案例回放；这些课程示例都没有 |

### 6.4 建议的对齐清单（落地时自查）

1. `python -m <ourpkg> check` 通过 `check_env`；`--smoke` 能在 5 分钟内产出三件套。
2. `metrics.json` 同时含课程三率与对抗扩展指标，且 `episodes` 与实际局数一致。
3. 训练与评估种子分离；评估局 seed 写入 config 或单独文件，报告可复现。
4. 提供「单狗视图 wrapper」：把双狗环境包装成 gymnasium 单智能体 env（对手固定/自博弈），这样 SB3 PPO 可直接训练任一方的策略。
5. 若要与课程脚本/产物互通：保留 `policy.zip` 的 SB3 格式（不导出为自定义格式）；如需上机，再增加 `export` 子命令（TorchScript/ONNX）——**这部分课程没给，必须我们补**。
6. 写清「与课程示例的差异清单」，避免把示例的 `collision(距离<0.35)`/`out_of_bounds(方形边界)` 误当成 Game 2 规则。

---

## 7. 文件清单

### 7.1 已提取并保留（`assets/reference/game2_image/`，共 71 个文件，约 1.4 MB）

```
assets/reference/game2_image/
├── INVENTORY.tsv                       # 逐文件清单（layer / 路径 / 大小 / 落地位置）
├── docker_save_manifest.json           # 原样：manifest.json（14 层顺序、tag）
├── image_config.json                   # 原样：a3801df5…json（env/cmd/entrypoint/history/rootfs）
├── final_rootfs/                       # 最终版本文件（last-writer-wins）
│   ├── opt/game2/{game2.py, readme.md, progress.md, requirements.txt}
│   ├── opt/game2-harness/{chat.py, web.py}
│   ├── usr/local/bin/{game2, game2-entrypoint, game2-env-check}
│   ├── usr/sbin/sshd
│   ├── etc/opencode/opencode.json
│   ├── etc/opencode/plugins/workspace-guard/index.js
│   ├── etc/ssh/sshd_config
│   ├── etc/ssh/sshd_config.d/00-game2.conf
│   ├── etc/passwd
│   └── etc/group
├── by_layer/                           # 按层保留历史版本（33 个文件，L06–L14）
│   ├── L06_2496c2680fae/opt/game2/{game2.py, readme.md, progress.md, requirements.txt}
│   ├── L07_c2fd827ce081/…（readme/progress/chat/game2/game2-env-check/opencode.json/plugin）
│   ├── L08…L14/…（每层被修改的 readme/progress/chat/game2/entrypoint/opencode.json 等）
│   └── （L14 终版：chat.py 11779、opencode.json 988、readme 4941）
├── vendor_notes/                       # 9 个文件：8 个 vendored SB3 源文件（核对 policy.zip 格式与 PPO 默认值）+ usr/sbin/sshd
│   └── 2496c2680fae/opt/game2/deps/stable_baselines3/{__init__.py,
│       common/{base_class.py, policies.py, save_util.py, type_aliases.py, vec_env/__init__.py,
│       on_policy_algorithm.py}, ppo/ppo.py}
│   └── f63d542a3751/usr/sbin/sshd
└── layer_inventory/                    # 9 个课程层的成员清单（已剔除 opt/game2/deps/** 噪音）
    ├── L06_…txt … L14_…txt
    └── deps_top_level.txt              # /opt/game2/deps 的 45 个顶层条目 / 8,955 项统计
```

- `final_rootfs` 中未被提取的只有：`/usr/local/bin/opencode`（252.8 MB 二进制）、`/usr/sbin/sshd.distrib`（921 KB 二进制）、`/opt/game2/deps/**`（244 MB 依赖，含 `.so`/字体）、`/tmp/game2-mpl/fontlist-v390.json`（24 KB 缓存）、`etc/shadow` 与 `etc/gshadow`（敏感，未取出）。
- 临时/中间产物：`assets/tools/recon/out/`（约 1.1 MB 的层清单与检索日志，供复现；非入库必需）；`assets/tools/recon/0*_*.py` 为一次性分析脚本。
- **未解压的大文件**：`/opt/conda` 层（7.97 GB）从未提取；没有产生任何接近 5 GB 的临时文件，因此无需额外清理（镜像归档 8.0 GB 原封未动）。

### 7.2 磁盘与清理

| 项 | 处理 |
|---|---|
| `/opt/conda` 层（7.97 GB） | **只列了成员数（79,020），未解压** |
| `opencode` 二进制（252.8 MB）/ `sshd.distrib`（921 KB） | 只记录元数据，未提取 |
| `/opt/game2/deps`（244 MB，8,955 项） | 只保留成员清单与 9 个 SB3 源文件，其余未提取 |
| 临时目录 | 未创建大临时副本；`assets/reference/game2_image` 合计 ~1.4 MB；无残留待清理大文件 |

### 7.3 复现方法（静态、只读）

```text
1) python assets/tools/recon/00_manifest.py      # 外层 tar 成员、manifest、镜像 config
2) python assets/tools/recon/01_list_layers.py   # 逐层 nested tarfile 列成员（不读数据）
3) python assets/tools/recon/02_extract.py       # 只从 9 个课程层提取小文本/脚本到 reference/
4) python assets/tools/recon/03_extract_vendor.py# 提取 SB3 源文件 + usr/sbin/sshd
5) python assets/tools/recon/04_followups.py     # 导出 manifest/config、生成精简层清单
```

关键技巧：`tarfile.open(ARCHIVE, "r:")` 打开外层；`outer.extractfile(outer.getmember("…/layer.tar"))`
返回可 seek 的 `_FileInFile`；再 `tarfile.open(fileobj=that, mode="r:")` 即可按成员头随机访问，
`tf.extractfile(member).read()` 只读需要的成员（不会顺序解压整层）。

---

## 附录 A：命令速查（从代码静态还原）

```bash
# 环境检查
game2 check
game2 check --require-cuda

# 最小训练（默认配置，输出到新目录）
game2 train --smoke --out runs/smoke-01

# 自定义配置训练
game2 train --config plan.json --out runs/experiment-01 --device cuda

# 课程千问生成配置（可选）
game2 check-qwen
game2 propose "用随机种子 21、训练 4096 步，目标距离 0.9 米" --out plan.json

# 课程 AI 助手（OpenCode + Qwen3.8 27B）
game2 chat
game2 chat --web-only

# 构建期/排障
game2-env-check
```

## 附录 B：报告引用到的关键文件（相对 `assets/reference/game2_image/`）

- `final_rootfs/opt/game2/game2.py:19`（默认配置）、`:48-100`（FollowEnv）、`:146-159`（evaluate）、`:162-173`（train）、`:176-223`（argparse main）
- `final_rootfs/opt/game2/readme.md:23-28`（Game 2 训练流程）、`:42`（三件套与三率）、`:44-52`（可选的 PPO 示例）
- `final_rootfs/opt/game2/progress.md:23`（「在赛制明确后…」）
- `by_layer/L06_2496c2680fae/opt/game2/readme.md:3`（二维无接触跟踪 / 上层速度策略 / Lite3 验证）
- `final_rootfs/usr/local/bin/game2`（shell 包装）、`game2-entrypoint`（容器入口）
- `final_rootfs/opt/game2-harness/chat.py`（chat 启动器）、`web.py`（TLS 代理）
- `final_rootfs/etc/opencode/opencode.json`、`etc/opencode/plugins/workspace-guard/index.js`
- `vendor_notes/2496c2680fae/opt/game2/deps/stable_baselines3/common/save_util.py:294-340`（policy.zip 成员）、`common/on_policy_algorithm.py:343-346`（`policy`/`policy.optimizer`）
- `layer_inventory/L06…L14…txt`、`layer_inventory/deps_top_level.txt`（完整性证据）

# data/scenarios —— 实验/锦标赛配置

本目录存放可复现的实验配置（YAML 或 JSON）。用 CLI 或 Web 界面运行：

```bash
python -m lite3_arena tournament --config data/scenarios/quick_tournament.yaml --out results/tournaments/quick
```

| 文件 | 用途 |
|---|---|
| `quick_tournament.yaml` | 3 策略 × 4 种子 × 2 场地，快速冒烟/看趋势 |
| `full_tournament.yaml` | 全部内置策略两两对战（耗时较长，建议裁剪策略列表） |
| `sensor_robustness.yaml` | 同一批策略在 ideal/realistic/harsh 感知下的鲁棒性对比 |
| `tournament_template.yaml` | 带全部字段注释的模板，复制后改（含 `robot: lite3_factory` 原厂步态档案、`arena_mode`、自定义规则示例） |
| `game2_14x300x10.yaml` | **大规模实验**：14 策略 × 10 场地 × 每对每场地 300 局 = 273,000 场（⚠️ 数小时/数百 MB） |
| `game2_14x300_one_arena.yaml` | **推荐的批量做法**：14 策略 × 1 场地 × 300 局 = 27,300 场；复制 10 次换场地 |

## 自定义实验建议

1. **先做小实验**（2~3 策略 × 2 种子 × 1 场地，约 1 分钟）确认流程与对局是否正常。
   机器人档案用默认 `lite3_factory`（原厂步态 + SDK 速度指令上限）。
2. **再放大**：增加种子数（统计显著性）、场地池（泛化）、感知难度（鲁棒性）。
3. **看结果**：Elo/胜率矩阵判断谁强；结局分布判断"是否靠对手失误/碰撞送分"；
   缺陷搜索（`bugfind`）定位某策略的失败场景。
4. 结果固定写入 `results/tournaments/<时间戳>/`：`report.html` 可直接用浏览器打开。

> 详细实验方法见 `docs/实验与锦标赛使用说明.md`。

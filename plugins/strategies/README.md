# 用户策略插件目录（`plugins/strategies/`）

把写好的策略 `.py` 文件放进本目录，启动 `python -m lite3_arena app` 或 CLI 时
平台会自动加载（`lite3_arena.strategies.base.load_plugins`），并在 Web / CLI 的
策略列表里出现。**不需要修改平台任何代码。**

- 文件加载顺序：按文件名排序；**以 `_` 开头的文件会被跳过**（可以用来放公共工具模块）。
- 每个策略用 `@register_strategy` 注册，`id` 必须全局唯一（与 14 个内置策略不冲突）。
- 同名 id 冲突时，后加载者会被拒绝并记录一条 warning / 错误（不会崩溃）。
- 本目录自带 `example_strategy.py`（`example_shadow` 示例·影子跟随），
  它是可直接复制改造的模板；**去掉它或修改 id 之前请先看本文档最后一条注意事项**。

## 最小可复制模板（30 行）

```python
from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import Strategy, register_strategy, clamp


@register_strategy
class MyStrategy(Strategy):
    """一句话说明你的玩法。"""

    id = "my_strategy"                 # 全局唯一，snake_case
    name = "我的策略"                   # 中文显示名
    description = "一句话玩法定位：例如朝对手前进并保持距离。"
    tags = ("custom",)
    params_schema = (
        ParamSpec("speed", "前进速度(m/s)", "float", 0.8, 0.0, 1.2, 0.05,
                  description="最大前进速度"),
    )

    def reset(self, ctx) -> None:
        """每个回合开始调用：清空内部状态（本策略无状态，可省略）。"""

    def act(self, obs: Observation) -> Action:
        if obs.opponent is None:                 # 感知丢失 → 原地搜索
            return Action(vx=0.0, vy=0.0, wz=0.8)
        if obs.boundary_clearance() < 0.45:      # 边界危险 → 回中（简化：转向中心）
            bearing = obs.bearing_to_opponent() or 0.0
            return Action(vx=0.0, vy=0.0, wz=clamp(-2.0 * bearing, -2.6, 2.6))
        bearing = obs.bearing_to_opponent() or 0.0
        return Action(vx=self.params["speed"], vy=0.0,
                      wz=clamp(2.0 * bearing, -2.6, 2.6))
```

（上面的"回中"只是演示，真正的边界安全算法见 `docs/策略开发指南.md` 和内置策略。）

## 约束（务必遵守）

1. **只允许 import**：`numpy`、`lite3_arena.core.types`、`lite3_arena.strategies.base`。
   不要 import `lite3_arena.core.match` / `dynamics` 等引擎内部模块，也不要读取真实对局状态
   —— 策略只能看 `Observation`，这是平台公平性与可复现性的基础。
2. **确定性**：随机数必须用 `make_rng(ctx.seed, salt)` 派生（见 `example_strategy.py`），
   不要用全局 `random` / `np.random`，也不要用当前时间。
3. **无状态泄漏**：同一策略类会被实例化成两只狗（A/B 两个独立对象），
   状态只能放在 `self` 上；`reset(ctx)` 必须把状态清空。
4. **不阻塞**：`act()` 每 1/50 s 调一次，必须是纯计算（不许 sleep / IO / 起线程）。
5. **输出限幅**：建议在 `act()` 里按 `±1.2 / ±0.5 / ±2.6`（或 `reset` 里从
   `ctx.robot` 读到的限幅）裁剪；引擎还会按 `RobotProfile` 再裁剪一次。
6. **动作坐标系**：`Action(vx, vy, wz)` 是**机体坐标系**（vx 前、vy 左、wz 逆时针），
   世界系速度要用 `R(-heading)` 转到机体系。

## 参数 schema

`params_schema` 是一个 `ParamSpec` 元组，Web UI 会据此自动生成控件：

| 字段 | 说明 |
|---|---|
| `key` | 参数名（snake_case，唯一） |
| `label` | 中文 UI 标签 |
| `type` | `"float"` / `"int"` / `"bool"` / `"choice"` |
| `default` | 默认值（必须落在 min/max 内） |
| `min` / `max` / `step` | 数值范围与滑条步长（float/int 必填可读性最好） |
| `choices` | choice 类型的候选值元组 |
| `description` | 中文说明（工具提示） |

- 用户传入非法 key → `create_strategy` 抛 `ValueError`；
- 数值超界 → 自动裁剪到 min/max；
- choice 非法值 → 抛 `ValueError`；
- 默认值不合法会在 `@register_strategy` 注册时立刻报错（早发现早修）。

## 加载与自测

```bash
# 列出所有策略（内置 + 插件）
python -m lite3_arena list strategies

# 用插件策略跑一场（参数覆盖语法：id:k=v,k2=v2）
python -m lite3_arena match --a example_shadow --b hold_center --arena square_3m --seed 7
```

或者在自己的脚本里：

```python
from lite3_arena.strategies.base import load_plugins, create_strategy
from lite3_arena.core.types import StrategySpec

info = load_plugins("plugins/strategies")     # {"loaded": [...], "errors": [...]}
assert not info["errors"], info["errors"]
strategy = create_strategy(StrategySpec(id="example_shadow", params={"standoff": 1.3}))
```

写单元测试时不需要真引擎：直接构造假的 `Observation`（参考
`tests/test_strategies_behavior.py` 里的 `_make_obs`），调用 `act()` 检查输出有限、限幅正确即可。

## 注意事项

- **重复加载同一目录**：平台在进程启动时只加载一次插件。若在同一个 Python 进程里
  对同一目录调用两次 `load_plugins()`，第二次会因"策略 id 重复"把该文件记为错误
  ——这是注册表的保护机制，不是插件 bug。测试里请用子进程或临时目录隔离。
- 插件目录里的公共工具模块请以 `_` 开头命名（例如 `_helpers.py`），这样它不会被
  当作插件文件加载。
- `plugins/strategies/` 是用户目录，平台升级不会覆盖你的文件；如果需要让某些插件
  不进入版本库，请自行在 `.gitignore` 添加规则。

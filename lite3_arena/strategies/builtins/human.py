"""真人键盘/遥控策略：继承 ExternalControlStrategy，提供 set_external_input。"""
from __future__ import annotations

import math

from lite3_arena.core.types import Action, Observation, ParamSpec
from lite3_arena.strategies.base import ExternalControlStrategy, clamp, register_strategy
from lite3_arena.strategies.builtins._common import BuiltinStrategy


@register_strategy
class HumanControl(BuiltinStrategy, ExternalControlStrategy):
    """真人控制的"策略"：Web 后端把键盘/手柄输入写进来。

    - ``set_external_input(vx, vy, wz)`` 只记录目标指令，不阻塞；
    - 每个 ``act`` 周期把当前指令向目标平滑逼近（smoothing 可调），
      再按参数上限与机器人档案限幅后输出——保证真机可执行；
    - **无输入超时**（input_timeout，默认 0.35 s）后目标置零，
      输出平滑回零 = 安全停住；
    - 从没收到过输入时输出零动作（不会自己乱跑）。
    外部控制优先于任何自主逻辑：该策略不读 opponent，不做自主决策。
    """

    id = "human"
    name = "真机键盘"
    description = "真人键盘/遥控：无输入时安全停住，输入经平滑与限幅后下发给机器人。"
    tags = ("external", "human", "teleop")
    _SALT = 0x40D0_5EED

    params_schema = (
        ParamSpec("max_vx", "前进速度上限(m/s)", "float", 0.80, 0.10, 1.20, 0.05,
                  description="真人控制允许的最大前进速度"),
        ParamSpec("max_vy", "横移速度上限(m/s)", "float", 0.40, 0.10, 0.50, 0.05,
                  description="真人控制允许的最大横移速度"),
        ParamSpec("max_wz", "转向上限(rad/s)", "float", 2.00, 0.20, 2.60, 0.10,
                  description="真人控制允许的最大偏航角速度"),
        ParamSpec("smoothing", "输入跟随系数", "float", 0.25, 0.05, 0.95, 0.05,
                  description="每 20 ms 决策周期向目标输入靠拢的比例：越大越跟手，越小越柔和"),
        ParamSpec("input_timeout", "输入超时(s)", "float", 0.35, 0.05, 1.00, 0.05,
                  description="超过该时长没有新输入，则平滑回零安全停住"),
    )

    # ------------------------------------------------------------------
    # 初始化 / 生命周期
    # ------------------------------------------------------------------
    def __init__(self, **params: object) -> None:
        super().__init__(**params)
        self._target: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_input_t = -1.0e9
        self._input_pending = False

    def _reset_state(self, ctx: object) -> None:
        self._target = (0.0, 0.0, 0.0)
        self._cmd = (0.0, 0.0, 0.0)
        self._last_input_t = -1.0e9
        self._input_pending = False

    # ------------------------------------------------------------------
    # 外部输入接口（Web /api/session/<id>/input 会调用）
    # ------------------------------------------------------------------
    def set_external_input(self, vx: float, vy: float, wz: float) -> None:
        """写入一帧外部输入（机体坐标系：vx 前、vy 左、wz 逆时针）。"""
        p = self.params
        lim = self.limits
        vx_max = min(float(p["max_vx"]), lim.vx_max)
        vy_max = min(float(p["max_vy"]), lim.vy_max)
        wz_max = min(float(p["max_wz"]), lim.wz_max)
        try:
            vx = float(vx)
            vy = float(vy)
            wz = float(wz)
        except (TypeError, ValueError):
            return  # 非法输入直接忽略（保持上一条指令，超时后自会停住）
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(wz)):
            return
        self._target = (
            clamp(vx, lim.vx_min, vx_max),
            clamp(vy, -vy_max, vy_max),
            clamp(wz, -wz_max, wz_max),
        )
        self._input_pending = True

    # ------------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------------
    def act(self, obs: Observation) -> Action:
        self._begin(obs)
        p = self.params
        lim = self.limits

        # 外部输入的到达时间用"首次 act 看到的仿真时间"对齐，避免时序不同步。
        if self._input_pending:
            self._last_input_t = float(obs.t)
            self._input_pending = False

        if obs.round_time_left <= 0.0:
            # 回合已结束（引擎正常不会调用）：硬停，不留残余速度指令。
            self._target = (0.0, 0.0, 0.0)
            self._cmd = (0.0, 0.0, 0.0)
            return Action()
        if float(obs.t) - self._last_input_t > float(p["input_timeout"]):
            self._target = (0.0, 0.0, 0.0)  # 输入超时：安全停住

        # 平滑：把 20 ms 控制周期作为基准，保证不同 dt 下手感一致。
        dt = max(self._dt, 1e-4)
        alpha = 1.0 - (1.0 - float(p["smoothing"])) ** (dt / 0.02)
        alpha = clamp(alpha, 0.0, 1.0)
        self._cmd = tuple(  # type: ignore[assignment]
            c + (tgt - c) * alpha for c, tgt in zip(self._cmd, self._target)
        )

        vx_max = min(float(p["max_vx"]), lim.vx_max)
        vy_max = min(float(p["max_vy"]), lim.vy_max)
        wz_max = min(float(p["max_wz"]), lim.wz_max)
        return Action(
            vx=clamp(self._cmd[0], lim.vx_min, vx_max),
            vy=clamp(self._cmd[1], -vy_max, vy_max),
            wz=clamp(self._cmd[2], -wz_max, wz_max),
        )

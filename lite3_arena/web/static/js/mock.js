/**
 * Mock 后端：在没有任何真实后端时提供完整可演示数据。
 *
 * 覆盖：/api/meta、场地 CRUD、实时对局（含 SSE 模拟流）、回放、
 * 锦标赛（进度 + Elo/矩阵/结局/指标）、缺陷搜索。
 * 数据形状严格对齐 docs/DESIGN.md §10.2.1，保证 mock ↔ 真实后端无缝切换。
 *
 * 仅在 `?mock=1` 或 /api/meta 不可用时启用，不参与真实仿真。
 */

import { ensureCCW, centroid, signedClearance } from './geometry.js';

/* ------------------------------------------------------------------ */
/* 确定性伪随机（不用于真实仿真，仅 mock 数据）                        */
/* ------------------------------------------------------------------ */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < String(str).length; i += 1) {
    h ^= String(str).charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function round3(v) {
  return Math.round(v * 1000) / 1000;
}

function pick(rng, list) {
  return list[Math.floor(rng() * list.length) % list.length];
}

/* ------------------------------------------------------------------ */
/* 场地预设                                                            */
/* ------------------------------------------------------------------ */

function regularPolygon(cx, cy, radius, n, phase = Math.PI / 2) {
  const pts = [];
  for (let i = 0; i < n; i += 1) {
    const a = phase + (i * 2 * Math.PI) / n;
    pts.push([cx + radius * Math.cos(a), cy + radius * Math.sin(a)]);
  }
  return ensureCCW(pts);
}

function starPolygon(cx, cy, rOuter, rInner, n) {
  const pts = [];
  for (let i = 0; i < n * 2; i += 1) {
    const r = i % 2 === 0 ? rOuter : rInner;
    const a = Math.PI / 2 + (i * Math.PI) / n;
    pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
  }
  return ensureCCW(pts);
}

const RAW_ARENAS = [
  {
    id: 'square_3m',
    name: '标准方场（≈5 m 圆）',
    description: '4.43 m×4.43 m 正方形，面积≈19.63 m²，基础对抗场地。',
    tags: ["preset", "regular", "easy"],
    polygon: [[-2.216,-2.216],[2.216,-2.216],[2.216,2.216],[-2.216,2.216]],
  },
  {
    id: 'square_4m',
    name: '正六边形（≈5 m 圆）',
    description: '外接直径≈5.5 m 的正六边形，面积≈19.63 m²；历史 id 为 square_4m。',
    tags: ["preset", "regular"],
    polygon: [[2.749,0.0],[1.375,2.381],[-1.375,2.381],[-2.749,0.0],[-1.375,-2.381],[1.375,-2.381]],
  },
  {
    id: 'circle_4m',
    name: '圆形（直径 5 m）',
    description: '32 边近似圆形，直径≈5.02 m，面积≈19.63 m²，无死角。',
    tags: ["preset", "round"],
    polygon: [[2.508,0.0],[2.46,0.489],[2.317,0.96],[2.085,1.393],[1.773,1.773],[1.393,2.085],[0.96,2.317],[0.489,2.46],[0.0,2.508],[-0.489,2.46],[-0.96,2.317],[-1.393,2.085],[-1.773,1.773],[-2.085,1.393],[-2.317,0.96],[-2.46,0.489],[-2.508,0.0],[-2.46,-0.489],[-2.317,-0.96],[-2.085,-1.393],[-1.773,-1.773],[-1.393,-2.085],[-0.96,-2.317],[-0.489,-2.46],[-0.0,-2.508],[0.489,-2.46],[0.96,-2.317],[1.393,-2.085],[1.773,-1.773],[2.085,-1.393],[2.317,-0.96],[2.46,-0.489]],
  },
  {
    id: 'octagon_5m',
    name: '八边形（≈5 m 圆）',
    description: '外接直径≈4.87 m 的正八边形，面积≈19.63 m²，折角处是逼出对手的关键。',
    tags: ["preset", "regular"],
    polygon: [[2.434,1.008],[1.008,2.434],[-1.008,2.434],[-2.434,1.008],[-2.434,-1.008],[-1.008,-2.434],[1.008,-2.434],[2.434,-1.008]],
  },
  {
    id: 'rect_5x3',
    name: '长方形（≈5 m 圆）',
    description: '5.72 m×3.43 m 长方形，面积≈19.63 m²，横向空间大，适合绕行与边线压制。',
    tags: ["preset", "regular"],
    polygon: [[-2.86,-1.716],[2.86,-1.716],[2.86,1.716],[-2.86,1.716]],
  },
  {
    id: 'lshape',
    name: 'L 形（≈5 m 圆）',
    description: '外接 5×5 m 的 L 形凹角场地，面积≈19.63 m²，凹角处极易被逼出界。',
    tags: ["preset", "irregular", "concave"],
    polygon: [[-2.133,-2.133],[2.867,-2.133],[2.867,0.55],[0.55,0.55],[0.55,2.867],[-2.133,2.867]],
  },
  {
    id: 'hourglass',
    name: '沙漏（≈5 m 圆）',
    description: '外接 5.0×5.3 m 的沙漏形窄腰场地，面积≈19.63 m²，腰部对抗最激烈。',
    tags: ["preset", "irregular", "concave"],
    polygon: [[-2.5,-2.663],[2.5,-2.663],[2.5,-1.0],[0.75,-1.0],[0.75,1.0],[2.5,1.0],[2.5,2.663],[-2.5,2.663],[-2.5,1.0],[-0.75,1.0],[-0.75,-1.0],[-2.5,-1.0]],
  },
  {
    id: 'dumbbell',
    name: '哑铃（≈5 m 圆）',
    description: '外接 5.1×4.7 m 的哑铃形场地，面积≈19.63 m²，分隔与反分割实验场。',
    tags: ["preset", "irregular", "concave"],
    polygon: [[-2.563,-2.366],[-0.69,-2.366],[-0.69,-0.69],[0.69,-0.69],[0.69,-2.366],[2.563,-2.366],[2.563,2.366],[0.69,2.366],[0.69,0.69],[-0.69,0.69],[-0.69,2.366],[-2.563,2.366]],
  },
  {
    id: 'star6',
    name: '六角星（≈5 m 圆）',
    description: '外接≈5.8 m 的六角星场地，面积≈19.63 m²，六个尖角都是危险区。',
    tags: ["preset", "irregular", "hard"],
    polygon: [[0.0,2.886],[-1.134,1.964],[-2.499,1.443],[-2.268,0.0],[-2.499,-1.443],[-1.134,-1.964],[-0.0,-2.886],[1.134,-1.964],[2.499,-1.443],[2.268,-0.0],[2.499,1.443],[1.134,1.964]],
  },
  {
    id: 'polygon6_irregular',
    name: '不规则六边形（≈5 m 圆）',
    description: '外接≈6.0 m 的不规则六边形，面积≈19.63 m²，边角不对称，考验适应能力。',
    tags: ["preset", "irregular"],
    polygon: [[-2.664,-1.527],[0.444,-2.273],[3.055,-0.781],[2.309,1.706],[-0.675,2.327],[-2.913,0.587]],
  }
];

function arenaSpec(raw) {
  return {
    id: raw.id,
    name: raw.name,
    polygon: raw.polygon.map((p) => [round3(p[0]), round3(p[1])]),
    description: raw.description || '',
    tags: raw.tags || [],
    spawns: raw.spawns || null,
  };
}

/* ------------------------------------------------------------------ */
/* 策略元数据（形状 = strategy_meta()）                                 */
/* ------------------------------------------------------------------ */

function P(key, label, type, def, min = null, max = null, step = null, choices = null, description = '') {
  return { key, label, type, default: def, min, max, step, choices, description };
}

function strategyDef(id, name, description, tags, params) {
  return {
    id,
    name,
    description,
    tags,
    params,
    module: 'lite3_arena.strategies.builtins',
    doc: description,
    kind: id === 'human' ? 'external' : 'builtin',
  };
}

const MOCK_STRATEGIES = [
  strategyDef('hold_center', '守中待机', '占据场地中心，等待对手失误；离边界远、容错高，但压制力弱。', ['defensive', 'baseline'], [
    P('keep_radius', '守中半径', 'float', 0.6, 0.2, 2.0, 0.05, null, '超过该半径时主动回到中心（m）'),
    P('aggression', '激进程度', 'float', 0.35, 0.0, 1.0, 0.05, null, '0=完全守中，1=主动逼抢'),
    P('search_turn', '搜索转速', 'float', 0.8, 0.2, 2.6, 0.1, null, '丢失对手时的原地搜索角速度（rad/s）'),
  ]),
  strategyDef('keep_distance', '保持距离', '与对手维持固定距离，像弹簧一样进退，试探对手节奏。', ['defensive', 'control'], [
    P('target_dist', '目标距离', 'float', 1.6, 0.8, 3.0, 0.1, null, '期望保持的双方间距（m）'),
    P('speed', '移动速度', 'float', 0.8, 0.3, 1.2, 0.05, null, '常规移动速度（m/s）'),
    P('backoff_gain', '后撤增益', 'float', 1.2, 0.2, 3.0, 0.1, null, '对手逼近时的后撤强度'),
  ]),
  strategyDef('orbit', '环绕压制', '绕对手做圆周运动，保持切向速度，把对手慢慢挤向边界。', ['aggressive', 'pressure'], [
    P('radius', '环绕半径', 'float', 1.4, 0.8, 2.6, 0.1, null, '环绕圆半径（m）'),
    P('angular_gain', '切向增益', 'float', 1.8, 0.5, 3.5, 0.1, null, '切向转向强度'),
    P('speed', '环绕速度', 'float', 1.0, 0.4, 1.2, 0.05, null, '圆周运动速度（m/s）'),
  ]),
  strategyDef('bulldoze', '蛮力强推', '径直朝对手推进，用持续的正面压力逼其后退到边界。', ['aggressive'], [
    P('speed', '推进速度', 'float', 1.15, 0.5, 1.2, 0.05, null, '正面推进速度（m/s）'),
    P('lead', '预判提前量', 'float', 0.3, 0.0, 1.0, 0.05, null, '朝对手未来位置的提前量（s）'),
    P('turn_gain', '转向增益', 'float', 2.2, 0.5, 4.0, 0.1, null, '朝向对准对手的比例增益'),
  ]),
  strategyDef('feint_bait', '假动作诱骗', '周期性做出冲撞假动作，骗对手提前闪避，再抓空档。', ['aggressive', 'trick'], [
    P('feint_period', '假动作周期', 'float', 1.6, 0.5, 4.0, 0.1, null, '一次假动作的完整周期（s）'),
    P('feint_amp', '假动作幅度', 'float', 0.9, 0.2, 2.0, 0.1, null, '横向假动作的速度幅度（m/s）'),
    P('commit_time', '真突破时长', 'float', 0.7, 0.2, 2.0, 0.05, null, '抓住空档后的真冲时长（s）'),
    P('speed', '冲击速度', 'float', 1.0, 0.4, 1.2, 0.05, null, '真突破时的速度（m/s）'),
    P('mode', '诱骗模式', 'choice', 'aggressive', null, null, null, ['aggressive', 'defensive'], '假动作的进攻方向选择'),
  ]),
  strategyDef('herd_edge', '赶边压制', '像牧羊犬一样把对手往边界赶，利用场地边缘取胜。', ['aggressive', 'pressure'], [
    P('push_bias', '赶边权重', 'float', 0.7, 0.0, 1.0, 0.05, null, '朝边界方向的推力权重'),
    P('speed', '移动速度', 'float', 1.0, 0.4, 1.2, 0.05, null, '追压速度（m/s）'),
    P('edge_margin', '安全边距', 'float', 0.5, 0.2, 1.2, 0.05, null, '自己离边界的安全距离（m）'),
  ]),
  strategyDef('edge_guard', '护边反击', '紧贴安全区活动，等对手逼近边界时反击其侧翼。', ['defensive', 'counter'], [
    P('safety_margin', '安全边距', 'float', 0.55, 0.25, 1.2, 0.05, null, '保持在距边界的安全距离内（m）'),
    P('pivot_speed', '转向速度', 'float', 0.7, 0.2, 1.2, 0.05, null, '绕行/转向速度（m/s）'),
    P('retreat_gain', '撤退增益', 'float', 1.5, 0.3, 3.0, 0.1, null, '贴边时的回中强度'),
  ]),
  strategyDef('random_walk', '随机游走', '随机漫步基线，用来测对手的稳定性和鲁棒性。', ['baseline', 'random'], [
    P('speed', '游走速度', 'float', 0.6, 0.2, 1.2, 0.05, null, '随机游走速度（m/s）'),
    P('turn_rate', '转向随机强度', 'float', 1.2, 0.0, 3.0, 0.1, null, '随机转向角速度幅度（rad/s）'),
  ]),
  strategyDef('mirror', '镜像模仿', '实时模仿对手上一帧的转向与速度，用其人之道还治其人之身。', ['trick', 'baseline'], [
    P('gain', '镜像增益', 'float', 1.0, 0.3, 3.0, 0.1, null, '镜像动作的放大系数'),
    P('delay_frames', '延迟帧数', 'int', 3, 0, 12, 1, null, '延迟多少个控制周期再镜像'),
  ]),
  strategyDef('tail_chase', '尾随追击', '咬住对手尾部持续施压，不给对方转身空间。', ['aggressive'], [
    P('follow_dist', '跟随距离', 'float', 0.9, 0.5, 2.0, 0.05, null, '期望的追击间距（m）'),
    P('speed', '追击速度', 'float', 1.1, 0.4, 1.2, 0.05, null, '追击速度（m/s）'),
    P('angle_gain', '方位增益', 'float', 2.0, 0.5, 4.0, 0.1, null, '对准对手尾部的转向增益'),
  ]),
  strategyDef('panic_evader', '恐慌逃逸', '察觉危险立即全速背离，行为不稳定，容易被诱骗。', ['defensive', 'baseline'], [
    P('panic_radius', '恐慌半径', 'float', 1.2, 0.6, 2.5, 0.05, null, '进入该距离触发全速逃离（m）'),
    P('sprint', '冲刺速度', 'float', 1.2, 0.6, 1.2, 0.05, null, '恐慌时的冲刺速度（m/s）'),
    P('jitter', '抖动幅度', 'float', 0.3, 0.0, 1.0, 0.05, null, '恐慌时的横向抖动'),
  ]),
  strategyDef('pid_chaser', 'PID 追击', '经典 PID 追击控制器，稳态跟踪好，是各类 bug 搜索的常用对手。', ['aggressive', 'baseline'], [
    P('kp', '比例增益 Kp', 'float', 1.6, 0.2, 4.0, 0.1, null, '朝向误差的比例增益'),
    P('ki', '积分增益 Ki', 'float', 0.05, 0.0, 0.5, 0.01, null, '消除稳态误差的积分增益'),
    P('kd', '微分增益 Kd', 'float', 0.2, 0.0, 1.5, 0.05, null, '抑制超调的微分增益'),
    P('max_speed', '最大速度', 'float', 1.1, 0.4, 1.2, 0.05, null, '追击最大速度（m/s）'),
  ]),
  strategyDef('fsm_bait', '状态机诱骗', '用有限状态机执行"诱-闪-突"三段式套路，对抗慢速对手效果显著。', ['trick', 'aggressive'], [
    P('state_time', '状态切换时长', 'float', 1.2, 0.4, 3.0, 0.1, null, '每个状态持续时间（s）'),
    P('bait_depth', '诱敌深度', 'float', 0.8, 0.2, 2.0, 0.1, null, '诱敌时靠近对手的距离（m）'),
    P('strike_speed', '突进速度', 'float', 1.15, 0.5, 1.2, 0.05, null, '突进阶段速度（m/s）'),
  ]),
  strategyDef('human', '键盘真人', '真人用键盘控制（W/S 前后、A/D 横移、Q/E 转向），用于人机对抗演示。', ['external', 'human'], [
    P('speed', '移动速度', 'float', 0.8, 0.2, 1.2, 0.05, null, '键盘控制的最大移动速度（m/s）'),
    P('turn_speed', '转向速度', 'float', 1.6, 0.4, 2.6, 0.1, null, '键盘控制的最大角速度（rad/s）'),
  ]),
];

/* ------------------------------------------------------------------ */
/* 预设档案                                                            */
/* ------------------------------------------------------------------ */

const ROBOTS = [
  {
    id: 'lite3_pro', name: 'Lite3 Pro（标定）', description: '默认标定档案，接近真机可执行能力。',
    mass_kg: 12.9, body_length_m: 0.61, body_width_m: 0.37,
    vx_max: 1.2, vx_min: -0.6, vy_max: 0.5, wz_max: 2.6,
    a_forward_max: 5.0, a_backward_max: 4.0, a_lateral_max: 3.5, alpha_max: 10.0,
    vel_tau: 0.12, yaw_tau: 0.08, brake_decel: 6.0, actuation_latency_s: 0.03, command_deadband: 0.015,
  },
  {
    id: 'lite3_fast', name: 'Lite3 Fast（激进）', description: '更高速度与加速度，用于极限边界实验。',
    mass_kg: 12.9, body_length_m: 0.61, body_width_m: 0.37,
    vx_max: 1.5, vx_min: -0.6, vy_max: 0.6, wz_max: 3.0,
    a_forward_max: 6.5, a_backward_max: 5.0, a_lateral_max: 4.0, alpha_max: 12.0,
    vel_tau: 0.1, yaw_tau: 0.07, brake_decel: 7.5, actuation_latency_s: 0.03, command_deadband: 0.015,
  },
  {
    id: 'lite3_slow', name: 'Lite3 Slow（对照）', description: '低速对照档案，用于验证策略鲁棒性。',
    mass_kg: 12.9, body_length_m: 0.61, body_width_m: 0.37,
    vx_max: 0.7, vx_min: -0.4, vy_max: 0.35, wz_max: 1.8,
    a_forward_max: 3.0, a_backward_max: 2.5, a_lateral_max: 2.0, alpha_max: 7.0,
    vel_tau: 0.16, yaw_tau: 0.1, brake_decel: 4.0, actuation_latency_s: 0.04, command_deadband: 0.015,
  },
];

const SENSORS = [
  {
    id: 'ideal', name: '理想感知', description: '无噪声、无延迟、FOV 360°，用于算法调试与对照实验。',
    fov_deg: 360, range_m: 8.0, detect_hz: 50, detect_latency_s: 0,
    pos_noise_std: 0, vel_noise_std: 0, heading_noise_std_deg: 0, lost_after_s: 999,
    odom_drift_mps: 0, gyro_bias_dps: 0, self_pos_noise_std: 0, self_vel_noise_std: 0,
    self_heading_noise_std_deg: 0, exact_arena: true,
  },
  {
    id: 'realistic', name: '真实感知', description: '默认档案：前向相机 + 测量噪声 + 里程计漂移 + 执行延迟。',
    fov_deg: 150, range_m: 6.0, detect_hz: 20, detect_latency_s: 0.08,
    pos_noise_std: 0.05, vel_noise_std: 0.1, heading_noise_std_deg: 6, lost_after_s: 2.0,
    odom_drift_mps: 0.03, gyro_bias_dps: 0.5, self_pos_noise_std: 0.01, self_vel_noise_std: 0.02,
    self_heading_noise_std_deg: 0.3, exact_arena: true,
  },
  {
    id: 'harsh', name: '严苛感知', description: '窄 FOV、大延迟、强噪声，用来卡策略的感知 bug。',
    fov_deg: 100, range_m: 4.5, detect_hz: 15, detect_latency_s: 0.15,
    pos_noise_std: 0.12, vel_noise_std: 0.2, heading_noise_std_deg: 12, lost_after_s: 1.2,
    odom_drift_mps: 0.05, gyro_bias_dps: 1.2, self_pos_noise_std: 0.02, self_vel_noise_std: 0.04,
    self_heading_noise_std_deg: 0.8, exact_arena: true,
  },
];

const RULES = [
  {
    id: 'official_corrected', name: '官方规则（更正版）', description: '碰撞判负、身体压线出界、3 回合 × 45s、超时平局。',
    contact_mode: 'fault', boundary_mode: 'body', boundary_margin_m: 0.0,
    round_seconds: 45.0, rounds: 3, inter_round_seconds: 1.0,
    timeout_outcome: 'draw', sudden_death: false, max_match_seconds: 240.0,
    push_collision_speed_mps: 0.8,
  },
  {
    id: 'experiment_push', name: '实验推挤模式', description: '允许身体推挤、不判碰撞，用于研究接触推演。',
    contact_mode: 'push', boundary_mode: 'body', boundary_margin_m: 0.0,
    round_seconds: 45.0, rounds: 3, inter_round_seconds: 1.0,
    timeout_outcome: 'draw', sudden_death: false, max_match_seconds: 240.0,
    push_collision_speed_mps: 0.8,
  },
];

const SPAWNS = [
  { id: 'symmetric', name: '对称出生', description: '沿场地质心对称放置，朝向对方。', mode: 'symmetric', separation_m: 1.6, jitter_pos_m: 0.15, jitter_heading_deg: 8, min_boundary_clearance_m: 0.45, fixed: null },
  { id: 'random', name: '随机出生', description: '在场内按净空要求拒绝采样随机放置。', mode: 'random', separation_m: 1.6, jitter_pos_m: 0.3, jitter_heading_deg: 20, min_boundary_clearance_m: 0.45, fixed: null },
  { id: 'fixed', name: '固定出生点', description: '使用场地固定的两个出生点。', mode: 'fixed', separation_m: 1.6, jitter_pos_m: 0, jitter_heading_deg: 0, min_boundary_clearance_m: 0.45, fixed: null },
  { id: 'near_edge', name: '贴边出生', description: '把狗放在边界附近，用于缺陷搜索。', mode: 'near_edge', separation_m: 1.6, jitter_pos_m: 0.1, jitter_heading_deg: 5, min_boundary_clearance_m: 0.25, fixed: null },
];

export const MOCK_DEMO_REPLAYS = [
  { replay_id: 'demo_replay_001', created_at: '2026-11-20T21:18:04', path: 'results/replays/demo_replay_001.json', a: 'bulldoze', b: 'panic_evader' },
  { replay_id: 'demo_replay_002', created_at: '2026-11-20T21:24:37', path: 'results/replays/demo_replay_002.json', a: 'feint_bait', b: 'edge_guard' },
  { replay_id: 'demo_replay_003', created_at: '2026-11-20T21:31:52', path: 'results/replays/demo_replay_003.json', a: 'orbit', b: 'keep_distance' },
];

/* ------------------------------------------------------------------ */
/* 策略“性格”用于 mock 对局模拟                                         */
/* ------------------------------------------------------------------ */

const TRAITS = {
  hold_center: { aggr: 0.25, speed: 0.85, dist: 0.7, jitter: 0.1 },
  keep_distance: { aggr: 0.3, speed: 0.8, dist: 1.6, jitter: 0.2 },
  orbit: { aggr: 0.6, speed: 0.95, dist: 1.3, jitter: 0.3 },
  bulldoze: { aggr: 0.95, speed: 1.1, dist: 0.0, jitter: 0.05 },
  feint_bait: { aggr: 0.7, speed: 0.95, dist: 0.6, jitter: 0.55 },
  herd_edge: { aggr: 0.8, speed: 1.0, dist: 0.8, jitter: 0.25 },
  edge_guard: { aggr: 0.45, speed: 0.75, dist: 0.9, jitter: 0.15 },
  random_walk: { aggr: 0.3, speed: 0.55, dist: 1.2, jitter: 0.9 },
  mirror: { aggr: 0.5, speed: 0.9, dist: 1.0, jitter: 0.2 },
  tail_chase: { aggr: 0.85, speed: 1.05, dist: 0.35, jitter: 0.1 },
  panic_evader: { aggr: 0.1, speed: 1.05, dist: 2.2, jitter: 0.6 },
  pid_chaser: { aggr: 0.8, speed: 1.0, dist: 0.4, jitter: 0.1 },
  fsm_bait: { aggr: 0.75, speed: 1.0, dist: 0.7, jitter: 0.45 },
  human: { aggr: 0.5, speed: 0.9, dist: 1.0, jitter: 0.1 },
};

const STRENGTH = {
  hold_center: 0.42,
  keep_distance: 0.5,
  orbit: 0.62,
  bulldoze: 0.7,
  feint_bait: 0.68,
  herd_edge: 0.72,
  edge_guard: 0.55,
  random_walk: 0.3,
  mirror: 0.48,
  tail_chase: 0.64,
  panic_evader: 0.35,
  pid_chaser: 0.58,
  fsm_bait: 0.66,
  human: 0.6,
};

const RISKY = new Set(['bulldoze', 'herd_edge', 'orbit', 'tail_chase', 'fsm_bait']);

/* ------------------------------------------------------------------ */
/* 预设查找                                                            */
/* ------------------------------------------------------------------ */

function findPreset(list, value, fallbackId) {
  if (value && typeof value === 'object') return value;
  const found = list.find((p) => p.id === value || p.name === value);
  if (found) return found;
  return list.find((p) => p.id === fallbackId) || list[0];
}

function agentSpec(bodyAgent, index) {
  const strat = bodyAgent?.strategy || {};
  const id = typeof strat === 'string' ? strat : strat.id || 'hold_center';
  const meta = MOCK_STRATEGIES.find((s) => s.id === id);
  const params = {};
  for (const p of meta?.params || []) params[p.key] = p.default;
  Object.assign(params, strat.params || {});
  return {
    strategy: { id, params, display_name: strat.display_name || meta?.name || id },
    robot: findPreset(ROBOTS, bodyAgent?.robot, 'lite3_pro'),
    sensor: findPreset(SENSORS, bodyAgent?.sensor, 'realistic'),
    display_name: bodyAgent?.display_name || (index === 0 ? 'A 队' : 'B 队'),
  };
}

/* ------------------------------------------------------------------ */
/* 实时对局模拟                                                         */
/* ------------------------------------------------------------------ */

class MockSession {
  constructor(mock, body) {
    this.mock = mock;
    this.id = `mock_sess_${Math.random().toString(36).slice(2, 8)}`;
    this.speed = Math.min(8, Math.max(0.25, Number(body.speed) || 1));
    this.human = false;
    this.externalInput = { vx: 0, vy: 0, wz: 0 };
    this.subscribers = new Set();
    this.timer = null;
    this.pendingSse = [];
    this.lastSnapshot = null;
    this.replayId = `replay_${this.id}`;
    this.body = body;
    this.config = this.buildConfig(body);
    this.resetState();
  }

  buildConfig(body) {
    const arena = Array.isArray(body?.arena?.polygon)
      ? arenaSpec({
          id: body.arena.id || `custom_${hashString(JSON.stringify(body.arena.polygon)).toString(16).slice(0, 8)}`,
          name: body.arena.name || '自定义场地',
          polygon: body.arena.polygon,
          description: body.arena.description || '',
          tags: body.arena.tags || ['custom'],
          spawns: body.arena.spawns || null,
        })
      : arenaSpec(RAW_ARENAS.find((a) => a.id === body?.arena?.arena_id) || RAW_ARENAS[0]);
    const agents = [agentSpec(body?.agents?.[0], 0), agentSpec(body?.agents?.[1], 1)];
    const rules = { ...findPreset(RULES, body?.rules, 'official_corrected') };
    const spawn = { ...findPreset(SPAWNS, body?.spawn, 'symmetric') };
    this.human = agents.some((a) => a.strategy.id === 'human');
    return {
      arena,
      agents,
      rules,
      spawn,
      seed: Number(body?.seed) || 0,
      dt: 0.01,
      control_hz: 50,
      viz_hz: 30,
      backend: body?.backend === 'mujoco' ? 'mujoco' : 'planar',
      record: true,
      max_sim_seconds: 300,
    };
  }

  resetState() {
    const { arena, spawn, seed, rules } = this.config;
    const rng = mulberry32(hashString(`${seed}:${arena.id}:spawn`));
    const c = centroid(arena.polygon);
    const sep = Math.min(spawn.separation_m || 1.6, 2.4);
    const jitter = (spawn.jitter_pos_m || 0) * 0.5;
    const A = [c[0] - sep / 2 + (rng() - 0.5) * jitter, c[1] + (rng() - 0.5) * jitter];
    const B = [c[0] + sep / 2 + (rng() - 0.5) * jitter, c[1] + (rng() - 0.5) * jitter];
    this.dogs = [
      this.makeDog(0, A, 0.0, rng),
      this.makeDog(1, B, Math.PI, rng),
    ];
    this.t = 0;
    this.status = 'ready';
    this.roundIndex = 0;
    this.roundTimeLeft = rules.round_seconds || 45;
    this.scores = [0, 0];
    this.events = [];
    this.pendingEvents = [];
    this.roundResults = [];
    this.frames = [];
    this.frameAccum = 0;
    this.interTimer = 0;
    this.result = null;
    this.closest = Infinity;
    this.nearMiss = 0;
    this.rng = mulberry32(hashString(`${seed}:sim`));
    this.pushEvent('match_start', [], '比赛开始（Mock 演示数据）');
    this.pushEvent('round_start', [], `第 1 回合开始 · ${arena.name}`);
  }

  makeDog(id, pos, heading, rng) {
    return {
      id,
      pos: [pos[0], pos[1]],
      heading,
      vel: [0, 0],
      yawRate: 0,
      speed: 0,
      dist: 0,
      maxSpeed: 0,
      minClear: Infinity,
      dangerTime: 0,
      idleTime: 0,
      yawReversals: 0,
      lastYawSign: 0,
      believed: [pos[0] + (rng() - 0.5) * 0.12, pos[1] + (rng() - 0.5) * 0.12, heading],
      drift: [(rng() - 0.5) * 0.2, (rng() - 0.5) * 0.2],
      contact: false,
      mobilityOk: true,
    };
  }

  get finished() {
    return this.status === 'match_end';
  }

  pushEvent(type, dogs, text, data = {}) {
    const ev = { t: round3(this.t), type, dogs, text, data };
    this.pendingEvents.push(ev);
    this.events.push(ev);
    if (this.events.length > 400) this.events.splice(0, this.events.length - 400);
  }

  start() {
    if (this.status === 'match_end') {
      this.resetState();
    }
    this.status = 'running';
  }

  pause() {
    if (this.status === 'running' || this.status === 'round_end') this.status = 'paused';
  }

  resume() {
    if (this.status === 'paused') this.status = 'running';
  }

  reset() {
    this.resetState();
    this.emitSnapshot();
  }

  step() {
    if (this.status === 'paused' || this.status === 'ready') {
      this.advance(0.05);
      this.emitSnapshot();
    }
  }

  /* ---------------------- 运动学模拟 ---------------------- */

  advance(dtSim) {
    if (this.status === 'match_end') return;
    if (this.status === 'ready') this.status = 'running';
    let remain = dtSim;
    let guard = 0;
    while (remain > 1e-6 && guard < 30 && this.status !== 'match_end') {
      const dt = Math.min(0.02, remain);
      remain -= dt;
      guard += 1;
      if (this.status === 'paused') break;
      if (this.status === 'round_end') {
        this.t += dt;
        this.interTimer -= dt;
        if (this.interTimer <= 0) {
          if (this.roundIndex + 1 >= this.config.rules.rounds) {
            this.finishMatch();
          } else {
            this.roundIndex += 1;
            this.spawnRound();
            this.status = 'running';
            this.pushEvent('round_start', [], `第 ${this.roundIndex + 1} 回合开始`);
          }
        }
        continue;
      }
      this.t += dt;
      this.roundTimeLeft = Math.max(0, this.roundTimeLeft - dt);
      this.updateDogs(dt);
      this.checkRoundEnd();
      this.frameAccum += dt;
      if (this.frameAccum >= 1 / 30) {
        this.frameAccum = 0;
        this.recordFrame();
      }
      if (this.status === 'round_end') {
        this.recordFrame();
      }
    }
  }

  spawnRound() {
    const { arena, spawn, seed } = this.config;
    const c = centroid(arena.polygon);
    const rng = mulberry32(hashString(`${seed}:${this.roundIndex}:${arena.id}`));
    const sep = Math.min(spawn.separation_m || 1.6, 2.4) + (rng() - 0.5) * 0.2;
    this.dogs = [
      this.makeDog(0, [c[0] - sep / 2, c[1] + (rng() - 0.5) * 0.2], (rng() - 0.5) * 0.2, rng),
      this.makeDog(1, [c[0] + sep / 2, c[1] + (rng() - 0.5) * 0.2], Math.PI + (rng() - 0.5) * 0.2, rng),
    ];
    this.roundTimeLeft = this.config.rules.round_seconds || 45;
  }

  updateDogs(dt) {
    const [A, B] = this.dogs;
    for (let i = 0; i < this.dogs.length; i += 1) {
      const dog = this.dogs[i];
      const other = this.dogs[1 - i];
      const agent = this.config.agents[i];
      const stratId = agent.strategy.id;
      const trait = TRAITS[stratId] || { aggr: 0.5, speed: 0.9, dist: 1.0, jitter: 0.2 };
      if (stratId === 'human') {
        const inp = this.externalInput;
        dog.heading += inp.wz * dt;
        const c = Math.cos(dog.heading);
        const s = Math.sin(dog.heading);
        dog.vel = [c * inp.vx - s * inp.vy, s * inp.vx + c * inp.vy];
        dog.pos = [dog.pos[0] + dog.vel[0] * dt, dog.pos[1] + dog.vel[1] * dt];
        dog.speed = Math.hypot(dog.vel[0], dog.vel[1]);
      } else {
        const dx = other.pos[0] - dog.pos[0];
        const dy = other.pos[1] - dog.pos[1];
        const dist = Math.hypot(dx, dy) || 1e-6;
        let desired = Math.atan2(dy, dx);
        if (trait.aggr < 0.5 && dist < trait.dist) {
          desired = Math.atan2(-dy, -dx);
        } else if (trait.aggr < 0.5) {
          desired += Math.PI / 2 - 0.25;
        }
        desired += (this.rng() - 0.5) * (0.02 + trait.jitter * 0.07);
        // 边界规避：离边界越近越朝向质心
        const clear = signedClearance(dog.pos, this.config.arena.polygon);
        const center = centroid(this.config.arena.polygon);
        if (clear < 0.6) {
          const toCenter = Math.atan2(center[1] - dog.pos[1], center[0] - dog.pos[0]);
          const w = Math.min(1, (0.6 - clear) / 0.6);
          const vx = Math.cos(desired) * (1 - w) + Math.cos(toCenter) * w;
          const vy = Math.sin(desired) * (1 - w) + Math.sin(toCenter) * w;
          desired = Math.atan2(vy, vx);
        }
        let dHead = desired - dog.heading;
        while (dHead > Math.PI) dHead -= 2 * Math.PI;
        while (dHead < -Math.PI) dHead += 2 * Math.PI;
        const maxTurn = 2.2 * dt;
        dog.heading += Math.max(-maxTurn, Math.min(maxTurn, dHead * 4 * dt));
        const targetSpeed =
          trait.speed * (stratId === 'random_walk' ? 0.8 : 1.0) * Math.min(1, Math.max(0.3, dist / 1.2)) * (clear < 0.28 ? 0.5 : 1);
        dog.speed += (targetSpeed - dog.speed) * Math.min(1, dt * 6);
        dog.vel = [Math.cos(dog.heading) * dog.speed, Math.sin(dog.heading) * dog.speed];
        dog.pos = [dog.pos[0] + dog.vel[0] * dt, dog.pos[1] + dog.vel[1] * dt];
      }
      // 统计
      dog.dist += Math.hypot(dog.vel[0], dog.vel[1]) * dt;
      dog.maxSpeed = Math.max(dog.maxSpeed, Math.hypot(dog.vel[0], dog.vel[1]));
      const clear = signedClearance(dog.pos, this.config.arena.polygon);
      dog.minClear = Math.min(dog.minClear, clear);
      if (clear < 0.3) dog.dangerTime += dt;
      if (Math.hypot(dog.vel[0], dog.vel[1]) < 0.05) dog.idleTime += dt;
      if (Math.abs(dog.heading - (dog.lastHeading || dog.heading)) > 0.002) {
        const sign = Math.sign(dog.heading - (dog.lastHeading || dog.heading));
        if (sign !== dog.lastYawSign) dog.yawReversals += 1;
        dog.lastYawSign = sign;
      }
      dog.lastHeading = dog.heading;
      // “认知”位置：真实值 + 缓慢漂移/噪声，用于调试叠加
      dog.drift[0] += (this.rng() - 0.5) * dt * 0.35;
      dog.drift[1] += (this.rng() - 0.5) * dt * 0.35;
      dog.drift[0] = Math.max(-0.32, Math.min(0.32, dog.drift[0]));
      dog.drift[1] = Math.max(-0.32, Math.min(0.32, dog.drift[1]));
      dog.believed = [
        dog.pos[0] + dog.drift[0] + (this.rng() - 0.5) * 0.01,
        dog.pos[1] + dog.drift[1] + (this.rng() - 0.5) * 0.01,
        dog.heading + (this.rng() - 0.5) * 0.03,
      ];
      dog.contact = false;
    }
    // 距离统计 + 碰撞
    const [a, b] = this.dogs;
    const d = Math.hypot(a.pos[0] - b.pos[0], a.pos[1] - b.pos[1]);
    if (d < this.closest) this.closest = d;
    if (d < 0.55 && d > 0.4) this.nearMiss += 1;
    if (d < 0.4) {
      a.contact = true;
      b.contact = true;
    }
    // 危险接近事件（节流：每 2.5s 最多一次）
    const minClear = Math.min(...this.dogs.map((dg) => signedClearance(dg.pos, this.config.arena.polygon)));
    if (minClear < 0.5 && this.t - (this.lastNearEdgeT || -99) > 2.5) {
      this.lastNearEdgeT = this.t;
      const idx = this.dogs.findIndex((dg) => signedClearance(dg.pos, this.config.arena.polygon) < 0.5);
      const clearance = signedClearance(this.dogs[Math.max(0, idx)].pos, this.config.arena.polygon);
      this.pushEvent('near_edge', idx >= 0 ? [idx] : [], `${idx === 0 ? 'A' : 'B'} 队接近边界（净空 ${clearance.toFixed(2)}m）`, {
        pos: this.dogs[Math.max(0, idx)].pos.slice(),
      });
    }
    // 贴身未接触事件
    if (d < 0.7 && d >= 0.4 && this.t - (this.lastNearMissT || -99) > 3.0) {
      this.lastNearMissT = this.t;
      this.pushEvent('near_edge', [0, 1], `双方贴身接近 ${d.toFixed(2)}m（未接触）`, {
        pos: [(a.pos[0] + b.pos[0]) / 2, (a.pos[1] + b.pos[1]) / 2],
      });
    }
    this._lastContact = d < 0.4;
  }

  checkRoundEnd() {
    const arena = this.config.arena.polygon;
    const [a, b] = this.dogs;
    const aOut = signedClearance(a.pos, arena) < 0;
    const bOut = signedClearance(b.pos, arena) < 0;
    if (aOut || bOut) {
      const outcome = aOut && bOut ? 'both_out' : aOut ? 'a_out' : 'b_out';
      const points = aOut && bOut ? [0, 0] : aOut ? [0, 1] : [1, 0];
      const winner = aOut && bOut ? null : aOut ? 1 : 0;
      const who = outcome === 'both_out' ? '双方同时出界' : outcome === 'a_out' ? 'A 队出界' : 'B 队出界';
      const reason =
        outcome === 'both_out'
          ? '双方同一物理步越界：本回合双方均不得分'
          : `${who}（身体压线），对手得 1 分`;
      this.endRound(outcome, winner, points, reason);
      return;
    }
    if (this._lastContact) {
      this.endRound('collision', null, [0, 0], '两狗胶囊体接触：本回合双方均不得分');
      return;
    }
    if (this.roundTimeLeft <= 0) {
      const rules = this.config.rules;
      if (rules.timeout_outcome === 'judge_center') {
        const c = centroid(arena);
        const da = Math.hypot(a.pos[0] - c[0], a.pos[1] - c[1]);
        const db = Math.hypot(b.pos[0] - c[0], b.pos[1] - c[1]);
        if (Math.abs(da - db) < 0.05) {
          this.endRound('timeout_draw', null, [0, 0], '超时且双方距质心接近：平局');
        } else if (da < db) {
          this.endRound('timeout_judge_a', 0, [1, 0], '超时判罚：A 队更靠近场地质心，得 1 分');
        } else {
          this.endRound('timeout_judge_b', 1, [0, 1], '超时判罚：B 队更靠近场地质心，得 1 分');
        }
      } else {
        this.endRound('timeout_draw', null, [0, 0], '回合超时：双方均不得分');
      }
    }
  }

  endRound(outcome, winner, points, reason) {
    this.scores[0] += points[0];
    this.scores[1] += points[1];
    const rr = {
      index: this.roundIndex,
      outcome,
      winner,
      points: [...points],
      duration: round3((this.config.rules.round_seconds || 45) - this.roundTimeLeft),
      reason,
    };
    this.roundResults.push(rr);
    this.pushEvent('round_end', winner == null ? [] : [winner], `第 ${this.roundIndex + 1} 回合结束 · ${reason}`, {
      outcome,
      points,
      pos: this.dogs[outcome === 'a_out' ? 0 : 1]?.pos.slice() || this.dogs[0].pos.slice(),
    });
    this.status = 'round_end';
    this.interTimer = this.config.rules.inter_round_seconds || 1.0;
    this.pendingSse.push({ event: 'round_end', data: { round_index: this.roundIndex, outcome, points: [...points], reason } });
    if (this.roundIndex + 1 >= this.config.rules.rounds) {
      this.finishMatch();
    }
  }

  finishMatch() {
    if (this.status === 'match_end') return;
    this.status = 'match_end';
    const [s0, s1] = this.scores;
    const winner = s0 === s1 ? null : s0 > s1 ? 0 : 1;
    const stats = {
      duration_s: round3(this.t),
      closest_approach_m: round3(Number.isFinite(this.closest) ? this.closest : 0),
      near_miss_count: Math.floor(this.nearMiss / 2),
      dogs: this.dogs.map((dog) => ({
        distance_traveled_m: round3(dog.dist),
        avg_speed: this.t > 0 ? round3(dog.dist / Math.max(0.001, this.t)) : 0,
        max_speed: round3(dog.maxSpeed),
        min_boundary_clearance_m: round3(Number.isFinite(dog.minClear) ? dog.minClear : 0),
        time_in_danger_s: round3(dog.dangerTime),
        yaw_reversals_per_s: this.t > 0 ? round3(dog.yawReversals / this.t) : 0,
        idle_time_s: round3(dog.idleTime),
      })),
      outcomes: this.roundResults.reduce((acc, r) => {
        acc[r.outcome] = (acc[r.outcome] || 0) + 1;
        return acc;
      }, {}),
    };
    this.result = {
      schema_version: 'lite3arena.match.v1',
      config: this.config,
      rounds: this.roundResults.slice(),
      score: [...this.scores],
      winner,
      stats,
      replay_id: this.replayId,
      elapsed_sim_s: round3(this.t),
    };
    const winnerText = winner == null ? '平局' : `${winner === 0 ? 'A 队' : 'B 队'}获胜`;
    this.pushEvent('match_end', winner == null ? [] : [winner], `比赛结束 · ${winnerText} · 比分 ${s0} : ${s1}`, {
      pos: [0, 0],
    });
    this.pendingSse.push({ event: 'match_end', data: { result: this.result } });
    this.recordFrame();
  }

  recordFrame() {
    if (this.frames.length > 5000) return;
    const newEvents = this.pendingEvents.splice(0);
    this.frames.push({
      t: round3(this.t),
      dogs: this.dogs.map((d) => ({
        p: [round3(d.pos[0]), round3(d.pos[1])],
        h: round3(d.heading),
        v: [round3(d.vel[0]), round3(d.vel[1])],
        w: round3(d.yawRate),
        alive: d.mobilityOk,
      })),
      believed: this.dogs.map((d) => [round3(d.believed[0]), round3(d.believed[1]), round3(d.believed[2])]),
      events: newEvents,
      round_index: this.roundIndex,
    });
  }

  snapshot() {
    const events = this.pendingEvents.splice(0);
    const snap = {
      t: round3(this.t),
      status: this.status,
      round_index: this.roundIndex,
      round_time_left: round3(this.roundTimeLeft),
      scores: [...this.scores],
      dogs: this.dogs.map((d) => ({
        id: d.id,
        pos: [round3(d.pos[0]), round3(d.pos[1])],
        heading: round3(d.heading),
        vel_body: [round3(d.vel[0]), round3(d.vel[1])],
        yaw_rate: round3(d.yawRate),
        mobility_ok: d.mobilityOk,
        contact: d.contact,
        joint_pos: null,
      })),
      believed: this.dogs.map((d) => [round3(d.believed[0]), round3(d.believed[1]), round3(d.believed[2])]),
      events,
      result: this.result,
      frame: null,
    };
    this.lastSnapshot = snap;
    return snap;
  }

  emitSnapshot() {
    const snap = this.snapshot();
    for (const handler of this.subscribers) {
      try {
        handler.onSnapshot?.(snap);
        const pending = this.pendingSse.splice(0);
        for (const item of pending) {
          if (item.event === 'round_end') handler.onRoundEnd?.(item.data);
          if (item.event === 'match_end') handler.onMatchEnd?.(item.data);
        }
      } catch (err) {
        console.warn('[mock] 快照分发失败', err);
      }
    }
  }

  startStreaming(handlers) {
    this.subscribers.add(handlers);
    handlers.onStatus?.('open');
    handlers.onHello?.({ session_id: this.id, config: this.config });
    this.emitSnapshot();
    if (!this.timer) {
      this.timer = setInterval(() => {
        if (this.status === 'running' || this.status === 'round_end') {
          this.advance((1 / 30) * this.speed * 2);
        }
        this.emitSnapshot();
      }, 33);
    }
    return () => {
      this.subscribers.delete(handlers);
      if (this.subscribers.size === 0) {
        clearInterval(this.timer);
        this.timer = null;
      }
    };
  }

  buildReplay() {
    const replay = {
      schema_version: 'lite3arena.replay.v1',
      config: this.config,
      result: this.result,
      frames: this.frames.slice(),
      fps: 30,
      created_at: new Date().toISOString(),
      replay_id: this.replayId,
    };
    return replay;
  }
}

/* ------------------------------------------------------------------ */
/* 演示回放 / 锦标赛回放生成                                             */
/* ------------------------------------------------------------------ */

function defaultDemoBody(key = 'demo') {
  const seeds = { 'demo_replay_001': 301, 'demo_replay_002': 427, 'demo_replay_003': 512 };
  const pairs = {
    demo_replay_001: ['bulldoze', 'panic_evader', 'square_4m'],
    demo_replay_002: ['feint_bait', 'edge_guard', 'lshape'],
    demo_replay_003: ['orbit', 'keep_distance', 'octagon_5m'],
  };
  const [a, b, arena] = pairs[key] || ['bulldoze', 'panic_evader', 'square_4m'];
  return {
    arena: { arena_id: arena },
    agents: [
      { strategy: { id: a, params: {} }, sensor: 'realistic', display_name: 'A 队 · 蓝' },
      { strategy: { id: b, params: {} }, sensor: 'realistic', display_name: 'B 队 · 橙' },
    ],
    rules: { ...findPreset(RULES, 'official_corrected'), rounds: 2, round_seconds: 20 },
    spawn: { ...findPreset(SPAWNS, 'symmetric') },
    seed: seeds[key] || 301,
    backend: 'planar',
    speed: 1,
  };
}

function fastForwardReplay(body, targetSeconds = 42) {
  const session = new MockSession(null, body);
  session.status = 'running';
  session.spawnRound();
  session.pushEvent('round_start', [], '第 1 回合开始');
  const dt = 1 / 30;
  let guard = 0;
  while (!session.finished && session.t < targetSeconds && guard < 4000) {
    session.advance(dt);
    guard += 1;
  }
  if (!session.finished) session.finishMatch();
  const replay = session.buildReplay();
  replay.replay_id = body.replay_id || replay.replay_id;
  return replay;
}

/* ------------------------------------------------------------------ */
/* MockBackend                                                         */
/* ------------------------------------------------------------------ */

export class MockBackend {
  constructor() {
    this.userArenas = [];
    this.sessions = new Map();
    this.tournaments = new Map();
    this.trainings = new Map();
    this.bugfinds = new Map();
    this.replayCache = new Map();
    this.replaySpecs = new Map();
    this.replays = MOCK_DEMO_REPLAYS.map((r) => ({ ...r }));
    this.startedAt = new Date().toISOString();
    this.rngForIds = mulberry32(20261121);
    for (const demo of MOCK_DEMO_REPLAYS) {
      this.replaySpecs.set(demo.replay_id, { kind: 'demo', id: demo.replay_id });
    }
  }

  /* ---------------- meta ---------------- */

  meta() {
    return {
      version: '1.4.0-mock',
      project_root: 'C:/Users/25504/Documents/lite3-arena-lab',
      mock: true,
      strategies: MOCK_STRATEGIES.map((s) => ({ ...s, params: s.params.map((p) => ({ ...p })) })),
      arenas: [...RAW_ARENAS.map(arenaSpec), ...this.userArenas.map((a) => ({ ...a, polygon: a.polygon.map((p) => [...p]) }))],
      presets: {
        robots: ROBOTS.map((r) => ({ ...r })),
        sensors: SENSORS.map((s) => ({ ...s })),
        rules: RULES.map((r) => ({ ...r })),
        spawns: SPAWNS.map((s) => ({ ...s })),
      },
      backends: { planar: true, mujoco: false, mujoco_error: 'Mock 模式：MuJoCo 不可用（演示数据）' },
      replays: this.replays.map((r) => ({ replay_id: r.replay_id, created_at: r.created_at, path: r.path })),
    };
  }

  /* ---------------- 场地 CRUD ---------------- */

  listArenas() {
    return { arenas: [...RAW_ARENAS.map(arenaSpec), ...this.userArenas] };
  }

  saveArena(body) {
    const name = (body?.name || '').trim() || '自定义场地';
    const polygon = ensureCCW((body?.polygon || []).map((p) => [round3(p[0]), round3(p[1])]));
    if (polygon.length < 3) throw new Error('至少需要 3 个顶点');
    const id = `user_${hashString(`${name}:${JSON.stringify(polygon)}`).toString(16).slice(0, 8)}`;
    const existing = this.userArenas.findIndex((a) => a.id === id);
    const arena = {
      id,
      name,
      polygon,
      description: body?.description || '',
      tags: ['user', ...(body?.tags || [])],
      spawns: body?.spawns || null,
    };
    if (existing >= 0) this.userArenas[existing] = arena;
    else this.userArenas.push(arena);
    return { ...arena };
  }

  deleteArena(id) {
    if (!id.startsWith('user_')) {
      const err = new Error('只能删除用户自定义场地');
      err.code = 'conflict';
      throw err;
    }
    this.userArenas = this.userArenas.filter((a) => a.id !== id);
    return { ok: true };
  }

  /* ---------------- 会话 ---------------- */

  createSession(body) {
    const session = new MockSession(this, body || {});
    this.sessions.set(session.id, session);
    return {
      session_id: session.id,
      config: session.config,
      status: session.status,
      speed: session.speed,
      snapshot: null,
      finished: false,
      human: session.human,
      result: null,
    };
  }

  sessionInfo(id) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    return {
      session_id: id,
      status: s.status,
      speed: s.speed,
      config: s.config,
      snapshot: s.lastSnapshot || s.snapshot(),
      finished: s.finished,
      human: s.human,
      result: s.result,
    };
  }

  sessionState(id) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    return {
      session_id: id,
      status: s.status,
      snapshot: s.snapshot(),
      finished: s.finished,
      speed: s.speed,
    };
  }

  controlSession(id, action, value) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    switch (action) {
      case 'start':
        s.start();
        break;
      case 'pause':
        s.pause();
        break;
      case 'resume':
        s.resume();
        break;
      case 'step':
        s.step();
        break;
      case 'reset':
        s.reset();
        break;
      case 'speed':
        s.speed = Math.min(8, Math.max(0.25, Number(value) || 1));
        break;
      case 'human':
        s.humanInputEnabled = Boolean(value);
        break;
      default:
        break;
    }
    return { ok: true, status: s.status, speed: s.speed };
  }

  humanInput(id, vals) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    s.externalInput = {
      vx: Number(vals?.vx) || 0,
      vy: Number(vals?.vy) || 0,
      wz: Number(vals?.wz) || 0,
    };
    return { ok: true };
  }

  streamSession(id, handlers) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    return s.startStreaming(handlers);
  }

  sessionReplay(id) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    if (!s.finished) {
      const err = new Error('对局尚未结束，无法生成完整回放');
      err.code = 'conflict';
      throw err;
    }
    return s.buildReplay();
  }

  sessionResult(id) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    if (!s.result) {
      const err = new Error('对局尚未结束，暂无结果');
      err.code = 'conflict';
      throw err;
    }
    return s.result;
  }

  exportSession(id, format) {
    const s = this.sessions.get(id);
    if (!s) throw notFound('会话不存在');
    const ext = format === 'gif' ? 'gif' : format === 'html' ? 'html' : 'json';
    return { ok: true, url: `/exports/mock_${id}.${ext}`, path: `C:/.../exports/mock_${id}.${ext}` };
  }

  /* ---------------- 回放 ---------------- */

  async loadReplay(replayId) {
    if (this.replayCache.has(replayId)) return this.replayCache.get(replayId);
    const spec = this.replaySpecs.get(replayId);
    let replay;
    if (replayId.startsWith('demo_replay_')) {
      replay = fastForwardReplay(defaultDemoBody(replayId), 45);
      replay.replay_id = replayId;
    } else if (spec) {
      replay = fastForwardReplay(spec.body, 42);
      replay.replay_id = replayId;
    } else {
      // 未知回放 id：生成一段默认演示，保证界面可用
      replay = fastForwardReplay(defaultDemoBody('demo_replay_001'), 45);
      replay.replay_id = replayId;
    }
    this.replayCache.set(replayId, replay);
    return replay;
  }

  /* ---------------- 锦标赛 ---------------- */

  createTournament(body) {
    const id = `mock_tour_${this.rngForIds().toString(36).slice(2, 8)}`;
    const strategies = (body?.strategies || []).map((s) => {
      const id2 = typeof s === 'string' ? s : s.id;
      const meta = MOCK_STRATEGIES.find((x) => x.id === id2);
      return { id: id2, name: meta?.name || id2, params: s?.params || {} };
    });
    const arenaIds = (body?.arena_ids || []).length
      ? body.arena_ids
      : RAW_ARENAS.slice(0, 3).map((a) => a.id);
    const pairs = (strategies.length * (strategies.length - 1)) / 2;
    const total = Math.max(0, pairs) * Math.max(1, Number(body?.seeds_per_pair) || 1);
    const task = {
      id,
      body,
      strategies,
      arenaIds,
      seedsPerPair: Math.max(1, Number(body?.seeds_per_pair) || 1),
      status: 'running',
      done: 0,
      total,
      result: null,
      error: null,
      cancelled: false,
      demoFast: Boolean(body?.demoFast),
    };
    if (task.demoFast) {
      task.done = total;
      task.status = 'done';
      task.result = this.computeTournamentResult(task);
    }
    this.tournaments.set(id, task);
    return { tournament_id: id };
  }

  tournamentStatus(id) {
    const task = this.tournaments.get(id);
    if (!task) throw notFound('锦标赛任务不存在');
    if (task.status === 'running') {
      const step = Math.max(1, Math.ceil(task.total / 6));
      task.done = Math.min(task.total, task.done + step);
      if (task.done >= task.total) {
        task.status = 'done';
        task.result = this.computeTournamentResult(task);
      }
    }
    return {
      tournament_id: id,
      status: task.status,
      progress: { done: task.done, total: task.total },
      result: task.result,
      report_url: `/api/tournament/${id}/report`,
      error: task.error,
    };
  }

  cancelTournament(id) {
    const task = this.tournaments.get(id);
    if (!task) throw notFound('锦标赛任务不存在');
    task.cancelled = true;
    task.status = 'cancelled';
    return { ok: true };
  }

  computeTournamentResult(task) {
    const rng = mulberry32(hashString(`${task.body?.seed_base || 1000}:${task.strategies.map((s) => s.id).join(',')}`));
    const strategies = task.strategies;
    const matches = [];
    const replayIds = [];
    const perStrategy = {};
    for (const s of strategies) {
      perStrategy[s.id] = {
        id: s.id,
        name: s.name,
        matches: 0,
        wins: 0,
        losses: 0,
        draws: 0,
        win_rate: 0,
        avg_score: 0,
        score_sum: 0,
        avg_round_duration: 0,
        duration_sum: 0,
        outcomes: { win_out: 0, lose_out: 0, collision: 0, timeout: 0 },
      };
    }
    const matrix = {};
    for (const s of strategies) matrix[s.id] = {};
    const pairCount = {};
    for (let i = 0; i < strategies.length; i += 1) {
      for (let j = i + 1; j < strategies.length; j += 1) {
        const a = strategies[i];
        const b = strategies[j];
        pairCount[`${a.id}|${b.id}`] = matches.length;
        for (let seedIdx = 0; seedIdx < task.seedsPerPair; seedIdx += 1) {
          const arenaId = task.arenaIds[(seedIdx + i + j) % task.arenaIds.length];
          const arena = RAW_ARENAS.find((x) => x.id === arenaId) || RAW_ARENAS[0];
          const seed = (Number(task.body?.seed_base) || 1000) + seedIdx * 17 + i * 101 + j * 37;
          const strengthA = STRENGTH[a.id] ?? 0.5;
          const strengthB = STRENGTH[b.id] ?? 0.5;
          const pWinA = 1 / (1 + Math.exp(-(strengthA - strengthB) * 2.4));
          const roll = rng();
          let winner = null;
          let score = [0, 0];
          let outcome = 'timeout_draw';
          let rounds = [];
          if (roll < 0.06) {
            outcome = 'collision';
            rounds = [
              { outcome: 'collision', winner: null, points: [0, 0], duration: 6 + rng() * 12 },
              { outcome: 'collision', winner: null, points: [0, 0], duration: 6 + rng() * 12 },
              { outcome: 'collision', winner: null, points: [0, 0], duration: 6 + rng() * 12 },
            ];
          } else if (roll < 0.12) {
            outcome = 'timeout_draw';
            rounds = [0, 1, 2].map(() => ({
              outcome: 'timeout_draw',
              winner: null,
              points: [0, 0],
              duration: 45,
            }));
          } else {
            winner = rng() < pWinA ? 0 : 1;
            const loseOut = winner === 0 ? 'b_out' : 'a_out';
            const winOut = winner === 0 ? 'a_out' : 'b_out';
            rounds = [
              { outcome: loseOut, winner, duration: 8 + rng() * 20 },
              { outcome: loseOut, winner, duration: 8 + rng() * 20 },
              { outcome: winOut, winner: 1 - winner, duration: 8 + rng() * 20 },
            ];
            score = winner === 0 ? [2, 1] : [1, 2];
            outcome = loseOut;
          }
          const replayId = `mock_replay_${task.id}_${matches.length}`;
          const saveReplay = Boolean(task.body?.save_replays) || matches.length % 4 === 0;
          if (saveReplay) {
            replayIds.push(replayId);
            this.replaySpecs.set(replayId, {
              kind: 'tournament',
              body: {
                arena: { arena_id: arenaId },
                agents: [
                  { strategy: { id: a.id, params: {} }, sensor: 'realistic', display_name: 'A 队 · 蓝' },
                  { strategy: { id: b.id, params: {} }, sensor: 'realistic', display_name: 'B 队 · 橙' },
                ],
                rules: { ...findPreset(RULES, 'official_corrected'), rounds: 2, round_seconds: 15 },
                spawn: { ...findPreset(SPAWNS, 'symmetric') },
                seed,
                backend: 'planar',
              },
            });
          }
          const match = {
            match_id: `m_${task.id}_${matches.length}`,
            a_id: a.id,
            b_id: b.id,
            a: a.id,
            b: b.id,
            a_name: a.name,
            b_name: b.name,
            arena_id: arena.id,
            arena: arena.id,
            arena_name: arena.name,
            seed,
            score,
            winner,
            outcome,
            duration: Math.round((rounds.reduce((s, r) => s + r.duration, 0) + 4) * 10) / 10,
            replay_id: saveReplay ? replayId : null,
            rounds,
          };
          matches.push(match);
          // 聚合
          const sideA = perStrategy[a.id];
          const sideB = perStrategy[b.id];
          sideA.matches += 1;
          sideB.matches += 1;
          sideA.score_sum += score[0];
          sideB.score_sum += score[1];
          sideA.duration_sum += match.duration;
          sideB.duration_sum += match.duration;
          if (winner === 0) {
            sideA.wins += 1;
            sideB.losses += 1;
          } else if (winner === 1) {
            sideB.wins += 1;
            sideA.losses += 1;
          } else {
            sideA.draws += 1;
            sideB.draws += 1;
          }
          for (const r of rounds) {
            if (r.outcome === 'collision') {
              sideA.outcomes.collision += 1;
              sideB.outcomes.collision += 1;
            } else if (r.outcome === 'timeout_draw') {
              sideA.outcomes.timeout += 1;
              sideB.outcomes.timeout += 1;
            } else if (winner === 0) {
              // 本场 A 胜：B 被推出 → A win_out, B lose_out
              if (r.outcome === 'b_out') {
                sideA.outcomes.win_out += 1;
                sideB.outcomes.lose_out += 1;
              } else {
                sideA.outcomes.lose_out += 1;
                sideB.outcomes.win_out += 1;
              }
            } else if (winner === 1) {
              if (r.outcome === 'a_out') {
                sideB.outcomes.win_out += 1;
                sideA.outcomes.lose_out += 1;
              } else {
                sideB.outcomes.lose_out += 1;
                sideA.outcomes.win_out += 1;
              }
            }
          }
          if (!matrix[a.id][b.id]) matrix[a.id][b.id] = { wins: 0, losses: 0, draws: 0, win_rate: 0 };
          if (!matrix[b.id][a.id]) matrix[b.id][a.id] = { wins: 0, losses: 0, draws: 0, win_rate: 0 };
          if (winner === 0) {
            matrix[a.id][b.id].wins += 1;
            matrix[b.id][a.id].losses += 1;
          } else if (winner === 1) {
            matrix[b.id][a.id].wins += 1;
            matrix[a.id][b.id].losses += 1;
          } else {
            matrix[a.id][b.id].draws += 1;
            matrix[b.id][a.id].draws += 1;
          }
        }
      }
    }
    // 胜率 & 平均
    for (const s of strategies) {
      const st = perStrategy[s.id];
      const decided = st.matches - st.draws;
      st.win_rate = st.matches ? st.wins / st.matches : 0;
      st.avg_score = st.matches ? st.score_sum / st.matches : 0;
      st.avg_round_duration = st.matches ? st.duration_sum / st.matches / 3 : 0;
      if (decided > 0) st.decided_win_rate = st.wins / decided;
    }
    for (const a of strategies) {
      for (const b of strategies) {
        if (a.id === b.id) continue;
        if (!matrix[a.id][b.id]) matrix[a.id][b.id] = { wins: 0, losses: 0, draws: 0, win_rate: 0 };
        const cell = matrix[a.id][b.id];
        const total = cell.wins + cell.losses + cell.draws;
        cell.win_rate = total ? cell.wins / total : 0;
      }
    }
    // Elo
    const elo = {};
    for (const s of strategies) elo[s.id] = 1200;
    for (const m of matches) {
      const ea = 1 / (1 + 10 ** ((elo[m.b_id] - elo[m.a_id]) / 400));
      const sa = m.winner === 0 ? 1 : m.winner === 1 ? 0 : 0.5;
      elo[m.a_id] += 24 * (sa - ea);
      elo[m.b_id] += 24 * ((1 - sa) - (1 - ea));
    }
    const ratings = {};
    for (const s of strategies) {
      const st = perStrategy[s.id];
      ratings[s.id] = {
        id: s.id,
        name: s.name,
        elo: Math.round(elo[s.id] * 10) / 10,
        wins: st.wins,
        losses: st.losses,
        draws: st.draws,
        matches: st.matches,
        win_rate: st.win_rate,
        avg_score: Math.round(st.avg_score * 100) / 100,
      };
    }
    return {
      schema_version: 'lite3arena.tournament.v1',
      config: {
        strategies: task.strategies,
        seeds_per_pair: task.seedsPerPair,
        arena_ids: task.arenaIds,
        seed_base: task.body?.seed_base || 1000,
        save_replays: Boolean(task.body?.save_replays),
        max_workers: task.body?.max_workers || 0,
      },
      matches,
      ratings,
      matrix,
      per_strategy: perStrategy,
      replay_ids: replayIds,
      elapsed_s: Math.round((matches.length * 0.42 + 1.6) * 10) / 10,
      out_dir: 'results/mock_tournament',
      matched_pairs: Object.keys(pairCount).length,
    };
  }

  /* ---------------- 训练赛 ---------------- */

  createTraining(body) {
    const id = `mock_train_${this.rngForIds().toString(36).slice(2, 8)}`;
    const trainerIds = (body?.trainers || []).map((s) => (typeof s === 'string' ? s : s.id));
    const traineeIds = (body?.trainees || []).map((s) => (typeof s === 'string' ? s : s.id));
    const seeds = Math.max(1, Number(body?.seeds_per_pair ?? body?.seeds) || 3);
    const pairs = trainerIds.length * traineeIds.length
      + (traineeIds.length * (traineeIds.length + 1)) / 2;
    const total = Math.max(1, pairs) * seeds;
    const task = {
      id,
      body,
      trainerIds,
      traineeIds,
      seeds,
      status: 'running',
      done: 0,
      total,
      report: null,
    };
    if (body?.demoFast) {
      task.done = total;
      task.status = 'done';
      task.report = this.computeTrainingReport(task);
    }
    this.trainings.set(id, task);
    return { training_id: id };
  }

  trainingStatus(id) {
    const task = this.trainings.get(id);
    if (!task) throw notFound('训练赛任务不存在');
    if (task.status === 'running') {
      const step = Math.max(1, Math.ceil(task.total / 4));
      task.done = Math.min(task.total, task.done + step);
      if (task.done >= task.total) {
        task.status = 'done';
        task.report = this.computeTrainingReport(task);
      }
    }
    return {
      training_id: id,
      status: task.status,
      progress: { done: task.done, total: task.total },
      result: task.report,
      report_url: `/api/training/${id}/report`,
      error: null,
    };
  }

  cancelTraining(id) {
    const task = this.trainings.get(id);
    if (!task) throw notFound('训练赛任务不存在');
    if (task.status === 'running') task.status = 'cancelled';
    return { ok: true, status: task.status };
  }

  computeTrainingReport(task) {
    const rng = mulberry32(hashString(`training:${task.id}:${task.trainerIds.join(',')}:${task.traineeIds.join(',')}`));
    const nameOf = (id) => MOCK_STRATEGIES.find((s) => s.id === id)?.name || id;
    const trainerNames = task.trainerIds.map(nameOf);
    const traineeNames = task.traineeIds.map(nameOf);
    const emptyStats = () => ({ matches: 0, wins: 0, draws: 0, losses: 0, errors: 0,
      win_rate: 0, draw_rate: 0, loss_rate: 0, not_won_rate: 0, expected_score: 0 });
    const add = (stats, result) => {
      stats.matches += 1;
      if (result === 'win') stats.wins += 1;
      else if (result === 'loss') stats.losses += 1;
      else stats.draws += 1;
      const points = result === 'win' ? 1 : result === 'draw' ? 0.5 : 0;
      const total = stats.matches;
      stats.win_rate = stats.wins / total;
      stats.not_won_rate = (total - stats.wins) / total;
      stats.expected_score = ((stats.wins + 0.5 * stats.draws) / total);
      stats.draw_rate = stats.draws / total;
      stats.loss_rate = stats.losses / total;
      return stats;
    };
    const trainers = trainerNames.map((name, index) => ({
      key: name, display_name: name, id: task.trainerIds[index],
    }));
    const trainees = traineeNames.map((name, index) => ({
      key: name, display_name: name, id: task.traineeIds[index],
    }));
    const perTrainee = {};
    const selfPlay = {};
    for (const t of trainees) {
      const scored = emptyStats();
      const vsTrainers = emptyStats();
      const vsTrainees = emptyStats();
      const tCount = trainees.length - 1;
      const scoredCount = task.trainerIds.length * task.seeds + Math.max(0, tCount) * task.seeds;
      for (let i = 0; i < scoredCount; i += 1) {
        const roll = rng();
        const result = roll < 0.46 ? 'win' : roll < 0.72 ? 'draw' : 'loss';
        add(scored, result);
        if (task.trainerIds.length && i < task.trainerIds.length * task.seeds) add(vsTrainers, result);
        else add(vsTrainees, result);
      }
      const self = {
        matches: task.seeds,
        a_wins: 0, b_wins: 0, draws: 0, errors: 0,
        avg_score_a: 0, avg_score_b: 0,
      };
      let sa = 0;
      let sb = 0;
      for (let i = 0; i < task.seeds; i += 1) {
        const roll = rng();
        if (roll < 0.4) self.a_wins += 1;
        else if (roll < 0.75) self.b_wins += 1;
        else self.draws += 1;
        sa += roll < 0.4 ? 2 : roll < 0.75 ? 1 : 0;
        sb += roll < 0.4 ? 1 : roll < 0.75 ? 2 : 0;
      }
      self.avg_score_a = Math.round((sa / Math.max(1, task.seeds)) * 100) / 100;
      self.avg_score_b = Math.round((sb / Math.max(1, task.seeds)) * 100) / 100;
      selfPlay[t.key] = self;
      perTrainee[t.key] = {
        key: t.key, display_name: t.display_name, role: 'trainee',
        matches_total: scoredCount + task.seeds,
        scored_matches: scoredCount,
        self_matches: task.seeds,
        scored, vs_trainers: vsTrainers, vs_trainees: vsTrainees,
        self_play: self,
      };
    }
    const rankings = trainees
      .map((t) => ({
        key: t.key, display_name: t.display_name,
        matches: perTrainee[t.key].scored_matches,
        self_matches: perTrainee[t.key].self_matches,
        expected_score: perTrainee[t.key].scored.expected_score,
        win_rate: perTrainee[t.key].scored.win_rate,
        not_won_rate: perTrainee[t.key].scored.not_won_rate,
        wins: perTrainee[t.key].scored.wins,
        draws: perTrainee[t.key].scored.draws,
        losses: perTrainee[t.key].scored.losses,
        errors: 0,
      }))
      .sort((a, b) => b.expected_score - a.expected_score || a.key.localeCompare(b.key))
      .map((t, i) => ({ ...t, rank: i + 1 }));
    const matrix = {};
    for (const t of trainees) {
      matrix[t.key] = {};
      for (const opponent of [...trainers, ...trainees]) {
        matrix[t.key][opponent.key] = {
          opponent_key: opponent.key,
          opponent_name: opponent.display_name,
          kind: opponent.key === t.key ? 'self' : (trainers.some((x) => x.key === opponent.key) ? 'trainer' : 'trainee'),
          scored: opponent.key !== t.key,
          stats: opponent.key === t.key ? { matches: task.seeds } : emptyStats(),
        };
      }
    }
    return {
      schema_version: 'lite3arena.training.v1',
      config: {
        trainers, trainees, seeds_per_pair: task.seeds,
        trainer_count: trainers.length, trainee_count: trainees.length,
        total_matches: task.total, scored_matches: task.total - task.seeds * trainees.length,
        self_matches: task.seeds * trainees.length,
      },
      trainers, trainees,
      matches: [],
      per_trainee: perTrainee,
      per_trainer: Object.fromEntries(trainers.map((t) => [t.key, {
        key: t.key, display_name: t.display_name, role: 'trainer',
        matches: task.seeds * trainees.length,
        stats: { ...emptyStats(), matches: task.seeds * trainees.length },
      }])),
      matrix,
      self_play: selfPlay,
      rankings,
      replay_ids: [],
      total_matches: task.total,
      completed_matches: task.total,
      scored_matches: task.total - task.seeds * trainees.length,
      self_matches: task.seeds * trainees.length,
      error_matches: 0,
      elapsed_s: Math.round(task.total * 0.12 * 10) / 10,
      cancelled: task.status === 'cancelled',
      out_dir: 'results/mock_training',
      training_id: task.id,
      generated_at: new Date().toISOString(),
    };
  }

  /* ---------------- 缺陷搜索 ---------------- */

  createBugfind(body) {
    const id = `mock_bug_${this.rngForIds().toString(36).slice(2, 8)}`;
    const opponents = (body?.opponents || []).map((o) => (typeof o === 'string' ? o : o.id));
    const victim = typeof body?.victim === 'string' ? body.victim : body?.victim?.id;
    const seeds = Math.max(1, Number(body?.seeds) || 12);
    const total = Math.max(1, seeds) * Math.max(1, opponents.length);
    const task = {
      id,
      body,
      victim,
      opponents,
      seeds,
      status: 'running',
      done: 0,
      total,
      report: null,
      demoFast: Boolean(body?.demoFast),
    };
    if (task.demoFast) {
      task.done = total;
      task.status = 'done';
      task.report = this.computeBugReport(task);
    }
    this.bugfinds.set(id, task);
    return { bugfind_id: id };
  }

  bugfindStatus(id) {
    const task = this.bugfinds.get(id);
    if (!task) throw notFound('缺陷搜索任务不存在');
    if (task.status === 'running') {
      const step = Math.max(1, Math.ceil(task.total / 5));
      task.done = Math.min(task.total, task.done + step);
      if (task.done >= task.total) {
        task.status = 'done';
        task.report = this.computeBugReport(task);
      }
    }
    return {
      bugfind_id: id,
      status: task.status,
      progress: { done: task.done, total: task.total },
      report: task.report,
      report_url: `/api/bugfind/${id}/report`,
      error: null,
    };
  }

  computeBugReport(task) {
    const rng = mulberry32(hashString(`${task.id}:${task.victim}:${task.opponents.join(',')}`));
    const victimSensor = task.body?.victim_sensor || task.body?.sensor || 'harsh';
    const opponentSensor = task.body?.opponent_sensor || task.body?.sensor || 'harsh';
    const sensorLabel = victimSensor === opponentSensor
      ? victimSensor
      : `${victimSensor}→${opponentSensor}`;
    const arenas = task.body?.arena_ids?.length
      ? task.body.arena_ids
      : RAW_ARENAS.slice(0, 4).map((a) => a.id);
    const victimMeta = MOCK_STRATEGIES.find((s) => s.id === task.victim);
    const failureTypes = { collision: 0, out: 0, timeout: 0, none: 0 };
    const worst = [];
    let total = 0;
    for (const oppId of task.opponents) {
      const oppMeta = MOCK_STRATEGIES.find((s) => s.id === oppId);
      for (let i = 0; i < task.seeds; i += 1) {
        total += 1;
        const arenaId = arenas[(i + task.opponents.indexOf(oppId)) % arenas.length];
        const seed = 2000 + i * 31 + hashString(oppId) % 500;
        const roll = rng();
        // 受害者更容易出现 碰撞/出界
        let outcome = 'none';
        if (roll < 0.3) outcome = 'collision';
        else if (roll < 0.55) outcome = 'out';
        else if (roll < 0.65) outcome = 'timeout';
        else outcome = 'none';
        failureTypes[outcome] += 1;
        const outcomeText = { collision: '碰撞（双方 0 分）', out: '被逼出界', timeout: '超时平局', none: '正常结束' }[outcome];
        const baseSeverity = { collision: 2.4 + rng() * 1.5, out: 2.1 + rng() * 1.8, timeout: 0.9 + rng() * 1.1, none: 0 }[outcome];
        const severity = baseSeverity + Math.round(rng() * 10) / 100;
        const replayId = `mock_bugreplay_${task.id}_${worst.length}`;
        this.replaySpecs.set(replayId, {
          kind: 'tournament',
          body: {
            arena: { arena_id: arenaId },
            agents: [
              { strategy: { id: task.victim, params: {} }, sensor: victimSensor, display_name: '受害者' },
              { strategy: { id: oppId, params: {} }, sensor: opponentSensor, display_name: '对手' },
            ],
            rules: { ...findPreset(RULES, 'official_corrected'), rounds: 2, round_seconds: 15 },
            spawn: { ...findPreset(SPAWNS, 'near_edge') },
            seed,
            backend: 'planar',
          },
        });
        worst.push({
          rank: 0,
          seed,
          opponent_id: oppId,
          opponent_name: oppMeta?.name || oppId,
          arena_id: arenaId,
          arena_name: (RAW_ARENAS.find((a) => a.id === arenaId) || RAW_ARENAS[0]).name,
          outcome,
          outcome_text: outcomeText,
          severity: Math.round(severity * 10) / 10,
          replay_id: replayId,
        });
      }
    }
    const failing = failureTypes.collision + failureTypes.out;
    const noneCount = failureTypes.none || 0;
    const issueCounts = { ...failureTypes };
    delete issueCounts.none;
    const scenes = worst
      .filter((w) => w.outcome !== 'none')
      .sort((a, b) => b.severity - a.severity)
      .slice(0, 12)
      .map((w, i) => ({ ...w, rank: i + 1 }));
    const notWon = total - noneCount;
    return {
      schema_version: 'lite3arena.bugreport.v1',
      victim: { id: task.victim, name: victimMeta?.name || task.victim },
      opponents: task.opponents,
      total_matches: total,
      total_planned: total,
      wins: noneCount,
      losses: failureTypes.out || 0,
      draws: (failureTypes.collision || 0) + (failureTypes.timeout || 0),
      clean_matches: noneCount,
      failed_matches: notWon,
      failure_count: notWon,
      failure_rate: total ? notWon / total : 0,
      issue_rate: total ? failing / total : 0,
      failure_types: issueCounts,
      failure_type_counts: issueCounts,
      worst_scenes: scenes,
      worst_scenarios: scenes.map((s) => ({
        rank: s.rank,
        label: `对手=${s.opponent_name} / 场地=${s.arena_name} / 感知=${sensorLabel} / 严重度 ${s.severity}`,
        matches: 1,
        expected_score: Math.max(0, 1 - s.severity / 4),
        not_won_rate: 1,
        issue_type_counts: { [s.outcome]: 1 },
        replay_ids: [s.replay_id],
      })),
      worst_matches: scenes.map((s) => ({
        seed: s.seed,
        opponent_name: s.opponent_name,
        arena_id: s.arena_name,
        sensor_id: sensorLabel,
        victim_sensor_id: victimSensor,
        opponent_sensor_id: opponentSensor,
        score: s.outcome === 'collision' ? [0, 0] : [0, 1],
        result: s.outcome === 'collision' ? 'draw' : 'loss',
        failure_types: [s.outcome],
        severity: s.severity,
        replay_id: s.replay_id,
        scene_label: `对手=${s.opponent_name} / 场地=${s.arena_name} / 感知=${sensorLabel}`,
      })),
      sensor: sensorLabel,
      victim_sensor: victimSensor,
      opponent_sensor: opponentSensor,
      config: { ...task.body, sensors: [sensorLabel],
                victim_sensors: [victimSensor], opponent_sensors: [opponentSensor] },
      elapsed_s: Math.round(total * 0.18 * 10) / 10,
      summary_text: `【缺陷搜索报告（Mock）】受害策略：${victimMeta?.name || task.victim}\n计划 ${total} 场，未获胜 ${notWon} 场（未获胜率 ${(total ? (notWon / total) * 100 : 0).toFixed(1)}%）；其中碰撞 ${failureTypes.collision || 0} 场、被逼出界 ${failureTypes.out || 0} 场、超时 ${failureTypes.timeout || 0} 场。`,
    };
  }
}

function notFound(message) {
  const err = new Error(message);
  err.code = 'not_found';
  return err;
}

/* ------------------------------------------------------------------ */
/* 下载内容（mock 导出用）                                              */
/* ------------------------------------------------------------------ */

export function mockTournamentCsv(result) {
  const lines = ['策略A,策略B,场地,种子,比分A,比分B,胜者,结局,回放ID'];
  for (const m of result.matches || []) {
    lines.push(
      [m.a_name || m.a_id, m.b_name || m.b_id, m.arena_name || m.arena_id, m.seed, m.score?.[0] ?? '', m.score?.[1] ?? '', m.winner ?? 'draw', m.outcome, m.replay_id || ''].join(',')
    );
  }
  return lines.join('\n');
}

export function mockTournamentReportHtml(result) {
  const rankings = Object.values(result.ratings || {}).sort((a, b) => b.elo - a.elo);
  const rows = rankings
    .map(
      (r, i) =>
        `<tr><td>${i + 1}</td><td>${escapeHtml(r.name || r.id)}</td><td>${Math.round(r.elo)}</td><td>${r.wins}-${r.losses}-${r.draws}</td><td>${(100 * (r.win_rate || 0)).toFixed(1)}%</td></tr>`
    )
    .join('');
  return `<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>Lite3 锦标赛报告（Mock）</title>
<style>body{font-family:system-ui,"Microsoft YaHei";background:#0d1520;color:#e6eef8;padding:24px}h1{color:#38bdf8}table{border-collapse:collapse}td,th{border:1px solid #2a4258;padding:6px 12px;text-align:left}th{background:#132233}</style></head>
<body><h1>Lite3 对抗策略仿真平台 · 锦标赛报告</h1>
<p>本文件由 Mock 模式生成，用于界面演示。共 ${result.matches?.length || 0} 场比赛，耗时 ${result.elapsed_s || 0}s。</p>
<h2>Elo 排名</h2><table><thead><tr><th>#</th><th>策略</th><th>Elo</th><th>胜-负-平</th><th>胜率</th></tr></thead><tbody>${rows}</tbody></table>
<p style="color:#7f93a8">生成时间：${new Date().toLocaleString('zh-CN')} · Lite3 Arena Lab</p></body></html>`;
}

function escapeHtml(str) {
  return String(str == null ? '' : str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

# Lite3 对抗策略仿真平台 · Web API 说明

> 适用版本：**v1.0.0**（`lite3_arena.web`）
> 契约来源：`docs/DESIGN.md` §10.2 / §10.2.1（**冻结**，前端与验收脚本依赖）。
> 本文档面向：前端开发者（WEB-FE）、联调者、验收人员、二次开发者。

Web 后端是一个**纯 Python 标准库**实现的本地 HTTP/SSE 服务（`http.server.ThreadingHTTPServer`），
没有第三方 Web 框架、没有网络依赖，默认只绑定 `127.0.0.1`。

- 代码位置：`lite3_arena/web/server.py`（HTTP 入口/路由/静态文件/SSE）、
  `lite3_arena/web/sessions.py`（实时对局会话）、`lite3_arena/web/tournaments.py`（异步 CLI 任务）。
- 前端静态资源：`lite3_arena/web/static/`（由 WEB-FE 维护，后端只负责安全地提供静态文件）。

---

## 1. 启动方式

### 1.1 命令行（推荐）

```bat
:: 项目根目录，自动打开浏览器
run_app.bat

:: 等价于
.venv\Scripts\python.exe -m lite3_arena app

:: 常用参数
python -m lite3_arena app --host 127.0.0.1 --port 8765 --no-browser
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` | `127.0.0.1` | 监听地址；默认只允许本机访问（安全） |
| `--port` | `8765` | 起始端口；**被占用时自动 +1 依次尝试 8765…8775**，全被占用则报错退出码 2 |
| `--no-browser` | 关闭 | 不自动打开默认浏览器；不传则启动约 0.5s 后自动打开 |

启动成功时终端会打印类似内容（实际端口以打印为准）：

```text
================================================================
  Lite3 对抗策略仿真平台  v1.0.0  ·  Web 服务
  地址: http://127.0.0.1:8765/
  策略: 15 个    场地: 10 个    回放: 3 个
  CLI 工具: 就绪     MuJoCo: 可用
  Ctrl+C 退出
================================================================
```

`Ctrl+C` 会优雅关闭：停止接受请求 → 停止会话线程 → 终止仍在运行的锦标赛子进程。

### 1.2 在 Python 中启动

```python
from lite3_arena.web import serve
serve(host="127.0.0.1", port=8765, open_browser=True)   # 阻塞
```

### 1.3 测试/嵌入式启动（随机端口）

```python
import threading
from lite3_arena.web import create_server, close_server

server, actual_port = create_server(port=0)      # 0 = 随机空闲端口
threading.Thread(target=server.serve_forever, daemon=True).start()
print("http://127.0.0.1:%d/" % actual_port)
# ...
close_server(server)                             # 幂等，可重复调用
```

`create_server(...)` 还支持测试注入：`deps=`（CORE 依赖）、`static_dir=`、`exports_dir=`、
`replays_dir=`、`docs_dir=`、`task_manager=`、`cli_argv_builder=`、`max_sessions=`、
`finished_ttl=`。详见 `tests/test_web_*.py`。

---

## 2. 通用约定

### 2.1 协议

- 所有 JSON 均为 **UTF-8**（`Content-Type: application/json; charset=utf-8`）。
- API 无鉴权、无 CORS（本地同源应用；前端与 API 由同一服务提供）。
- 请求体上限 **8 MB**（配置 JSON 很小，正常远低于该值）。
- 除 SSE 与文件下载外，响应都带 `Content-Length`，支持 HTTP/1.1 keep-alive。
- 静态资源带 `ETag`/`Last-Modified`，支持 `If-None-Match` → `304`。
- 支持 `HEAD`（与 GET 相同响应头、无 body）；其他不支持的 HTTP 方法返回 `405`。
- 安全响应头：`X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`。

### 2.2 错误格式（统一）

任何 4xx/5xx 都返回：

```json
{"error": {"code": "bad_request", "message": "中文错误说明"}}
```

`code` 取值范围（冻结）：

| code | 典型 HTTP 状态 | 含义 |
|---|---|---|
| `bad_request` | 400 / 405 / 413 | 请求参数/JSON/方法/请求体大小非法 |
| `not_found` | 404 | 资源不存在（会话/场地/任务/文件/路径），也用于**拒绝路径穿越** |
| `conflict` | 409 | 状态冲突（对局未结束就取结果、运行中单步、删除预设场地、报告未生成…） |
| `internal` | 500 | 服务器内部错误（已记录日志，不泄漏堆栈） |
| `unavailable` | 503 | 依赖尚未就绪（CORE/CLI/导出能力缺失）或会话数量超限 |

> 前端建议：`message` 可直接展示给用户；`code` 用于判断是否需要重试/降级。

### 2.3 目录与文件路由

| 路由 | 说明 |
|---|---|
| `GET /` | 前端首页（`lite3_arena/web/static/index.html`）；前端未就绪时 503 |
| `GET /static/*` | 静态资源（安全拼接、防路径穿越、正确 MIME、缓存头） |
| `GET /<相对资源路径>` | **根路径静态回退**：`index.html` 若用相对路径引用 `styles.css`/`app.js`/`js/*.js`，浏览器会请求根路径；命中 `static_dir` 中真实文件则按正确 MIME 返回，否则 404（同样防路径穿越） |
| `GET /docs/<name>.md` | 项目文档（只读 `docs/` 下的 `.md`，如 `/docs/WebAPI说明.md`） |
| `GET /replays/<replay_id>.json` | **统一回放入口**：依次搜索 `results/replays/`、当前任务回放目录、历史任务回放目录（`results/<task_id>/replays/`），找到即返回 |
| `GET /api/tournament/<id>/replays/<file>` | 锦标赛某场回放（`results/<tournament_id>/replays/`，`save_replays=true` 时产生） |
| `GET /api/bugfind/<id>/replays/<file>` | 缺陷搜索某场回放（`results/<bugfind_id>/replays/`） |
| `GET /exports/<file>` | 下载导出文件（目录：项目根 `exports/`，`Content-Disposition: attachment`） |

静态资源缓存策略：`index.html` 为 `no-cache`（保证前端迭代即时生效），其余资源为
`public, max-age=300`；全部带 `ETag`/`Last-Modified`，支持 `304` 协商缓存。
路径穿越（`..`、绝对路径、Windows 盘符、编码绕过）一律返回 404 `not_found`。

### 2.4 日志

- 访问日志：`/api/*` 请求记录 `方法 路径 -> 状态码 (耗时)`；静态资源与 SSE 帧只在 DEBUG 级别。
- 默认 INFO 级别，启动时打印依赖可用性/告警；不会逐帧刷屏。
- 日志 logger：`lite3_arena.web`、`lite3_arena.web.sessions`、`lite3_arena.web.tournaments`。

---

## 3. 路由总表

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/meta` | 版本、策略元数据、场地、预设档案、后端可用性、回放列表 |
| GET | `/api/health` | （附加）轻量健康检查，验收/冒烟用 |
| GET | `/api/arenas` | 场地列表（预设 + 用户自定义） |
| GET | `/api/arenas/<id>` | 单个场地（ArenaSpec） |
| POST | `/api/arenas` | 保存自定义场地（服务端生成 `user_<hash8>` id） |
| DELETE | `/api/arenas/<id>` | 删除自定义场地（仅 `user_` 前缀） |
| POST | `/api/session` | 创建实时对局会话 |
| GET | `/api/session/<id>` | 会话信息 + 当前快照 |
| GET | `/api/session/<id>/state` | 轻量状态轮询（高频） |
| GET | `/api/session/<id>/stream` | **SSE** 实时事件流 |
| POST | `/api/session/<id>/control` | 开始/暂停/继续/单步/重置/倍速/改种子/真人输入 |
| POST | `/api/session/<id>/input` | 真人策略输入 `{vx,vy,wz}` |
| GET | `/api/session/<id>/replay` | 完整回放（Replay 对象） |
| GET | `/api/session/<id>/result` | 对局结果（MatchResult 对象） |
| POST | `/api/session/<id>/export` | 导出 json/gif/html → `{ok,url,path}` |
| POST | `/api/tournament` | 创建锦标赛异步任务 |
| GET | `/api/tournament/<id>` | 进度/结果 |
| POST | `/api/tournament/<id>/cancel` | 取消任务 |
| GET | `/api/tournament/<id>/report` | 自包含 HTML 报告 |
| GET | `/api/tournament/<id>/export?format=json\|csv` | 下载结果 JSON/CSV |
| POST | `/api/training` | 创建训练赛异步任务 |
| GET | `/api/training/<id>` | 进度/结果 |
| POST | `/api/training/<id>/cancel` | 取消训练赛 |
| GET | `/api/training/<id>/report` | 训练赛 HTML 报告 |
| GET | `/api/training/<id>/export?format=json\|csv` | 下载结果 JSON/CSV |
| POST | `/api/bugfind` | 创建缺陷搜索异步任务 |
| GET | `/api/bugfind/<id>` | 进度/结果（BugReport） |
| GET | `/api/bugfind/<id>/report` | 缺陷搜索 HTML 报告 |
| GET | `/replays/<replay_id>.json` | 回放文件下载 |
| GET | `/exports/<file>` | 导出文件下载 |
| GET | `/`、`/static/*` | 前端页面/静态资源 |
| GET | `/docs/<name>.md` | 中文文档（附加，便于浏览器直接查看） |

---

## 4. 元信息与场地 API

### 4.1 `GET /api/meta`

响应（形状冻结）：

```json
{
  "version": "1.0.0",
  "project_root": "C:/Users/xxx/Documents/lite3-arena-lab",
  "strategies": [
    {"id": "hold_center", "name": "陪练6", "description": "…", "tags": [],
     "category": "sparring", "category_label": "陪练", "tier": "中",
     "alias": "中心守位", "note": "中心龟缩：强强赛 0 胜 28 负…",
     "params": [{"key": "aggression", "label": "激进度", "type": "float",
                 "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                 "choices": null, "description": ""}],
     "module": "lite3_arena.strategies.builtins.hold_center",
     "doc": "…", "kind": "builtin"}
  ],
  "arenas": [
    {"id": "square_3m", "name": "3 米方形", "polygon": [[-1.5,-1.5],[1.5,-1.5],[1.5,1.5],[-1.5,1.5]],
     "description": "", "tags": ["preset"], "spawns": null}
  ],
  "presets": {
    "robots": [{"id": "lite3_pro", "name": "Lite3 Pro（标定）", "...": "..."}],
    "sensors": [{"id": "realistic", "name": "真实感知", "...": "..."}],
    "rules": [{"id": "official_corrected", "name": "正式规则", "...": "..."}],
    "spawns": [{"id": "symmetric", "name": "对称出生", "...": "..."}]
  },
  "backends": {"planar": true, "mujoco": false, "mujoco_error": "未安装 mujoco…"},
  "replays": [{"replay_id": "20261121_101500_abc123", "created_at": "2026-11-21T10:15:00+08:00",
               "path": "C:/…/results/replays/20261121_101500_abc123.json"}]
}
```

说明：
- `strategies[].params` 用于前端自动生成参数控件（`type ∈ float|int|bool|choice`）。
- `backends.planar` 恒为 `true`；`mujoco` 为 `true` 时可用 `"backend": "mujoco"` 创建会话，
  否则 `mujoco_error` 给出中文原因（缺 `mujoco` 依赖或 `lite3_arena/mujoco/backend.py`）。
- `replays` 扫描回放目录（`results/replays/*.json` **以及**锦标赛/缺陷搜索保存到
  `results/<task_id>/replays/*.json` 的回放，按修改时间倒序，最多 200 条），供"回放/分析"视图。
- 任意回放都可用统一入口 `GET /replays/<replay_id>.json` 载入（服务端会自动在任务回放目录中查找）。
- CORE 模块缺失时 `strategies`/`arenas`/`presets` 退化为空数组（服务不崩），相关接口返回 503。

### 4.2 `GET /api/health`（附加）

```json
{"ok": true, "version": "1.0.0", "api_version": "1", "uptime_s": 12.3, "sessions_ready": true}
```

用于启动探活/验收脚本；不属于冻结契约，但保持稳定。

### 4.3 场地

```http
GET /api/arenas
→ 200 {"arenas": [ArenaSpec, ...]}

GET /api/arenas/square_3m
→ 200 ArenaSpec

POST /api/arenas
{"name": "自定义五边形", "polygon": [[-1,-1],[1,-1],[1.2,0.2],[0,1.5],[-1.2,0.2]],
 "description": "可选", "tags": ["custom"]}
→ 200 ArenaSpec（id 形如 "user_1a2b3c4d"）

DELETE /api/arenas/user_1a2b3c4d
→ 200 {"ok": true}
```

规则与校验：
- `polygon` 为 CCW/L 简单多边形顶点数组（服务端自动规范为 CCW）；**3~64 个顶点**，
  坐标绝对值 ≤ 1e4，面积需 > 0，**禁止自交**（服务端会做线段相交校验）。
- 场地 id 由**服务端生成**：`user_<sha1(名称+顶点)[:8]>`；若请求体带已存在的 `user_*` id，
  视为"编辑保存"覆盖该场地。
- `DELETE` 仅允许 `user_` 前缀；删除预设场地返回 `409 conflict`。
- 保存写入 `data/arenas/<id>.json`，立即出现在 `GET /api/arenas` 与 `/api/meta` 中。
- 未指定 `arena` 创建会话时，默认使用场地库第一个场地。

---

## 5. 实时对局会话

### 5.1 `POST /api/session` 创建会话

请求体（DESIGN §10.3）：

```jsonc
{
  "arena": {"arena_id": "square_3m"} | ArenaSpec,     // 也可直接写场地 id 字符串
  "agents": [
    {"strategy": {"id": "hold_center", "params": {"aggression": 0.6}},
     "robot": "lite3_pro" | RobotProfile,
     "sensor": "realistic" | SensorProfile,
     "display_name": "A"},
    {"strategy": {"id": "feint_bait", "params": {}}, "sensor": "harsh", "display_name": "B"}
  ],
  "rules": "official_corrected" | RulesConfig,        // 预设名或对象
  "spawn": "symmetric" | SpawnConfig,                 // 预设名或对象
  "seed": 42,
  "backend": "planar",                                // planar | mujoco
  "speed": 1.0,                                       // 回放倍速 0.25 ~ 8
  // 可选覆盖：dt / control_hz / viz_hz / max_sim_seconds / record / label
}
```

响应：

```json
{"session_id": "s_9f8e7d6c5b4a3210", "config": {MatchConfig}, "status": "ready"}
```

校验失败返回 `400 bad_request` + 中文原因（如策略不存在、场地不存在、参数越界、回合数非法…）；
没有真人策略时 `agents[i].strategy` 可直接用字符串；`agents` 必须恰好 2 个。
请求体字段说明：

| 字段 | 必填 | 说明 |
|---|---|---|
| `arena` | 否 | 场地对象 / `{"arena_id": "..."}` / id 字符串；缺省用第一个场地 |
| `agents` | **是** | 长度 2 的数组；每项 `strategy` 必填，`robot`/`sensor` 可为预设名或对象 |
| `rules` | 否 | 预设名（`official_corrected`/`experiment_push`）或 RulesConfig 对象 |
| `spawn` | 否 | 预设名（`symmetric`/`random`/`fixed`/`near_edge`）或 SpawnConfig 对象 |
| `seed` | 否 | 非负整数（≤2^31-1），默认 0；同 seed 结果确定 |
| `backend` | 否 | `planar`（默认）/ `mujoco`；MuJoCo 不可用时返回 400 |
| `speed` | 否 | 实时倍速，`[0.25, 8]`，默认 1.0 |
| `dt`/`control_hz`/`viz_hz` | 否 | 一般不用改（默认 0.01 / 50 / 30） |

### 5.2 会话状态与查询

会话状态机：

```text
ready ──start──▶ running ──pause──▶ paused ──resume──▶ running
  ▲                 │                   │
  │                 └──(结束)──▶ match_end / error
  └──────── reset ◀──────────────────────────────────┘
```

`GET /api/session/<id>`（形状冻结）：

```json
{
  "session_id": "s_…",
  "status": "ready|running|paused|match_end|error",
  "speed": 1.0,
  "config": {MatchConfig},
  "snapshot": {Snapshot} | null,
  "finished": false,
  "human": false,
  "result": {MatchResult} | null
}
```

- `snapshot` 结构 = `lite3_arena.core.types.Snapshot.to_dict()`（`t/status/round_index/round_time_left/
  scores/dogs/believed/events/result/frame`）。
- `human`：本会话是否包含 `ExternalControlStrategy`（真人）策略。
- `result`：对局正常结束后才有值（也可用 `/result` 获取）。
- `finished`：`match_end` 或引擎异常结束时为 `true`。

`GET /api/session/<id>/state`（轻量轮询，频率可到 30Hz）：

```json
{"session_id": "s_…", "status": "running", "snapshot": {Snapshot}, "finished": false, "speed": 1.0}
```

### 5.3 `POST /api/session/<id>/control` 控制

请求：`{"action": "...", "value": ...}`；响应：`{"ok": true, "status": "...", "speed": 1.0}`。

| action | value | 说明 |
|---|---|---|
| `start` | — | `ready`/`paused` → `running`；已结束需先 `reset`（`409`） |
| `pause` | — | `running` → `paused`；幂等 |
| `resume` | — | `paused` → `running` |
| `step` | 数字/`{"count": n}`，默认 1 | **仅 ready/paused 有效**，推进 n 个控制周期（默认 0.02s/个）；运行中调用 → `409` |
| `reset` | — | 重置引擎并回到 `ready`（清空 result/replay/事件） |
| `speed` | `0.25~8` 的数字 | 改变实时倍速；越界 → `400` |
| `seed` | 整数 | 重建引擎并回到 `ready`（重新采样出生点/随机流）；运行中调用 → `409` |
| `human` | `{"vx","vy","wz"}` | 等价于 `/input`（仅当会话有真人策略时生效） |

示例：

```json
{"action": "speed", "value": 2.0}   → {"ok": true, "status": "running", "speed": 2.0}
{"action": "step",  "value": 5}     → {"ok": true, "status": "paused",  "speed": 2.0}
```

### 5.4 真人输入 `POST /api/session/<id>/input`

```json
请求：{"vx": 0.5, "vy": 0.0, "wz": 0.3}
响应：{"ok": true}
```

- 仅当某只狗的策略是 `ExternalControlStrategy`（内置 `human` 策略即如此）时生效；
  后端检测 `engine.strategies` 并把输入写入对应策略实例。
- 输入按该狗 `RobotProfile` 的 `vx_min/vx_max/vy_max/wz_max` **自动限幅**。
- 无真人策略的会话收到输入不报错（`{"ok": true}`，静默忽略）。
- **看门狗**：超过 0.75s 没有新输入自动回零（防止"遥控断线一直跑"），前端建议 20Hz 持续发送。
- 前端的 `POST /api/session/<id>/control {"action":"human","value":{...}}` 与 `/input` 等价。

### 5.5 SSE：`GET /api/session/<id>/stream`

响应头：`Content-Type: text/event-stream; charset=utf-8`、`Cache-Control: no-cache`、
连接保持直到客户端关闭或服务端退出。

事件（`event:` + `data:` 行，数据为 JSON）：

| event | 频率 | data 形状 |
|---|---|---|
| `hello` | 连接时一次 | `{"session_id": "...", "config": {MatchConfig}}` |
| `snapshot` | ≈30 Hz（`viz_hz`） | `Snapshot.to_dict()`（含 `dogs/believed/scores/events/frame` 等） |
| `round_end` | 每回合一次 | `{"round_index":0,"outcome":"a_out","points":[0,1],"reason":"…"}` |
| `match_end` | 对局结束一次 | `{"result": {MatchResult}}` |
| `error` | 引擎异常时 | `{"code":"internal","message":"…"}` |
| `ping` | ≈15 s | `{}` |

原始流示例：

```text
event: hello
data: {"session_id":"s_…","config":{"arena":{…},"agents":[…],"seed":42,"speed":1.0}}

event: snapshot
data: {"t":0.1,"status":"running","round_index":0,"round_time_left":44.9,
       "scores":[0,0],"dogs":[{"id":0,"pos":[-0.7,0.0],"heading":0.0,…},…],
       "believed":[[-0.7,0.0,0.0],[0.7,0.0,3.1415]],"events":[],"result":null,"frame":{…}}

event: round_end
data: {"round_index":0,"outcome":"b_out","points":[1.0,0.0],"reason":"B 出界，A 得分"}

event: match_end
data: {"result":{"schema_version":"lite3arena.match.v1","rounds":[…],"score":[1,0],"winner":0,…}}

event: ping
data: {}
```

实现细节（前端可依赖）：

- 每个连接有**独立定长队列**（8 帧）：慢客户端只丢帧、不阻塞仿真；重连后前端应重新
  `GET /state` 同步一次（前端已有该逻辑）。
- 暂停/重置时会立即广播一帧当前快照（便于 UI 立即更新）；暂停期间只有 `ping` 心跳。
- 对局长结束时服务端**不会主动断开** SSE 连接（前端收到 `match_end` 后应主动 `es.close()`）。
- 服务端关闭/会话过期会关闭连接，浏览器 `EventSource` 会自动重连；会话已被清理时重连会收到 404。

### 5.6 结果、回放与导出

```http
GET /api/session/<id>/result
→ 200 MatchResult 对象（对局未结束 → 409 conflict）

GET /api/session/<id>/replay
→ 200 Replay 对象（schema_version/config/frames/result/fps/replay_id/created_at）
```

对局正常结束后，后端会调用 `engine.build_replay()` 并通过 `core.replay.save_replay_auto`
**自动保存**到 `results/replays/<timestamp>_<replay_id>.json`（失败只记日志，不影响结果）。
该文件可用统一入口下载：`GET /replays/<replay_id>.json`（其中的 `replay_id` 即
`/replay` 响应里的 `replay_id` 字段）。

```http
POST /api/session/<id>/export
{"format": "json" | "gif" | "html"}
→ 200 {"ok": true, "url": "/exports/<file>", "path": "C:/…/exports/<file>"}
```

- 导出文件写入项目根 `exports/` 目录，通过 `GET /exports/<file>` 下载（附件形式）。
- `json`：完整 Replay JSON；`gif`：Pillow 逐帧动画（可能耗时数秒）；`html`：自包含回放页（可双击打开）。
- 未结束/异常结束 → 409；`core.replay` 导出能力缺失或 Pillow 缺失 → 503 unavailable。

### 5.7 实时推进与倍速语义

- 会话创建后处于 `ready`（引擎已 reset）；`start` 后后台线程按**墙钟时间 × speed** 追赶仿真时间。
- 每次循环最多追赶 500 个物理步（防止系统卡顿后长时间补帧造成"快进"），倍速上限 8x。
- 广播频率 = `config.viz_hz`（默认 30Hz），与倍速无关；低倍速时同一快照可能重复帧。
- 会话数量上限 16（可配置）；完成后默认保留 30 分钟，之后由管理器自动清理（再访问返回 404）。
- 修改 `speed` 时以当前仿真时间为锚点，不会跳帧；`reset`/`seed` 会重置到 `ready`。

---

## 6. 锦标赛（异步任务）

锦标赛在**独立 CLI 子进程**中运行（`python -m lite3_arena tournament ...`，CLI 内部再按需
`spawn` 进程池），Web 线程只负责轮询进度文件与读取结果，避免 Windows 下 HTTP 线程里开
`multiprocessing.Pool` 的坑。

### 6.1 `POST /api/tournament`

请求体（DESIGN §10.4）：

```jsonc
{
  "strategies": [
    {"id": "hold_center", "params": {"aggression": 0.6}, "display_name": "守中"},
    {"id": "feint_bait"},
    {"id": "orbit"}
  ],
  "seeds_per_pair": 10,                    // 1~1000
  "arena_ids": ["square_3m", "lshape"],    // 可为空 = 默认场地池轮换
  "rules": {"rounds": 3, "round_seconds": 45.0},
  "sensor": "realistic",                   // 或 sensors:[…]（逐策略循环）
  "spawn": "symmetric",
  "max_workers": 0,                        // 0 = CLI 自动（CPU 核数-1，最多 8）
  "save_replays": false,
  "seed_base": 1000
}
```

响应：

```json
{"tournament_id": "t_20261121_101500_ab12cd"}
```

校验（400）：`strategies` 至少 2 个且 id 不重复；`seeds_per_pair ∈ [1,1000]`；
`max_workers ∈ [0,64]`；`arena_ids` 必须是字符串数组等。CLI 未就绪 → 503；并发任务上限 8 → 503。

输出目录：`results/<tournament_id>/`（`tournament_config.json`、`result.json`、`result_summary.json`、
`report.html`、`matches.csv`/`summary.csv`、`task.log`、`progress.json`）。

> 大结果：`result.json` 可能达到 1GB+。报告会同时写一个不含 `matches` 的
> `result_summary.json`（约几十 KB）；当 `result.json > 32MB` 时，Web 状态接口优先返回
> summary，`result.matches` 为空，同时带 `matches_count` 与 `matches_truncated=true`。
> 完整对局请用 `report.html` 或 `export?format=json`（仍下载完整 `result.json`）。

### 6.2 进度与结果

```http
GET /api/tournament/history?limit=20
→ 200 {"tasks": [{"task_id": "t_…", "status": "done", "done": 114000,
                  "total": 114000, "strategy_count": 20, "rounds": 5,
                  "finished_at": "…", "has_report": true}, …]}   // 服务重启后可载入

GET /api/tournament/<id>
→ 200 {
  "tournament_id": "t_…",
  "status": "running|done|error|cancelled",
  "progress": {"done": 12, "total": 42},
  "result": {TournamentResult} | null,       // status=done 时提供
  "report_url": "/api/tournament/t_…/report",
  "error": null | "中文错误（含 CLI 日志尾部）"
}
```

- `result.matches` 默认包含对局；大结果会被截断为 `[]`，并增加
  `matches_count`（真实场次）与 `matches_truncated: true`，前端据此提示用报告/JSON 查看。

- 进度来自 CLI 的 `--progress-file`（JSON：`{"done","total","status","error"}`），
  Web 端约每 0.2s 轮询一次；开始阶段 `total` 可能为 0（CLI 尚未算出总场数），前端请做兜底。
- 子进程正常退出后读取 `result.json`，状态 `done`；非 0 退出码 → `error`，`error` 字段包含
  `progress.json` 的 error 或 `task.log` 尾部（≤1500 字符），便于排查。
- 取消：`POST /api/tournament/<id>/cancel` → `{"ok": true, "status": "cancelled"}`；
  已结束任务调用取消是幂等的（返回当前状态）。

### 6.3 报告与导出

```http
GET /api/tournament/<id>/report
→ 200 text/html（自包含报告，可在浏览器直接打开；未完成 → 409 conflict）

GET /api/tournament/<id>/export?format=json
→ 200 application/json（Content-Disposition: attachment）

GET /api/tournament/<id>/export?format=csv
→ 200 text/csv（优先 matches.csv，其次 summary.csv）
```

### 6.4 锦标赛回放（`save_replays=true`）

每场对局回放保存在 `results/<tournament_id>/replays/<replay_id>.json`（`replay_id` 出现在
结果 `matches[].replay_id` 与 `replay_ids[]` 中）。两种载入方式等价：

```http
GET /replays/<replay_id>.json                              # 统一入口（前端推荐）
GET /api/tournament/<tournament_id>/replays/<replay_id>.json   # 任务作用域
```

`/api/meta` 的 `replays` 列表也会包含这些回放（便于"回放/分析"视图直接列出）。

---

## 6.5 训练赛（异步任务）

训练赛与锦标赛共用 TaskManager 的子进程/进度/结果读取机制，但使用独立任务前缀
`r_` 和独立 schema `lite3arena.training.v1`。

```http
POST /api/training
{"trainers": ["hold_center", "keep_distance"],
 "trainees": ["orbit", "bulldoze"],
 "seeds_per_pair": 5,
 "arena_ids": ["square_3m"],
 "sensor": "realistic",
 "rules": {"rounds": 5, "round_seconds": 150},
 "max_workers": 12,
 "save_replays": false}
→ 200 {"training_id": "r_20261127_..._ab12cd"}

GET /api/training/<id>
→ 200 {"training_id": "...", "status": "done", "progress": {...},
       "result": {TrainingResult}, "report_url": "/api/training/<id>/report",
       "error": null}
```

- 对局规则：每个被训练者和所有训练者、所有被训练者（含自己）各打
  `seeds_per_pair` 场；训练者之间不打。
- 自对弈 `scored=false`，不计入 `rankings` / 期望得分；`self_matches` 单独统计。
- 请求体支持 `rules`：可传规则预设名（如 `official_corrected`）或完整规则对象
  （`rounds` / `round_seconds` / `contact_mode` / `boundary_mode` / `timeout_outcome` 等）；
  未传则用 `official_corrected`。报告“实验配置”会显示最终规则（v1.5.1）。
- 子进程命令：`python -m lite3_arena training --config <training_config.json>
  --out <out> --progress-file <progress>`。
- 结果文件：`result.json`、`report.html`、`matches.csv`、`summary.csv`、
  `trainers_by_trainee.csv`（v1.5）；回放位于 `<out>/replays/`（开启 `save_replays` 时）。
- `config.trainers/trainees` 与结果条目包含 `display_name`、`alias`、`description`、
  `category`、`tier` —— 即使请求只传字符串 id，服务端也会从策略注册表补全，
  保证报告里的名称与选择列表一致（v1.5）。
- `per_trainer[key]` 新增 `by_trainee`：`{trainee_key: {matches, stats}}`，
  训练者数据按不同被训练者拆分；原 `stats` 仍保留为合计，兼容旧消费方。
- HTML 报告升级为锦标赛同款：配置/策略描述、总览卡片、期望得分图、
  训练者×被训练者热力图；所有宽表在 `.table-wrap` 内横向滚动（v1.5）。

## 7. 缺陷搜索（bug 搜索）

```http
POST /api/bugfind
{"victim": {"id": "hold_center", "params": {"aggression": 0.7}},
 "opponents": ["keep_distance", "orbit"],
 "seeds": 20,
 "max_workers": 0,
 "victim_sensor": "realistic",
 "opponent_sensor": "harsh",
 "arena_ids": ["square_3m"],
 "spawn_modes": ["symmetric", "near_edge"]}
→ 200 {"bugfind_id": "b_20261121_101500_ef34ab"}

GET /api/bugfind/<id>
→ 200 {
  "bugfind_id": "b_…",
  "status": "running|done|error|cancelled",
  "progress": {"done": 5, "total": 20},
  "report": {BugReport} | null,
  "report_url": "/api/bugfind/b_…/report",
  "error": null | "中文错误"
}

GET /api/bugfind/<id>/report
→ 200 text/html
```

- 子进程命令：`python -m lite3_arena bugfind --victim <id[:k=v]> [--opponents a,b] --seeds N
  [--victim-sensor realistic] [--opponent-sensor harsh]
  [--sensors ideal,realistic,harsh] [--arenas square_3m] [--spawn-modes symmetric,near_edge]
  --out … --progress-file …`。
- 结果文件：`results/<bugfind_id>/bug_report.json`、报告 `report.html`、日志 `task.log`。
- 失败场景回放：`report.replay_ids` / `report.replay_paths` 指向 `results/<bugfind_id>/replays/`；
  同样可用统一入口 `GET /replays/<replay_id>.json` 或
  `GET /api/bugfind/<bugfind_id>/replays/<replay_id>.json` 载入。
- 请求体支持 `victim_sensor` / `opponent_sensor` 分别指定双方感知档；旧字段 `sensor`
  仍兼容（等价于两侧同档）。`sensors` 可传数组表示旧的同档扫描。`arena_ids` /
  `spawn_modes` 也会传给 CLI（此前只存档未生效，这是 v1.4 的修复）。
- 请求体仍会存档到 `results/<bugfind_id>/bugfind_config.json` 备查。
- `victim`/`opponents` 支持 `id` 字符串或 `{id, params}`；参数值会拼成 CLI 语法
  `id:k=v,k2=v2`（值中含逗号/等号会被拒绝，400）。

---

## 8. 依赖可用性与降级策略

| 依赖 | 影响 | 缺失时行为 |
|---|---|---|
| `lite3_arena.core.arenas/profiles/match` | 实时对局 | `/api/meta` 仍可用（列表为空）；`POST /api/session`、`/api/arenas` → 503 unavailable |
| `lite3_arena.core.replay` | 回放自动保存、GIF/HTML 导出 | `GET /replay` 仍可（引擎内存重建）；自动保存跳过；GIF/HTML 导出 → 503 |
| `lite3_arena.strategies.builtins` | 策略列表 | `/api/meta.strategies` 为空；创建会话报"未知策略" 400 |
| `lite3_arena/cli.py` + `__main__.py` | 锦标赛/缺陷搜索 | `POST /api/tournament`、`/api/bugfind` → 503 unavailable（含中文提示） |
| `mujoco` + `lite3_arena/mujoco/backend.py` | MuJoCo 后端 | `/api/meta.backends.mujoco=false`；`backend=mujoco` 创建会话 → 400 |
| `Pillow` | GIF 导出 | 导出 gif → 503（JSON/HTML 不受影响） |
| 前端 `static/index.html` | 页面 | `GET /` → 503 unavailable（API 仍可用） |

服务启动时会在终端打印各项依赖状态；`/api/health` 可探活，`/api/meta` 可查后端可用性。

---

## 9. 测试与验收

### 9.1 运行测试

```bat
.venv\Scripts\python.exe -m pytest tests/test_web_server.py tests/test_web_sessions.py ^
    tests/test_web_tournament.py tests/test_web_integration.py -q
```

| 测试文件 | 覆盖内容 | 依赖 |
|---|---|---|
| `tests/test_web_server.py` | meta 形状、静态文件/MIME/ETag/HEAD、根路径相对资源回退、错误 JSON、路径穿越、场地 CRUD（假场地库）、并发请求、端口自动递增、文档路由、优雅关闭 | 仅标准库 |
| `tests/test_web_sessions.py` | 会话创建/查询/state、start/pause/resume/step/reset、倍速与种子、真人输入与看门狗、SSE（快照/回合/结束/心跳）、result/replay/export、会话上限与过期清理、引擎异常隔离、2 路 SSE 不阻塞、优雅关闭 | 假引擎（不依赖 CORE） |
| `tests/test_web_tournament.py` | 锦标赛/缺陷搜索子进程任务：进度、结果、报告、JSON/CSV 导出、取消、错误传播、CLI 未就绪 503；**真实 CLI 端到端**（CLI 就绪后自动运行） | 假 CLI 脚本 + 可选真实 CLI |
| `tests/test_web_integration.py` | 真实引擎 8x 加速对局、暂停/单步、真实 SSE、真人输入、result/replay 形状、JSON/GIF/HTML 导出下载、真实场地 CRUD、并发会话、MuJoCo 降级 | 真实 CORE/STRATEGIES/REPLAY（未就绪自动跳过） |

### 9.2 冒烟检查（浏览器/curl）

```bat
:: 启动后另开终端
curl http://127.0.0.1:8765/api/health
curl http://127.0.0.1:8765/api/meta
curl -X POST http://127.0.0.1:8765/api/arenas -H "Content-Type: application/json" -d "{\"name\":\"测试场\",\"polygon\":[[-1,-1],[1,-1],[1,1],[-1,1]]}"
curl http://127.0.0.1:8765/api/session/s_xxx/state
curl -N http://127.0.0.1:8765/api/session/s_xxx/stream
```

PowerShell 示例：

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/meta
$body = '{"arena":{"arena_id":"square_3m"},"agents":[{"strategy":"hold_center"},{"strategy":"keep_distance"}],"rules":{"rounds":1,"round_seconds":2},"speed":8}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/api/session -ContentType 'application/json' -Body $body
```

---

## 10. 常见问题（FAQ）

**Q1：启动后浏览器打不开 / 端口被占？**
默认从 8765 起自动 +1 尝试到 8775，终端打印的"地址"才是实际端口。若全部占用，
换 `--port 9000` 或先关闭占用进程（`netstat -ano | findstr :8765`）。

**Q2：`GET /` 返回 503 "前端静态资源尚未就绪"？**
说明 `lite3_arena/web/static/index.html` 不存在（前端尚未构建/安装不完整）。
API 不受影响；把前端文件放到 `lite3_arena/web/static/` 即可，无需重启逻辑变更。

**Q3：`POST /api/session` 返回 503 "实时对局功能不可用"？**
CORE 模块缺失（`lite3_arena.core.match/arenas/profiles` 导入失败）。看终端启动日志里的依赖告警；
这是并行开发期的正常降级，模块就绪后重启服务即可。

**Q4：对局结束取 `/result`、`/replay` 返回 409？**
对局尚未 `match_end`。请轮询 `/state` 的 `finished` 或等 SSE `match_end`；
引擎异常结束（`status=error`）时也没有 result，需要 `reset` 后重开。

**Q5：SSE 没有数据？**
- 会话 `start` 之后才有 snapshot；`hello` 与首帧 snapshot 在连接后立即发送。
- 浏览器直接访问 `/stream` 可能看起来"卡住"——这是正常的流式响应，用 `curl -N` 或前端 `EventSource`。
- 每个连接队列只有 8 帧，慢客户端会丢帧；重连后请重新 `GET /state`。

**Q6：为什么 `speed=8` 时对局推进不如 8 倍快？**
每轮循环最多追赶 500 物理步（防止卡顿后的"快进"）；短对局通常可达接近 8 倍，
长对局在 CPU 饱和时会略低。实时倍数只影响墙钟推进速度，不影响物理步长与确定性。

**Q7：导出的 GIF 很慢/很大？**
GIF 由 Pillow 逐帧渲染（1280×900、20fps），长对局需要数秒并可能几十 MB；建议短对局导出或改用
HTML 回放（体积小、可交互）。

**Q8：锦标赛一直 `running` / `total=0`？**
- CLI 首次 spawn 进程池需要 1~3s，`total` 可能短暂为 0。
- 看 `results/<id>/task.log` 与 `progress.json`；若 CLI 环境错误，任务会变 `error` 并带上日志尾部。
- 若在 8765 端口被占用自动 +1 后仍失败，检查是否被安全软件拦截子进程创建。

**Q9：取消锦标赛后状态是 `cancelled`，为什么 `error` 为 null？**
取消是用户主动行为，不算错误；结果/报告不可用（取报告会 409）。

**Q10：真人策略输入没反应？**
- 确认两只狗中至少一只策略是 `human`（会话信息 `"human": true`）。
- 输入超过 0.75s 断流会被看门狗回零；前端应保持 20Hz 发送。
- 输入按机器人档案限幅（默认 vx≤1.2、|vy|≤0.5、|wz|≤2.6）。

**Q11：`backend=mujoco` 返回 400？**
`/api/meta.backends.mujoco` 为 false，`mujoco_error` 有原因（未安装 `mujoco` 或缺少
`lite3_arena/mujoco/backend.py`）。默认 `planar` 后端完全可用。

**Q12：会话 404"不存在或已过期"？**
已完成会话默认保留 30 分钟（从未开始的保留 2 小时），之后自动清理；请重新创建会话。

**Q13：中文乱码？**
API 均为 UTF-8。Windows 终端（cmd）默认 GBK 显示中文可能乱码，可 `chcp 65001`；
前端 `fetch` 无需特殊处理。CLI 子进程日志按 UTF-8 写入 `task.log`。

**Q14：如何把 Web 服务暴露给局域网？**
默认只绑定 127.0.0.1。可 `--host 0.0.0.0`，但注意本服务**无鉴权**，且允许创建本地子进程
（锦标赛），请勿暴露到不可信网络。

---

## 11. 实现文件与线程模型（开发者参考）

```text
lite3_arena/web/
├── __init__.py        # 导出 serve/create_server/close_server/WebApp
├── server.py          # HTTP 路由、静态文件、SSE、错误处理、端口选择、serve()
├── sessions.py        # CoreDeps（惰性依赖）、MatchSession（后台线程）、SessionManager
├── tournaments.py     # TaskManager：CLI 子进程 + progress 轮询 + 结果/报告/导出
└── static/            # 前端（WEB-FE 维护）
```

- **依赖惰性化**：`server.py` 导入时不 import CORE 模块；`resolve_core_deps()` 在
  `WebApp` 初始化时尝试导入并记录失败原因 → 服务总能启动，缺失能力 503。
- **线程模型**：`ThreadingHTTPServer`（每请求一线程，daemon）；每个对局一个后台线程；
  每个 SSE 连接占用一个 handler 线程 + 独立队列；`threading.Condition` 保护会话状态与引擎步进。
- **子进程**：锦标赛/缺陷搜索通过 `subprocess.Popen([sys.executable, "-m", "lite3_arena", ...])`
  运行 CLI，输出重定向到 `task.log`，轮询 `progress.json`，取消时 `terminate()`（必要时 `kill()`）。
- **关闭顺序**：`close_server()` → `server.shutdown()`（仅当 `serve_forever` 正在运行）→
  `server_close()` → `WebApp.close()`（停止所有会话线程、SSE、终止子进程任务）。

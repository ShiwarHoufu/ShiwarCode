# ShiwarCode

一个本地运行的 AI coding agent。守护进程 `shiwar-core` 持有 LLM 连接、工具会话和事件总线，CLI / TUI 通过本机 TCP 上的 JSON-RPC 与它交互。

- **两种使用方式**：`shiwar run` 跑一次性任务
- `shiwar chat` / `shiwar-tui` 进行多轮会话

---

## 环境要求

- Python **3.12+**
- [uv](https://docs.astral.sh/uv/)
- API key
## 安装

```bash
uv sync
```

配置 API key：

```toml
# ~/.shiwar/config.toml
llm_model = "deepseek-flash"
deepseek_api_key = "sk-..."
```

也可以直接设置 `SHIWAR_DEEPSEEK_API_KEY` 环境变量。

---

## 快速开始

终端 1 启动守护进程：

```bash
uv run shiwar-core
```

终端 2 使用任意客户端：

```bash
uv run shiwar ping
uv run shiwar run --goal "读一下 README.md，总结主要章节"
uv run shiwar chat
uv run shiwar-tui
```

---

## 命令一览

### `shiwar-core` — 守护进程

```bash
uv run shiwar-core
SHIWAR_PORT=8000 uv run shiwar-core   # 临时换端口
```

- 前台运行，`Ctrl+C` 停止。
- 默认监听 `127.0.0.1:7438`。
- 所有客户端共享同一个 core；停机时会取消正在执行的 run 并写出 `run.finished(cancelled)`。
- 只有本机（loopback）客户端能指定 `workspace_root`；`SHIWAR_HOST=0.0.0.0` 时默认拒绝远程 root，
  除非显式设置 `SHIWAR_ALLOW_REMOTE_WORKSPACE=true`（等同于允许远程读写本机任意路径，谨慎开启）。

### `shiwar` — CLI

```bash
uv run shiwar --version              # 打印版本号
uv run shiwar ping                   # 探测 core 是否存活，打印版本 / uptime / 延迟
uv run shiwar run --goal "..."       # 一次性任务；以当前目录为 workspace
uv run shiwar run --goal "..." --workspace DIR   # 显式指定 workspace
uv run shiwar chat                   # 多轮交互会话；支持 /skill、/compact
uv run shiwar trace [RUN_ID]         # 查看 trace 时间线
```

#### `shiwar trace`

```bash
uv run shiwar trace                          # 全部记录
uv run shiwar trace <RUN_ID>                 # 只看某次 run
uv run shiwar trace --layer llm              # ipc | event | llm
uv run shiwar trace --direction "CORE→LLM"   # 按方向过滤
uv run shiwar trace --raw                    # 输出原始 NDJSON
uv run shiwar trace -f                       # 跟随新记录
uv run shiwar trace <RUN_ID> --layer llm -f
```

- 只读 `~/.shiwar/traces/core.jsonl`，不连接 daemon。
- 覆盖四层：IPC 命令/响应、事件总线、IPC 推送、LLM 请求/响应。
- 文件不存在时退出码 `1`。

### `shiwar-tui` — 终端界面

```bash
uv run shiwar-tui                    # 新建 chat 会话
uv run shiwar-tui --replay RUN_ID    # 连接时回放某次 run 的历史事件
```

按键：

| 按键 | 作用 |
|---|---|
| `Enter` | 发送输入；补全弹窗打开时选中当前项 |
| `Shift+Enter` / `Alt+Enter` / `Cmd+Enter` / `Ctrl+J` | 换行 |
| `Ctrl+Q` | 退出（退出前尽力关闭会话） |
| `/` | 打开 skill 补全（`↑/↓` 移动、`Tab` / `Enter` 选中、`Esc` 关闭） |
| 鼠标点击工具块 | 展开 / 折叠完整的参数与输出 |
| 审批时| 允许一次 / 总是允许 / 拒绝 / 总是拒绝（`↑/↓` + `Enter` 也可以） |

可以在 `~/.shiwar/config.toml` 里关掉调试信息（默认全部显示）：

```toml
tui_show_host = false
tui_show_session_id = false
tui_show_usage = false
tui_show_run_id = false
tui_show_steps = false
```

---

## 配置

优先级（低 → 高）： **字段默认值 < `~/.shiwar/config.toml` < `.env`（仅 `SHIWAR_ENV_FILE` 显式指定时） < 真实环境变量**。

环境变量统一带 `SHIWAR_` 前缀；TOML 里直接用字段名（如 `port`、`max_steps`）。`extra="forbid"`，出现未定义的键会直接启动失败。

`.env` 不会自动加载。需要时用 `SHIWAR_ENV_FILE` 显式指定；该文件里只认 `SHIWAR_*` 键，

TOML 示例：

```toml
# ~/.shiwar/config.toml
port = 7438
max_steps = 20
llm_model = "deepseek-flash"
trace_include_llm_payload = false
permission_timeout_s = 60
compact_auto_threshold = 0.85
compact_tool_result_limit = 8000
compact_tool_result_keep = 4000
llm_thinking_budget = 1024

# 运行产物位置；默认在 ~/.shiwar 下
runs_dir = "~/.shiwar/runs"
sessions_dir = "~/.shiwar/sessions"
allow_remote_workspace = false

# TUI 显示开关（默认全部显示；关掉后界面更干净）
tui_show_host = true          # 顶部状态栏的 host:port
tui_show_session_id = true    # 顶部状态栏的 session id
tui_show_usage = true         # usage 行 + 状态栏的 ctx 占用率
tui_show_run_id = true        # run / 子 Agent 的 id
tui_show_steps = true         # step 行 + run 结束时的步数
```

---

## 数据目录

**项目级配置跟随 workspace**（客户端启动目录；`--workspace` 可覆盖）：

```
<workspace>/
└── .shiwar/
    ├── context.md              # Project 记忆（可选，手写）
    ├── agents/<name>.toml      # 项目级 Agent 角色（覆盖用户 / 内建）
    └── skills/
        ├── <name>.md           # 项目级 skill
        └── <name>/SKILL.md     # 目录式 skill
```

**运行产物是 daemon 全局的**（默认在 `~/.shiwar`，可用 `runs_dir` / `sessions_dir` 覆盖）：

```
~/.shiwar/
├── runs/<run_id>/
│   ├── events.jsonl            # 本次 run 的完整事件流
│   ├── tasks.json              # agent 用 task_* 工具创建的任务
│   └── summary_<ts>.md         # 非会话 run 的自动压缩摘要（可选）
├── runs/<child_run_id>/        # 子 Agent 的 run 目录，与父 run 平级
│   ├── events.jsonl
│   └── tasks.json
├── sessions/<sid>/
│   ├── meta.json               # id / mode / status / title / run_ids / workspace_root
│   ├── thread.jsonl            # 多轮对话历史记录（包含 thinking 块）
│   ├── thread_<ts>.jsonl.bak   # 每次压缩前自动备份的完整历史
│   ├── summary_<ts>.md         # 每次压缩的摘要原文
│   └── notes.md                # note_save 沉淀的持久事实
├── context.md                  # Global 记忆（跨项目、跨会话，用户手写）
├── agents/<name>.toml          # 用户级 Agent 角色
├── skills/                     # 用户级 skill
├── traces/core.jsonl           # 系统级 trace
├── logs/core.log               # 守护进程日志（可关闭）
└── policy.toml                 # 跨 session 的权限决策（always_allow / always_deny）
```

---

## Agent 工具

| 工具 | 参数 | 说明 |
|---|---|---|
| `read_file` | `path` | 读取文件，512 KB 截断；禁止越出 workspace |
| `write_file` | `path`, `content` | 写入文件，自动建父目录，1 MB 上限 |
| `list_dir` | `path`（默认 `.`）, `max_depth`（默认 2） | 树状列目录，深度 ≤ 4、条目 ≤ 200 |
| `bash` | `command`, `timeout`（默认 60） | 在 workspace 下执行，上限 120s，输出 64 KB 截断 |
| `task_create` | `subject`, `description`, `blocked_by` | 创建任务，依赖必须已存在 |
| `task_update` | `task_id`, `status`, `add_blocked_by`, `remove_blocked_by` | 更新任务状态 / 依赖 |
| `task_list` | — | 列出带状态标记的任务 |
| `task_get` | `task_id` | 查看任务 JSON |
| `note_save` | `content` | 仅会话 run 注册；把持久事实写入 `notes.md`，后续轮次注入 system prompt |
| `spawn_agent` | `description`, `prompt`, `run_in_background`, `subagent_type` | 派生子 Agent；冷启动上下文，最大嵌套两层 |
| `agent_result` | `run_id` | 查询后台子 Agent；同一次 run 内有效 |
| `<server>__<tool>` | 由 MCP `tools/list` 决定 | MCP 工具，`server` 名只允许 `[A-Za-z0-9_-]` |


---

## Subagent

`spawn_agent` 在**隔离的冷启动上下文**中派生子 Agent：孩子只看到传入的 `prompt`，看不到父对话。

| 参数 | 说明 |
|---|---|
| `description` | 3–5 个词，显示在进度里 |
| `prompt` | 完整任务描述；子 Agent 唯一能看到的输入 |
| `run_in_background` | `true` 时立即返回 `run_id`，用 `agent_result` 轮询 |
| `subagent_type` | 角色名；留空使用默认提示和子 Agent 默认工具集 |

```toml
# <workspace>/.shiwar/agents/tester.toml
[agent]
description = "测试 agent"
system_prompt = """
你是测试专家。只读取代码并设计测试用例。
"""
allowed_tools = ["read_file", "list_dir"]
model = ""            # 留空复用父 provider；非空时按模型新建 provider
```

---

## Skills

Skill 是用 Markdown 写的可复用工作流。在会话里发 `/name args` 触发；`args` 会替换正文中的 `$ARGUMENTS`。

文件位置（同名时项目 > 用户 > 内建；项目的 `.shiwar/skills` 相对客户端 workspace root）：

```
<workspace>/.shiwar/skills/<name>.md
<workspace>/.shiwar/skills/<name>/SKILL.md
~/.shiwar/skills/<name>.md
~/.shiwar/skills/<name>/SKILL.md
```

示例：

```markdown
---
name: review
description: 对指定路径做代码审查
allowed_tools:
  - read_file
  - list_dir
  - bash
---
你是一位严格的代码审查员。请审查：$ARGUMENTS

输出格式：
## 严重
## 建议
## 可选
```

- `allowed_tools` 非空时，本次 run 的 registry 只保留这些工具；为空表示不限制。

---

## MCP

通过 JSON-RPC 2.0 接入外部 MCP server，支持 `stdio` 与 `tcp`。配置写在 `~/.shiwar/config.toml`：

```toml
[[mcp_servers]]
name = "filesystem"
transport = "stdio"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "."]
env = { SOME_TOKEN = "..." }

[[mcp_servers]]
name = "local"
transport = "tcp"
host = "127.0.0.1"
port = 3100
```

也可以用环境变量传 JSON：

```bash
SHIWAR_MCP_SERVERS='[{"name":"filesystem","command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","."]}]'
```
---

## 权限审批

模型执行工具前会先过一遍策略；需要审批时由客户端提示，服务端挂起等待回答。

默认策略：

- `bash` 命令里出现绝对路径、`~`、`..`、盘符、UNC、`%USERPROFILE%`、`$env:` 或显式 `cd` 时，**强制每次审批**，即使之前选过“总是允许”。
- `always_allow` / `always_deny` 同时写 session 内存和 `~/.shiwar/policy.toml`；`allow_once` / `deny_once` 只对本次生效。
- 审批超时（默认 60 秒，`permission_timeout_s=0` 表示不超时）按拒绝处理；会话关闭时挂起的审批也会被拒绝。
- `spawn_agent` 默认 ASK；`agent_result` 只读查询，默认 ALLOW。
- MCP 工具以及其它未登记工具默认 ASK；`always_allow` 后同样持久化。

`policy.toml` 示例：

```toml
[always]
bash = "allow"
write_file = "deny"
```

- 只认 `allow` / `deny`，其它值忽略。
- 删除该文件即可重置所有持久化决策。
- 运行中修改需要重启 core 才生效。


---

## 开发

```bash
make lint              # ruff check + mypy
make test              # 单元测试
make integration-test  # 集成测试（会 spawn 真实 daemon；e2e 无 key 自动 skip）
make check             # 以上全部
```

等价的直接命令：

```bash
uv run ruff check src tests
uv run mypy src
uv run pytest tests/unit -v
uv run pytest tests/integration -v
uv run pytest tests/ -v
uv run pytest tests/unit/test_session_store.py::test_meta_roundtrip -v
```

代码结构：

```
src/shiwarcode/
├── core/                 # 守护进程
│   ├── app.py            # CoreApp：注册 IPC handler、会话管理、停机
│   ├── runner.py         # AgentRunner：构建工具表、执行一轮 run
│   ├── loop.py           # AgentLoop：plan → act → observe；自动压缩触发
│   ├── context.py        # ExecutionContext：消息历史 / 三层记忆 / 终态
│   ├── compact/          # L1 tool_result 截断 + L5 摘要压缩
│   ├── memory/           # Global / Project 记忆文件加载
│   ├── session/          # 会话模型、文件存储、SessionManager（含手动压缩和 /skill）
│   ├── permissions/      # 工具权限策略、policy.toml 持久化、审批挂起
│   ├── agents/           # AgentProfile：TOML 角色配置 + 内建 planner/executor/reviewer
│   ├── skills/           # SkillLoader：Markdown + frontmatter + $ARGUMENTS
│   ├── subagent/         # spawn_agent / agent_result / BackgroundTaskRegistry
│   ├── mcp/              # JSON-RPC 客户端、McpTool、server 生命周期
│   ├── tools/            # 工具基类、注册表、内置工具、factory.py（根/子 Agent 共用）
│   ├── bus/              # JSON-RPC 协议模型、EventBus、事件写盘
│   ├── llm/              # LLMProvider 协议与 DeepSeek 实现（含 thinking）
│   ├── trace/            # trace 记录与 TracingProvider
│   └── transport/        # SocketServer / SocketClient / 广播
├── cli/                  # shiwar 命令行
└── tui/                  # shiwar-tui（app.py 管生命周期，widgets.py 管组件）
```

## 测试说明

- `tests/unit/`：不联网、不依赖 daemon，用 `tmp_path` 和假 provider。
- `tests/integration/`：大部分会 spawn 真实 core 子进程；需要真实 API 的用例在没 key 时自动 skip。
- 测试里 `isolated_env` 会把 cwd 切到临时目录，并把权限策略、记忆文件、`runs` / `sessions` 目录都指到 tmp，不会污染真实 `~/.shiwar`。

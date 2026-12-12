import asyncio
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.css.query import NoMatches
from textual.widget import Widget
from textual.widgets import Label, Static

from shiwarcode.core.bus.events import (
    ContextCompactedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
    PermissionDeniedEvent,
    PermissionRequestedEvent,
    RunFinishedEvent,
    RunStartedEvent,
    SessionClosedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.config import TuiDisplayConfig
from shiwarcode.core.transport.socket_client import IpcError, SocketClient
from shiwarcode.tui.widgets import (
    ChatTextArea,
    LLMStreamBlock,
    PermissionBlock,
    PermissionSelect,
    SlashCompleteWidget,
    ToolCallBlock,
)

_TOPICS = [
    "session.*",
    "run.*",
    "step.*",
    "tool.*",
    "llm.*",
    "permission.*",
    "context.*",
    "skill.*",
    "subagent.*",
]
_RECONNECT_DELAY = 2.0

# 启动 banner：5 行方块字 logo + 一行操作提示
_LOGO_ROWS = (
    "█████  █   █  █████  █   █   ███   ████    ████   ███   ████   █████",
    "█      █   █    █    █   █  █   █  █   █  █      █   █  █   █  █    ",
    "█████  █████    █    █ █ █  █████  ████   █      █   █  █   █  ████ ",
    "    █  █   █    █    █ █ █  █   █  █ █    █      █   █  █   █  █    ",
    "█████  █   █  █████   █ █   █   █  █  ██   ████   ███   ████   █████",
)
_BANNER_HINT = "输入消息开始对话  ·  Ctrl+Q 退出"
_LOGO_START = (56, 189, 248)  # 青
_LOGO_END = (192, 132, 252)  # 紫


# 按比例插值出渐变色，返回 Rich 能识别的 #rrggbb
def _logo_color(ratio: float) -> str:
    channels = [
        round(start + (end - start) * ratio)
        for start, end in zip(_LOGO_START, _LOGO_END, strict=True)
    ]
    return "#{:02x}{:02x}{:02x}".format(*channels)


# 生成青→紫渐变的大 logo，末尾附上灰色操作提示
def _banner_text() -> Text:
    width = max(len(row) for row in _LOGO_ROWS)
    text = Text()
    for row_index, row in enumerate(_LOGO_ROWS):
        for column, char in enumerate(row):
            if char == " ":
                text.append(" ")
                continue
            ratio = (column + row_index * 12) / (width - 1 + 4 * 12)
            text.append(char, style=_logo_color(ratio))
        text.append("\n")
    text.append(_BANNER_HINT, style="dim")
    return text


class ShiwarTuiApp(App[None]):
    # ShiwarCode 终端 UI：实时显示 core 的事件流，断线自动重连

    TITLE = "ShiwarCode TUI"
    BINDINGS = [Binding("ctrl+q", "quit", "Quit")]
    CSS = """
    Screen { layout: vertical; }
    #status {
        height: 1;
        background: $primary;
        color: $text;
        padding: 0 1;
    }
    #log-view { height: 1fr; }
    #banner { width: 1fr; height: auto; padding: 1 2 0 2; text-align: center; }
    Static.log-line { padding: 0 2; }
    /* 用户输入整行用不同底色标出，和 agent 输出区分 */
    Static.user-line {
        width: 1fr;
        background: $surface-lighten-1;
    }
    """

    # 初始化连接参数、显示开关、当前的 LLM 流式块和还没结束的工具调用块
    def __init__(
        self,
        host: str,
        port: int,
        replay_run_id: str | None = None,
        display: TuiDisplayConfig | None = None,
    ) -> None:
        super().__init__()
        self._host = host
        self._port = port
        self._replay_run_id = replay_run_id
        # 默认全开：不传 display 时保持原有信息量
        self._display_config = display or TuiDisplayConfig()
        # TUI 启动目录即本次会话的 workspace；项目 skill / agents 都跟随它
        self._workspace_root = str(Path.cwd().resolve())
        self._client: SocketClient | None = None
        self._current_llm: LLMStreamBlock | None = None
        self._pending_tool_blocks: dict[str, ToolCallBlock] = {}
        self._pending_permission_blocks: dict[str, PermissionBlock] = {}
        self._permission_select: PermissionSelect | None = None
        self._session_id: str | None = None
        self._busy = False
        self._header_state = "connecting"
        self._last_context_pct: float = 0.0
        # 每个 run 的开始时间：用事件自带的 ts 计算耗时，回放历史时同样准确
        self._run_started_at: dict[str, datetime] = {}
        # 斜杠补全候选：本地 /compact + core 返回的 skill
        self._slash_items: list[tuple[str, str]] = [
            ("compact", "compress context window")
        ]
        # 正在运行的子 Agent：run_id -> description，用于嵌套渲染和过滤噪音事件
        self._subagent_run_ids: dict[str, str] = {}

    # 构建界面：顶部状态栏 + 滚动的日志视图（banner 是首行，会随内容滚走）+ 底部输入框
    def compose(self) -> ComposeResult:
        yield Label("● connecting...", id="status")
        with VerticalScroll(id="log-view"):
            yield Static(_banner_text(), id="banner")
        yield ChatTextArea(id="prompt", show_line_numbers=False)

    # 挂载后启动 socket worker，输入框先禁用
    def on_mount(self) -> None:
        self.run_worker(self._socket_loop(), exclusive=True, name="socket")
        prompt = self._prompt()
        if prompt is not None:
            prompt.disabled = True
            prompt.border_title = "connecting..."

    # 构建斜杠命令候选：本地 /compact + core 返回的 skill
    @staticmethod
    def _skill_items(raw: list[dict[str, Any]]) -> list[tuple[str, str]]:
        items: list[tuple[str, str]] = [("compact", "compress context window")]
        for skill in raw:
            name = str(skill.get("name", "")).strip()
            if not name:
                continue
            description = str(skill.get("description", "")).splitlines()
            first = description[0].strip() if description else ""
            if len(first) > 60:
                first = first[:57] + "..."
            items.append((name, first))
        return items

    # 从 core 拉取 skill 列表；失败时保留 /compact
    async def _load_skills(self, client: SocketClient) -> None:
        try:
            result = await client.send_command(
                "skill.list",
                {"type": "skill.list", "workspace_root": self._workspace_root},
                timeout=5.0,
            )
        except (IpcError, OSError, RuntimeError):
            return
        raw = result.get("skills", [])
        if isinstance(raw, list):
            skills = [item for item in raw if isinstance(item, dict)]
            self._slash_items = self._skill_items(skills)

    # 根据 / 前缀挂载、更新或移除补全弹窗
    async def on_chat_text_area_slash_changed(
        self, event: ChatTextArea.SlashChanged
    ) -> None:
        if event.query is None:
            self._remove_slash_popup()
            return
        try:
            popup = self.query_one(SlashCompleteWidget)
        except NoMatches:
            popup = SlashCompleteWidget(self._slash_items)
            await self.mount(popup, before="#prompt")
        popup.set_query(event.query)

    # 选中补全项后把 /{name} 填回输入框
    def on_slash_complete_widget_selected(
        self, event: SlashCompleteWidget.Selected
    ) -> None:
        prompt = self._prompt()
        if prompt is not None:
            prompt.text = f"/{event.skill_name} "
            prompt.move_cursor(prompt.document.end)
        self._remove_slash_popup()

    # 移除补全弹窗（不存在时静默）
    def _remove_slash_popup(self) -> None:
        try:
            self.query_one(SlashCompleteWidget).remove()
        except NoMatches:
            pass

    # 安全获取输入框；组件测试里未挂载时返回 None
    def _prompt(self) -> ChatTextArea | None:
        try:
            return self.query_one("#prompt", ChatTextArea)
        except NoMatches:
            return None

    # 连接正常时的状态行：host / session / 状态各自受显示开关控制
    def _connected_line(self, state: str, style: str) -> Text:
        line = Text.assemble(("● connected", "green"))
        if self._display_config.show_host:
            line.append(f"  {self._host}:{self._port}")
        if self._display_config.show_session_id and self._session_id:
            line.append(f"  {self._session_id}")
        line.append(f"  {state}", style=style)
        return line

    # 刷新状态栏：连接状态 + 当前 session + run 状态 + 上下文占用率
    def _update_header(self, state: str) -> None:
        self._header_state = state
        try:
            status = self.query_one("#status", Label)
        except NoMatches:
            return
        if state == "not_connected":
            line = Text("● not connected — retrying in 2s", style="red")
        elif state == "disconnected":
            line = Text("● disconnected — retrying in 2s", style="red")
        elif state == "connecting":
            line = self._connected_line("connecting", "green")
        elif state.startswith("error"):
            line = Text(f"● {state}", style="red")
        else:
            color = "green" if state == "ready" else "yellow"
            line = self._connected_line(state, color)
        if self._display_config.show_usage and self._last_context_pct > 0:
            line.append("  ")
            line.append_text(self._render_ctx(self._last_context_pct))
        status.update(line)

    # 上下文占用率的紧凑显示：70% 黄、85% 红
    @staticmethod
    def _render_ctx(pct: float) -> Text:
        label = f"ctx:{pct * 100:.1f}%"
        if pct >= 0.85:
            style = "bold red"
        elif pct >= 0.70:
            style = "yellow"
        else:
            style = "dim"
        return Text(label, style=style)

    # 退出前尽力关闭会话；失败也不阻塞退出
    async def action_quit(self) -> None:
        client = self._client
        if client is not None and self._session_id is not None:
            try:
                await client.send_command(
                    "session.close",
                    {"type": "session.close", "session_id": self._session_id},
                    timeout=1.0,
                )
            except (IpcError, OSError, RuntimeError):
                pass
        self.exit()

    # 输入框提交：追加 user 行、进入 busy、把消息发给当前会话
    async def on_chat_text_area_submitted(self, event: ChatTextArea.Submitted) -> None:
        content = event.value.strip()
        if not content:
            return

        # 本地命令：手动压缩当前会话
        if content == "/compact":
            event.text_area.text = ""
            if self._client is None or self._session_id is None or self._busy:
                await self._append(
                    Static(Text("agent busy or disconnected"), classes="log-line")
                )
                return
            self._busy = True
            event.text_area.disabled = True
            event.text_area.border_title = "compacting..."
            await self._append(
                Static(
                    Text.assemble(("> ", "bold"), "/compact"),
                    classes="log-line user-line",
                )
            )
            self._update_header("compacting")
            self.run_worker(self._do_compact(), name="compact", exclusive=False)
            return

        if self._client is None or self._session_id is None or self._busy:
            await self._append(
                Static(Text("agent busy or disconnected"), classes="log-line")
            )
            return

        self._busy = True
        prompt = event.text_area
        prompt.text = ""
        prompt.disabled = True
        prompt.border_title = "agent is working..."
        await self._append(
            Static(Text.assemble(("> ", "bold"), content), classes="log-line user-line")
        )
        self._update_header("running")
        # 发送放进 worker：长 RPC 不能阻塞 Textual 的消息泵，否则审批控件的按键收不到
        self.run_worker(
            self._do_send_message(content), name="send_message", exclusive=False
        )

    # 在 worker 里发送消息；出错时恢复输入框
    async def _do_send_message(self, content: str) -> None:
        if self._client is None or self._session_id is None:
            return
        try:
            await self._client.send_command(
                "session.send_message",
                {
                    "type": "session.send_message",
                    "session_id": self._session_id,
                    "content": content,
                },
                timeout=None,
            )
        except (IpcError, OSError, RuntimeError) as e:
            self._busy = False
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = False
                prompt.border_title = (
                    "type a message — Enter to send, Shift+Enter for newline"
                )
            self._update_header("ready")
            await self._append(Static(Text(f"send error: {e}"), classes="log-line"))

    # 在 worker 里执行手动压缩；结束后恢复输入框，失败只打一行错误
    async def _do_compact(self) -> None:
        try:
            if self._client is None or self._session_id is None:
                return
            result = await self._client.send_command(
                "session.compact",
                {
                    "type": "session.compact",
                    "session_id": self._session_id,
                    "focus": "",
                },
                timeout=None,
            )
            summary_tokens = int(result.get("summary_tokens", 0))
            saved_tokens = int(result.get("saved_tokens", 0))
            await self._append(
                Static(
                    Text.assemble(
                        ("⚡ Context compacted", "bold cyan"),
                        f"  summary={summary_tokens} tokens  "
                        f"saved≈{saved_tokens} tokens",
                    ),
                    classes="log-line",
                )
            )
        except (IpcError, OSError, RuntimeError) as e:
            await self._append(
                Static(Text(f"compact error: {e}"), classes="log-line")
            )
        finally:
            self._busy = False
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = False
                prompt.border_title = (
                    "type a message — Enter to send, Shift+Enter for newline"
                )
                prompt.focus()
            self._update_header("ready")

    # 收到审批请求：日志里放摘要，输入框上方放可聚焦的选择控件
    async def _show_permission(self, event: PermissionRequestedEvent) -> None:
        # 回放历史 run 时不能弹交互控件，只留一行只读记录
        if self._replay_run_id is not None:
            line = Text.assemble(
                ("? permission", "bold red"),
                "  ",
                (event.tool_name, "bold"),
                f"  {event.param_preview}",
                ("  (history)", "dim"),
            )
            await self._append(Static(line, classes="log-line"))
            return

        block = PermissionBlock(event.tool_use_id, event.tool_name, event.param_preview)
        self._pending_permission_blocks[event.tool_use_id] = block
        await self._append(block)

        select = PermissionSelect(event.tool_use_id)
        self._permission_select = select
        await self.mount(select, before="#prompt")
        select.focus()
        prompt = self._prompt()
        if prompt is not None:
            prompt.disabled = True
            prompt.border_title = "permission required"

    # 移除当前审批选择控件
    async def _remove_permission_select(self) -> None:
        select = self._permission_select
        self._permission_select = None
        if select is not None:
            try:
                await select.remove()
            except Exception:
                pass

    # 决策到达：收缩摘要、移除选择控件；run 还在继续，输入框保持禁用
    async def _resolve_permission(self, tool_use_id: str, decision: str) -> None:
        block = self._pending_permission_blocks.pop(tool_use_id, None)
        if block is not None:
            block.resolve(decision)
        await self._remove_permission_select()
        prompt = self._prompt()
        if prompt is not None:
            prompt.border_title = "agent is working..."

    # 会话结束 / 断线：把还挂着的审批块标成拒绝并清掉控件
    async def _clear_permissions(self) -> None:
        for block in self._pending_permission_blocks.values():
            block.resolve("deny_once")
        self._pending_permission_blocks.clear()
        await self._remove_permission_select()

    # 用户在内联控件上作出选择：发送 IPC 响应并收缩卡片
    async def on_permission_select_decided(
        self, message: PermissionSelect.Decided
    ) -> None:
        tool_use_id = message.tool_use_id
        decision = message.decision
        await self._resolve_permission(tool_use_id, decision)
        if self._client is None:
            return
        try:
            await self._client.send_command(
                "permission.respond",
                {
                    "type": "permission.respond",
                    "tool_use_id": tool_use_id,
                    "decision": decision,
                },
            )
        except (IpcError, OSError, RuntimeError) as e:
            await self._append(
                Static(Text(f"permission error: {e}"), classes="log-line")
            )

    # 向日志视图追加一个 widget 并滚动到底部
    async def _append(self, widget: Widget) -> None:
        log_view = self.query_one("#log-view", VerticalScroll)
        await log_view.mount(widget)
        log_view.scroll_end(animate=False)

    # 结束当前 LLM 流式块：渲染成 Markdown，下一个 token 另起新块
    def _break_llm(self) -> None:
        if self._current_llm is not None:
            self._current_llm.finalize_markdown()
        self._current_llm = None

    # 取出并移除某个 tool_use_id 对应的工具块；找不到（对不上或已经回填过）返回 None
    def _take_tool_block(self, tool_use_id: str) -> ToolCallBlock | None:
        block = self._pending_tool_blocks.get(tool_use_id)
        if block is not None:
            del self._pending_tool_blocks[tool_use_id]
        return block

    # 管理 SocketClient 的生命周期：连接、订阅、建会话、收事件；断了就等 2 秒重连
    async def _socket_loop(self) -> None:
        while True:
            client = SocketClient(self._host, self._port)
            try:
                await client.connect()
            except OSError:
                self._update_header("not_connected")
                await asyncio.sleep(_RECONNECT_DELAY)
                continue

            self._client = client
            self._update_header("connecting")
            loop_task = asyncio.create_task(client.run_event_loop())

            async def on_event(event: BaseModel) -> None:
                await self._handle_event(event)

            client.on_event(on_event)
            try:
                params: dict[str, Any] = {"type": "event.subscribe", "topics": _TOPICS}
                if self._replay_run_id is not None:
                    params["replay_from_run"] = self._replay_run_id
                await client.send_command("event.subscribe", params)
                self._replay_run_id = None  # 历史只回放一次，重连时不再重复

                created = await client.send_command(
                    "session.create",
                    {
                        "type": "session.create",
                        "mode": "chat",
                        "workspace_root": self._workspace_root,
                    },
                )
                self._session_id = str(created["session_id"])
                await self._load_skills(client)
                prompt = self._prompt()
                if prompt is not None:
                    prompt.disabled = False
                    prompt.border_title = (
                        "type a message — Enter to send, Shift+Enter for newline"
                    )
                    prompt.focus()
                self._update_header("ready")
                await loop_task
            except IpcError as e:
                self._update_header(f"error: {e}")
            except OSError:
                # 订阅期间连接断了或超时（TimeoutError / ConnectionError 都是 OSError）：按断线处理
                pass
            finally:
                loop_task.cancel()
                await asyncio.gather(loop_task, return_exceptions=True)
                self._client = None
                self._session_id = None
                self._busy = False
                self._last_context_pct = 0.0
                self._run_started_at.clear()
                self._subagent_run_ids.clear()
                self._remove_slash_popup()
                self._break_llm()  # 断线后收到的第一个 token 另起一块，不接在半句话后面
                await self._clear_permissions()
                prompt = self._prompt()
                if prompt is not None:
                    prompt.disabled = True
                    prompt.border_title = "disconnected, retrying..."
                await client.close()

            self._update_header("disconnected")
            await asyncio.sleep(_RECONNECT_DELAY)

    # 按事件类型往日志视图里追加内容；llm.token 累积在当前流式块里，其它事件各占一行
    async def _handle_event(self, event: BaseModel) -> None:
        if isinstance(event, LlmTokenEvent):
            if self._current_llm is None:
                block = LLMStreamBlock()
                self._current_llm = block
                await self._append(block)
            self._current_llm.append_token(event.token)
            return

        self._break_llm()

        # 审批请求：日志里放摘要，输入框上方放选择控件
        if isinstance(event, PermissionRequestedEvent):
            await self._show_permission(event)
            return

        # 审批被超时 / 断连 / 策略拒绝：收缩对应卡片（用户主动拒绝时卡片已先行处理）
        if isinstance(event, PermissionDeniedEvent):
            if self._replay_run_id is None:
                await self._resolve_permission(event.tool_use_id, event.decision)
            return

        # 一轮结束：解除 busy，重新启用输入框
        if isinstance(event, SessionWaitingForInputEvent):
            self._busy = False
            await self._clear_permissions()
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = False
                prompt.border_title = (
                    "type a message — Enter to send, Shift+Enter for newline"
                )
                prompt.focus()
            self._update_header("ready")
            return

        if isinstance(event, SessionClosedEvent):
            self._busy = False
            await self._clear_permissions()
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = True
                prompt.border_title = "session closed"
            self._update_header("disconnected")
            return

        # 子 Agent 的 step / usage 不进父视图；嵌套进度由 subagent.* 事件表示
        if isinstance(event, (StepStartedEvent, StepFinishedEvent, LlmUsageEvent)):
            if event.run_id in self._subagent_run_ids:
                return

        # skill 调用单独一行
        if isinstance(event, SkillInvokedEvent):
            args = event.arguments.strip()
            skill_line = Text.assemble(("▶ skill ", "bold cyan"), f"/{event.skill_name}")
            if args:
                skill_line.append(f"  {args}", style="dim")
            await self._append(Static(skill_line, classes="log-line"))
            return

        # 子 Agent 开始：记录 run_id，后续工具块缩进显示
        if isinstance(event, SubagentStartedEvent):
            self._subagent_run_ids[event.run_id] = event.description
            started_line = Text.assemble(
                ("┌─ ", "dim"),
                (event.description, "cyan"),
            )
            if self._display_config.show_run_id:
                started_line.append(f"  {event.run_id[:8]}", style="dim")
            await self._append(Static(started_line, classes="log-line"))
            return

        # 子 Agent 结束：带状态和耗时
        if isinstance(event, SubagentFinishedEvent):
            description = self._subagent_run_ids.pop(event.run_id, "")
            success = event.status == "success"
            finished_line = Text.assemble(
                ("└─ ", "dim"),
                ("✓" if success else "✗", "bold green" if success else "bold red"),
                f"  {description}",
                (f"  {event.elapsed_ms / 1000:.1f}s", "dim"),
            )
            if event.reason:
                finished_line.append(f"  {event.reason}", style="red")
            await self._append(Static(finished_line, classes="log-line"))
            return

        # 每一行都用 Text 拼：Text 不会被当成 Rich 标记解析，token 里出现 [bold] 也不会出问题
        line: Text | None = None
        if isinstance(event, RunStartedEvent):
            self._run_started_at[event.run_id] = event.ts
            # goal 就是用户刚提交的内容，日志里已经用 "> ..." 打印过，这里不再重复
            line = Text.assemble(("▶ run", "bold blue"))
            if self._display_config.show_run_id:
                line.append(f"  {event.run_id}")
        elif isinstance(event, StepStartedEvent):
            if self._display_config.show_steps:
                line = Text.assemble(
                    ("  step ", "bold"), str(event.step), ("  planning...", "dim")
                )
        elif isinstance(event, ToolCallStartedEvent):
            # 工具调用是一块可展开的 widget：先挂上，等 finished / failed 再回填结果
            new_block = ToolCallBlock(event.tool_name, event.params)
            if event.run_id in self._subagent_run_ids:
                # 子 Agent 的工具块缩进，和父 Agent 区分开
                new_block.styles.padding = (0, 2, 0, 6)
            self._pending_tool_blocks[event.tool_use_id] = new_block
            await self._append(new_block)
        elif isinstance(event, ToolCallFinishedEvent):
            tool_block = self._take_tool_block(event.tool_use_id)
            if tool_block is not None:  # 找不到（比如重连后补发的）就忽略
                tool_block.set_result(event.output, event.elapsed_ms)
        elif isinstance(event, ToolCallFailedEvent):
            tool_block = self._take_tool_block(event.tool_use_id)
            if tool_block is not None:
                tool_block.set_result(event.error_message, event.elapsed_ms, is_error=True)
        elif isinstance(event, StepFinishedEvent):
            if self._display_config.show_steps:
                line = Text.assemble(("  step ", "bold"), str(event.step), ("  done", "dim"))
        elif isinstance(event, RunFinishedEvent):
            color = "green" if event.status == "success" else "red"
            line = Text.assemble(("■ ", color), event.status)
            if self._display_config.show_steps:
                line.append(f"  {event.steps} steps")
            started_at = self._run_started_at.pop(event.run_id, None)
            if started_at is not None:
                elapsed = max(0.0, (event.ts - started_at).total_seconds())
                line.append(f"  {elapsed:.1f}s", style="dim")
        elif isinstance(event, ContextCompactedEvent):
            self._last_context_pct = 0.0
            self._update_header(self._header_state)
            # 手动压缩的结果由 _do_compact 打印（带 saved_tokens），这里只处理自动压缩
            if event.trigger == "auto":
                line = Text.assemble(
                    ("⚡ context compacted", "bold cyan"),
                    f"  original≈{event.original_tokens} "
                    f"→ summary={event.summary_tokens} tokens",
                )
        elif isinstance(event, LlmUsageEvent):
            self._last_context_pct = event.context_pct
            if self._display_config.show_usage:
                self._update_header(self._header_state)
                line = Text.assemble(
                    ("  usage  ", "dim"),
                    (
                        f"in={event.input_tokens} out={event.output_tokens} "
                        f"cache_read={event.cache_read_input_tokens}",
                        "dim",
                    ),
                )

        if line is not None:  # 不认识的事件（core.started、llm.model_selected 等）不显示
            await self._append(Static(line, classes="log-line"))

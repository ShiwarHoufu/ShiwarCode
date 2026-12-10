import asyncio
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
    LlmTokenEvent,
    LlmUsageEvent,
    RunFinishedEvent,
    RunStartedEvent,
    SessionClosedEvent,
    SessionWaitingForInputEvent,
    StepFinishedEvent,
    StepStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.transport.socket_client import IpcError, SocketClient
from shiwarcode.tui.widgets import ChatTextArea, LLMStreamBlock, ToolCallBlock

_TOPICS = ["session.*", "run.*", "step.*", "tool.*", "llm.*"]
_RECONNECT_DELAY = 2.0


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
    Static.log-line { padding: 0 2; }
    """

    # 初始化连接参数、当前的 LLM 流式块和还没结束的工具调用块
    def __init__(self, host: str, port: int, replay_run_id: str | None = None) -> None:
        super().__init__()
        self._host = host
        self._port = port
        self._replay_run_id = replay_run_id
        self._client: SocketClient | None = None
        self._current_llm: LLMStreamBlock | None = None
        self._pending_tool_blocks: dict[str, ToolCallBlock] = {}
        self._session_id: str | None = None
        self._busy = False

    # 构建界面：顶部状态栏 + 滚动的日志视图 + 底部输入框
    def compose(self) -> ComposeResult:
        yield Label("● connecting...", id="status")
        yield VerticalScroll(id="log-view")
        yield ChatTextArea(id="prompt", show_line_numbers=False)

    # 挂载后启动 socket worker，输入框先禁用
    def on_mount(self) -> None:
        self.run_worker(self._socket_loop(), exclusive=True, name="socket")
        prompt = self._prompt()
        if prompt is not None:
            prompt.disabled = True
            prompt.border_title = "connecting..."

    # 安全获取输入框；组件测试里未挂载时返回 None
    def _prompt(self) -> ChatTextArea | None:
        try:
            return self.query_one("#prompt", ChatTextArea)
        except NoMatches:
            return None

    # 刷新状态栏：连接状态 + 当前 session + run 状态，状态用颜色区分
    def _update_header(self, state: str) -> None:
        try:
            status = self.query_one("#status", Label)
        except NoMatches:
            return
        session = f"  {self._session_id}" if self._session_id else ""
        if state == "not_connected":
            status.update(Text("● not connected — retrying in 2s", style="red"))
        elif state == "disconnected":
            status.update(Text("● disconnected — retrying in 2s", style="red"))
        elif state == "connecting":
            status.update(
                Text.assemble(
                    ("● connected", "green"),
                    f"  {self._host}:{self._port}  connecting",
                )
            )
        elif state.startswith("error"):
            status.update(Text(f"● {state}", style="red"))
        else:
            color = "green" if state == "ready" else "yellow"
            status.update(
                Text.assemble(
                    ("● connected", "green"),
                    f"  {self._host}:{self._port}{session}  ",
                    (state, color),
                )
            )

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
            Static(Text.assemble(("> ", "bold"), content), classes="log-line")
        )
        self._update_header("running")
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
            prompt.disabled = False
            prompt.border_title = "type a message — Enter to send, Shift+Enter for newline"
            self._update_header("ready")
            await self._append(Static(Text(f"send error: {e}"), classes="log-line"))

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
                    "session.create", {"type": "session.create", "mode": "chat"}
                )
                self._session_id = str(created["session_id"])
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
                self._break_llm()  # 断线后收到的第一个 token 另起一块，不接在半句话后面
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

        # 一轮结束：解除 busy，重新启用输入框
        if isinstance(event, SessionWaitingForInputEvent):
            self._busy = False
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
            prompt = self._prompt()
            if prompt is not None:
                prompt.disabled = True
                prompt.border_title = "session closed"
            self._update_header("disconnected")
            return

        # 每一行都用 Text 拼：Text 不会被当成 Rich 标记解析，token 里出现 [bold] 也不会出问题
        line: Text | None = None
        if isinstance(event, RunStartedEvent):
            line = Text.assemble(("▶ run  ", "bold blue"), event.run_id, "  ", event.goal)
        elif isinstance(event, StepStartedEvent):
            line = Text.assemble(("  step ", "bold"), str(event.step), ("  planning...", "dim"))
        elif isinstance(event, ToolCallStartedEvent):
            # 工具调用是一块可展开的 widget：先挂上，等 finished / failed 再回填结果
            new_block = ToolCallBlock(event.tool_name, event.params)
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
            line = Text.assemble(("  step ", "bold"), str(event.step), ("  done", "dim"))
        elif isinstance(event, RunFinishedEvent):
            color = "green" if event.status == "success" else "red"
            line = Text.assemble(("■ run  ", color), event.status, f"  {event.steps} steps")
        elif isinstance(event, LlmUsageEvent):
            line = Text.assemble(
                ("  usage  ", "dim"),
                f"in={event.input_tokens} out={event.output_tokens} "
                f"cache_read={event.cache_read_input_tokens}",
            )

        if line is not None:  # 不认识的事件（core.started、llm.model_selected 等）不显示
            await self._append(Static(line, classes="log-line"))

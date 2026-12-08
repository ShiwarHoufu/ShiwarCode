import asyncio
import json
from typing import Any

from pydantic import BaseModel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Label, Static

from shiwarcode.core.bus.events import (
    LlmTokenEvent,
    LlmUsageEvent,
    RunFinishedEvent,
    RunStartedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)
from shiwarcode.core.transport.socket_client import IpcError, SocketClient

_TOPICS = ["run.*", "step.*", "tool.*", "llm.*"]
_RECONNECT_DELAY = 2.0
_PARAMS_PREVIEW = 60  # 摘要里参数预览的最大字符数
_OUTPUT_PREVIEW = 50  # 摘要里结果预览的最大字符数


# 超长文本截断成预览，后面加省略号
def _preview(text: str, limit: int) -> str:
    return text[:limit] + "…" if len(text) > limit else text


# 每行前面缩进四个空格，让多行输出在展开视图里对齐
def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


class LLMStreamBlock(Static):
    """在同一个 Static widget 里累积 LLM 流式 token：每来一个 token 就原地刷新。"""

    DEFAULT_CSS = "LLMStreamBlock { padding: 0 2; }"

    # 初始化为空文本块
    def __init__(self) -> None:
        super().__init__(Text(""))
        self._text = ""

    # 追加一个 token 并刷新显示；用 Text 包一层，token 里的 [bold] 不会被当成 Rich 标记
    def append_token(self, token: str) -> None:
        self._text += token
        self.update(Text(self._text))


class ToolCallBlock(Widget):
    """可折叠的工具调用块：折叠时只显示摘要，点击后换成完整的参数和输出。"""

    DEFAULT_CSS = """
    ToolCallBlock { height: auto; }
    ToolCallBlock > .summary { padding: 0 2; }
    ToolCallBlock > .detail { display: none; padding: 0 4; }
    ToolCallBlock.expanded > .summary { display: none; }
    ToolCallBlock.expanded > .detail { display: block; }
    """

    # 初始化工具调用信息；结果要等 tool.call_finished / call_failed 才回填
    def __init__(self, tool_name: str, params: dict[str, Any]) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._params_full = json.dumps(params, ensure_ascii=False)
        self._output = ""
        self._elapsed_ms = 0
        self._is_error = False
        self._finished = False

    def compose(self) -> ComposeResult:
        yield Static(self._summary(), classes="summary")
        yield Static(Text(""), classes="detail")

    # 生成摘要文本：工具名 + 参数预览；结束后再加一行结果预览和耗时
    def _summary(self) -> Text:
        line = Text.assemble(
            ("  ✎ ", "yellow"),
            (self._tool_name, "bold"),
            "  ",
            (_preview(self._params_full, _PARAMS_PREVIEW), "dim"),
        )
        if self._finished:
            color = "red" if self._is_error else "dim"
            hint = "  ▸ click to expand" if len(self._output) > _OUTPUT_PREVIEW else ""
            line.append("\n  ↳ ")
            line.append(_preview(self._output, _OUTPUT_PREVIEW), style=color)
            line.append(f"  {self._elapsed_ms}ms", style="dim")
            line.append(hint, style="dim")
        return line

    # 工具调用结束：回填结果并刷新摘要
    def set_result(self, output: str, elapsed_ms: int, *, is_error: bool = False) -> None:
        self._output = output
        self._elapsed_ms = elapsed_ms
        self._is_error = is_error
        self._finished = True
        self.query_one(".summary", Static).update(self._summary())

    # 点击切换展开 / 折叠；还没结束的工具调用不能展开（结果还没回来）
    def on_click(self) -> None:
        if not self._finished:
            return
        if "expanded" in self.classes:
            self.remove_class("expanded")
            return
        detail = Text()
        detail.append("  ✎ ", style="yellow")
        detail.append(self._tool_name, style="bold")
        detail.append(f"  {self._elapsed_ms}ms\n\n", style="dim")
        detail.append("params:\n", style="dim")
        detail.append(f"    {self._params_full}\n\n")
        detail.append("output:\n", style="dim")
        detail.append(f"{_indent(self._output) or '    (empty)'}\n\n")
        detail.append("  ▾ click to collapse", style="dim")
        self.query_one(".detail", Static).update(detail)
        self.add_class("expanded")


class ShiwarTuiApp(App[None]):
    # ShiwarCode 终端 UI：实时显示 core 的事件流，断线自动重连

    TITLE = "ShiwarCode TUI"
    BINDINGS = [Binding("q", "quit", "Quit")]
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
        self._current_llm: LLMStreamBlock | None = None
        self._pending_tool_blocks: dict[str, ToolCallBlock] = {}

    # 构建界面：顶部状态栏 + 滚动的日志视图
    def compose(self) -> ComposeResult:
        yield Label("● connecting...", id="status")
        yield VerticalScroll(id="log-view")

    # 挂载后启动 socket worker
    def on_mount(self) -> None:
        self.run_worker(self._socket_loop(), exclusive=True, name="socket")

    # 向日志视图追加一个 widget 并滚动到底部
    async def _append(self, widget: Widget) -> None:
        log_view = self.query_one("#log-view", VerticalScroll)
        await log_view.mount(widget)
        log_view.scroll_end(animate=False)

    # 结束当前 LLM 流式块（下一个 token 将开启新块）
    def _break_llm(self) -> None:
        self._current_llm = None

    # 取出并移除某个 tool_use_id 对应的工具块；找不到（对不上或已经回填过）返回 None
    def _take_tool_block(self, tool_use_id: str) -> ToolCallBlock | None:
        block = self._pending_tool_blocks.get(tool_use_id)
        if block is not None:
            del self._pending_tool_blocks[tool_use_id]
        return block

    # 管理 SocketClient 的生命周期：连接、订阅、收事件；断了就等 2 秒重连
    async def _socket_loop(self) -> None:
        status = self.query_one("#status", Label)

        while True:
            client = SocketClient(self._host, self._port)
            try:
                await client.connect()
            except OSError:
                status.update("● not connected — retrying in 2s")
                await asyncio.sleep(_RECONNECT_DELAY)
                continue

            status.update(f"● connected  {self._host}:{self._port}")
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
                await loop_task
            except IpcError as e:
                status.update(f"● subscribe failed: {e}")
            except OSError:
                # 订阅期间连接断了或超时（TimeoutError / ConnectionError 都是 OSError）：按断线处理
                pass
            finally:
                loop_task.cancel()
                await asyncio.gather(loop_task, return_exceptions=True)
                self._break_llm()  # 断线后收到的第一个 token 另起一块，不接在半句话后面
                await client.close()

            status.update("● disconnected — retrying in 2s")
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

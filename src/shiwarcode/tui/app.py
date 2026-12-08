import asyncio
import json
from typing import Any

from pydantic import BaseModel
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.widgets import Label, RichLog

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
    #log { height: 1fr; }
    """

    # 初始化连接参数和 token 缓冲区
    def __init__(self, host: str, port: int, replay_run_id: str | None = None) -> None:
        super().__init__()
        self._host = host
        self._port = port
        self._replay_run_id = replay_run_id
        self._token_buf = ""

    # 构建界面：顶部状态栏 + 可滚动的事件日志
    def compose(self) -> ComposeResult:
        yield Label("● connecting...", id="status")
        yield RichLog(id="log", wrap=True)

    # 挂载后启动 socket worker
    def on_mount(self) -> None:
        self.run_worker(self._socket_loop(), exclusive=True, name="socket")

    # 管理 SocketClient 的生命周期：连接、订阅、收事件；断了就等 2 秒重连
    async def _socket_loop(self) -> None:
        log = self.query_one("#log", RichLog)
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
                self._handle_event(event, log)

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
                self._flush_tokens(log)
                await client.close()

            status.update("● disconnected — retrying in 2s")
            await asyncio.sleep(_RECONNECT_DELAY)

    # 把攒在缓冲区里的 token 整行写进日志并清空
    def _flush_tokens(self, log: RichLog) -> None:
        if self._token_buf:
            log.write(Text(self._token_buf))
            self._token_buf = ""

    # 按事件类型写一行；llm.token 先攒着，遇到下一个非 token 事件时整行写出
    def _handle_event(self, event: BaseModel, log: RichLog) -> None:
        if isinstance(event, LlmTokenEvent):
            self._token_buf += event.token
            return
        self._flush_tokens(log)

        # 每一行都用 Text 拼：Text 不会被当成 Rich 标记解析，token 里出现 [bold] 也不会出问题
        if isinstance(event, RunStartedEvent):
            log.write(Text.assemble(("▶ run  ", "bold blue"), event.run_id, "  ", event.goal))
        elif isinstance(event, StepStartedEvent):
            log.write(Text.assemble(("  step ", "bold"), str(event.step), ("  planning...", "dim")))
        elif isinstance(event, ToolCallStartedEvent):
            params = json.dumps(event.params, ensure_ascii=False)
            log.write(Text.assemble(("  tool  ", "green"), event.tool_name, "  ", params))
        elif isinstance(event, ToolCallFinishedEvent):
            line = Text.assemble(("  tool  ", "green"), event.tool_name, ("  ✓  ", "green"))
            log.write(line.append(f"{event.elapsed_ms}ms"))
        elif isinstance(event, ToolCallFailedEvent):
            line = Text.assemble(("  tool  ", "red"), event.tool_name, ("  ✗  ", "red"))
            log.write(line.append(event.error_message))
        elif isinstance(event, StepFinishedEvent):
            log.write(Text.assemble(("  step ", "bold"), str(event.step), ("  done", "dim")))
        elif isinstance(event, RunFinishedEvent):
            color = "green" if event.status == "success" else "red"
            log.write(Text.assemble(("■ run  ", color), event.status, f"  {event.steps} steps"))
        elif isinstance(event, LlmUsageEvent):
            log.write(
                Text.assemble(
                    ("  usage  ", "dim"),
                    f"in={event.input_tokens} out={event.output_tokens} "
                    f"cache_read={event.cache_read_input_tokens}",
                )
            )

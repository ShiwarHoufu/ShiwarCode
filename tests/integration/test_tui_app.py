import asyncio
from pathlib import Path
from typing import Any

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Label, Static

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import LlmTokenEvent
from shiwarcode.core.llm.types import LlmResponse
from shiwarcode.core.llm.types import ToolCallBlock as ToolCall
from shiwarcode.core.transport.socket_client import SocketClient
from shiwarcode.tui.app import LLMStreamBlock, ShiwarTuiApp, ToolCallBlock
from tests.conftest import MockProvider, end_turn, running_core_app, wait_until

pytestmark = pytest.mark.usefixtures("isolated_env")


# TUI 日志视图里已经挂载的所有文本
def _log_text(app: ShiwarTuiApp) -> str:
    view = app.query_one("#log-view", VerticalScroll)
    return "\n".join(str(child.content) for child in view.children if isinstance(child, Static))


# 状态栏当前的文字
def _status_text(app: ShiwarTuiApp) -> str:
    return str(app.query_one("#status", Label).content)


# 触发一次 run（不等它结束）并返回 run_id
async def _start_run(host: str, port: int) -> str:
    client = SocketClient(host, port)
    await client.connect()
    loop_task = asyncio.create_task(client.run_event_loop())
    try:
        result = await client.send_command("agent.run", {"type": "agent.run", "goal": "hello"})
    finally:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        await client.close()
    return str(result["run_id"])


# events.jsonl 里已经有 run.finished 这一行了吗
def _has_finished(events_file: Path) -> bool:
    return events_file.exists() and '"type":"run.finished"' in events_file.read_text(
        encoding="utf-8"
    )


async def test_tui_shows_live_events(free_port: int) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        tui = ShiwarTuiApp(host, port)
        async with tui.run_test():
            await wait_until(lambda: "● connected" in _status_text(tui))

            run_id = await _start_run(host, port)
            await wait_until(lambda: "■ run  success" in _log_text(tui))
            text = _log_text(tui)

    assert f"▶ run  {run_id}  hello" in text
    assert "  step 1  planning..." in text
    assert "  step 1  done" in text
    assert "■ run  success  1 steps" in text


# 逐个发布 llm.token 事件后收尾的假 provider
class _StreamingProvider:
    def __init__(self, tokens: list[str]) -> None:
        self._tokens = tokens

    async def chat(
        self,
        messages: Any,
        tool_schemas: Any,
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> Any:
        for token in self._tokens:
            await bus.publish(LlmTokenEvent(run_id=run_id, token=token))
        return end_turn("".join(self._tokens))


# 流式 token 经过 socket 到 TUI，累积在同一个 LLMStreamBlock 里
async def test_tui_streams_tokens_into_one_block(free_port: int) -> None:
    provider = _StreamingProvider(["hel", "lo ", "world"])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        tui = ShiwarTuiApp(host, port)
        async with tui.run_test():
            await wait_until(lambda: "● connected" in _status_text(tui))

            await _start_run(host, port)
            await wait_until(lambda: "■ run  success" in _log_text(tui))

            view = tui.query_one("#log-view", VerticalScroll)
            blocks = [c for c in view.children if isinstance(c, LLMStreamBlock)]

    assert len(blocks) == 1
    assert str(blocks[0].content) == "hello world"


# 模型请求调用一次工具的响应
def _tool_use(name: str, params: dict[str, Any]) -> LlmResponse:
    return LlmResponse(
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": "t1", "name": name, "input": params}],
        tool_calls=[ToolCall(id="t1", name=name, input=params)],
    )


# 一次真实的工具调用（read_file）经过 socket 到 TUI：显示成一块可展开的工具块
async def test_tui_shows_an_expandable_tool_block(free_port: int, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello from file", encoding="utf-8")
    provider = MockProvider([_tool_use("read_file", {"path": "a.txt"}), end_turn()])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        tui = ShiwarTuiApp(host, port)
        async with tui.run_test() as pilot:
            await wait_until(lambda: "● connected" in _status_text(tui))

            await _start_run(host, port)
            await wait_until(lambda: "■ run  success" in _log_text(tui))

            blocks = list(tui.query(ToolCallBlock))
            assert len(blocks) == 1
            summary = str(blocks[0].query_one(".summary", Static).content)
            assert "read_file" in summary
            assert "hello from file" in summary

            await pilot.pause()
            await pilot.click(ToolCallBlock)
            await pilot.pause()
            assert "expanded" in blocks[0].classes
            detail = str(blocks[0].query_one(".detail", Static).content)

    assert "hello from file" in detail


async def test_tui_replays_a_past_run_on_connect(free_port: int, tmp_path: Path) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (_app, host, port):
        run_id = await _start_run(host, port)
        await wait_until(lambda: _has_finished(tmp_path / "runs" / run_id / "events.jsonl"))

        tui = ShiwarTuiApp(host, port, replay_run_id=run_id)
        async with tui.run_test():
            await wait_until(lambda: "■ run  success" in _log_text(tui))
            text = _log_text(tui)

    assert f"▶ run  {run_id}  hello" in text
    assert "  step 1  done" in text
    assert "■ run  success  1 steps" in text


async def test_tui_reconnects_when_core_restarts(free_port: int) -> None:
    tui = ShiwarTuiApp("127.0.0.1", free_port)
    async with tui.run_test():
        await wait_until(lambda: "● not connected" in _status_text(tui))

        async with running_core_app(MockProvider([]), port=free_port):
            await wait_until(lambda: "● connected" in _status_text(tui))
        await wait_until(lambda: "● disconnected" in _status_text(tui))

        async with running_core_app(MockProvider([]), port=free_port):
            await wait_until(lambda: "● connected" in _status_text(tui))

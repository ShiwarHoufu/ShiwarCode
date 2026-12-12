import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from rich.markdown import Markdown
from textual.containers import VerticalScroll
from textual.widgets import Label, Static

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import LlmTokenEvent
from shiwarcode.core.llm.types import LlmResponse
from shiwarcode.core.llm.types import ToolCallBlock as ToolCall
from shiwarcode.core.transport.socket_client import SocketClient
from shiwarcode.tui.app import ShiwarTuiApp
from shiwarcode.tui.widgets import (
    ChatTextArea,
    LLMStreamBlock,
    PermissionBlock,
    PermissionSelect,
    ToolCallBlock,
)
from tests.conftest import MockProvider, end_turn, running_core_app, wait_until

pytestmark = pytest.mark.usefixtures("isolated_env")


# TUI 日志视图里已经挂载的所有文本；流结束的 LLM 块取 Markdown 原文
def _log_text(app: ShiwarTuiApp) -> str:
    view = app.query_one("#log-view", VerticalScroll)
    parts: list[str] = []
    for child in view.children:
        if isinstance(child, Static):
            content = child.content
            parts.append(content.markup if isinstance(content, Markdown) else str(content))
    return "\n".join(parts)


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
            await wait_until(lambda: "■ success" in _log_text(tui))
            text = _log_text(tui)

    assert f"▶ run  {run_id}" in text
    assert "  step 1  planning..." in text
    assert "  step 1  done" in text
    assert "■ success  1 steps" in text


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
            await wait_until(lambda: "■ success" in _log_text(tui))

            view = tui.query_one("#log-view", VerticalScroll)
            blocks = [c for c in view.children if isinstance(c, LLMStreamBlock)]

    assert len(blocks) == 1
    # 一轮结束后块已 finalize 成 Markdown，原文保留在 markdown 源里
    assert blocks[0].content.markup == "hello world"  # type: ignore[attr-defined]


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
            await wait_until(lambda: "■ success" in _log_text(tui))

            blocks = list(tui.query(ToolCallBlock))
            assert len(blocks) == 1
            summary = str(blocks[0].query_one(".summary", Static).content)
            assert summary == "  ✎ read_file"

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
            await wait_until(lambda: "■ success" in _log_text(tui))
            text = _log_text(tui)

    assert f"▶ run  {run_id}" in text
    assert "  step 1  done" in text
    assert "■ success  1 steps" in text


async def test_tui_reconnects_when_core_restarts(free_port: int) -> None:
    tui = ShiwarTuiApp("127.0.0.1", free_port)
    async with tui.run_test():
        await wait_until(lambda: "● not connected" in _status_text(tui))

        async with running_core_app(MockProvider([]), port=free_port):
            await wait_until(lambda: "● connected" in _status_text(tui))
        await wait_until(lambda: "● disconnected" in _status_text(tui))

        async with running_core_app(MockProvider([]), port=free_port):
            await wait_until(lambda: "● connected" in _status_text(tui))


# 在输入框里回车发一轮：user 行、token、run 结果、prompt 恢复，thread 落盘
async def test_tui_chat_turn_through_the_input_box(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([end_turn("hi there")])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        tui = ShiwarTuiApp(host, port)
        async with tui.run_test() as pilot:
            await wait_until(lambda: "ready" in _status_text(tui))
            prompt = tui.query_one("#prompt", ChatTextArea)
            assert not prompt.disabled
            prompt.focus()
            prompt.text = "hello"

            await pilot.press("enter")

            await wait_until(lambda: "> hello" in _log_text(tui))
            await wait_until(lambda: "■ success" in _log_text(tui))
            await wait_until(lambda: not prompt.disabled)
            session_id = tui._session_id

    assert session_id is not None
    thread = tmp_path / "sessions" / session_id / "thread.jsonl"
    rows = [json.loads(line) for line in thread.read_text(encoding="utf-8").splitlines() if line]
    assert rows[0]["role"] == "user"
    assert rows[0]["content"] == "hello"
    assert rows[1]["role"] == "assistant"
    assert "hi there" in json.dumps(rows[1]["content"], ensure_ascii=False)


# 真实 core：审批请求弹出内联控件，按 y 放行后工具执行
async def test_tui_permission_allow(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([_tool_use("bash", {"command": "echo hi"}), end_turn("done")])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        tui = ShiwarTuiApp(host, port)
        async with tui.run_test() as pilot:
            await wait_until(lambda: "ready" in _status_text(tui))
            prompt = tui.query_one("#prompt", ChatTextArea)
            prompt.focus()
            prompt.text = "use bash"
            await pilot.press("enter")

            await wait_until(lambda: len(list(tui.query(PermissionSelect))) == 1)
            await pilot.pause()
            await pilot.press("y")

            await wait_until(lambda: "■ success" in _log_text(tui))
            await wait_until(lambda: not prompt.disabled)

            blocks = list(tui.query(PermissionBlock))
            assert len(blocks) == 1
            assert "allowed (once)" in str(blocks[0].content)

            tool_blocks = list(tui.query(ToolCallBlock))
            assert len(tool_blocks) == 1
            summary = str(tool_blocks[0].query_one(".summary", Static).content)
            assert summary == "  ✎ bash"

            await pilot.pause()
            await pilot.click(ToolCallBlock)
            await pilot.pause()
            detail = str(tool_blocks[0].query_one(".detail", Static).content)
            assert "hi" in detail


# 真实 core：按 n 拒绝，工具不执行，模型拿到 permission_denied 后收尾
async def test_tui_permission_deny(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([_tool_use("bash", {"command": "echo hi"}), end_turn("gave up")])
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        tui = ShiwarTuiApp(host, port)
        async with tui.run_test() as pilot:
            await wait_until(lambda: "ready" in _status_text(tui))
            prompt = tui.query_one("#prompt", ChatTextArea)
            prompt.focus()
            prompt.text = "use bash"
            await pilot.press("enter")

            await wait_until(lambda: len(list(tui.query(PermissionSelect))) == 1)
            await pilot.pause()
            await pilot.press("n")

            await wait_until(lambda: "■ success" in _log_text(tui))
            await wait_until(lambda: not prompt.disabled)

            block = tui.query_one(PermissionBlock)
            assert "denied" in str(block.content)

            tool_blocks = list(tui.query(ToolCallBlock))
            assert len(tool_blocks) == 1
            summary = str(tool_blocks[0].query_one(".summary", Static).content)
            assert summary == "  ✎ bash"

            await pilot.pause()
            await pilot.click(ToolCallBlock)
            await pilot.pause()
            detail = str(tool_blocks[0].query_one(".detail", Static).content)
            assert "Permission denied by user" in detail

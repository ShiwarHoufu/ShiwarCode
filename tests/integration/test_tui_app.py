import asyncio
from pathlib import Path

import pytest
from textual.widgets import Label, RichLog

from shiwarcode.core.transport.socket_client import SocketClient
from shiwarcode.tui.app import ShiwarTuiApp
from tests.conftest import MockProvider, end_turn, running_core_app, wait_until

pytestmark = pytest.mark.usefixtures("isolated_env")


# TUI 日志里已经写出的所有文本
def _log_text(app: ShiwarTuiApp) -> str:
    log = app.query_one("#log", RichLog)
    return "\n".join(strip.text.rstrip() for strip in log.lines)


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

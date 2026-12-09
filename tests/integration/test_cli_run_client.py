import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.cli.commands.run import _run_async
from shiwarcode.core.config import Settings
from shiwarcode.core.llm.types import LlmResponse
from shiwarcode.core.transport.socket_client import SocketClient
from shiwarcode.core.transport.socket_server import SocketServer
from tests.conftest import MockProvider, core_app_config, end_turn, running_core_app, wait_until

pytestmark = pytest.mark.usefixtures("isolated_env")


# 每次调用先等一会儿再回答
class _SlowProvider:
    def __init__(self, delay: float) -> None:
        self._delay = delay

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: Any,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        await asyncio.sleep(self._delay)
        return end_turn()


# events.jsonl 最后一行的 type；文件还没有内容时返回 None
def _last_type(path: Path) -> str | None:
    if not path.exists():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    return str(json.loads(lines[-1])["type"]) if lines else None


async def test_run_prints_progress_and_exits_0(
    free_port: int, capsys: pytest.CaptureFixture[str]
) -> None:
    config = core_app_config(free_port)
    async with running_core_app(MockProvider([end_turn()]), port=free_port, config=config):
        code = await _run_async("hello", config)

    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    assert re.fullmatch(r"\[run\] \d{8}-\d{6}-[0-9a-f]{6}", lines[0])
    assert lines[1:3] == ["[step 1] planning...", "[step 1] done"]
    assert re.fullmatch(r"\[run\] success  1 steps  \d+\.\ds", lines[3])


async def test_failed_run_exits_1(free_port: int, capsys: pytest.CaptureFixture[str]) -> None:
    config = core_app_config(free_port)
    provider = MockProvider([], exc=RuntimeError("api down"))
    async with running_core_app(provider, port=free_port, config=config):
        code = await _run_async("hello", config)

    assert code == 1
    assert "[run] failed (llm_error)  1 steps" in capsys.readouterr().out


async def test_missing_api_key_exits_1(free_port: int, capsys: pytest.CaptureFixture[str]) -> None:
    config = Settings(host="127.0.0.1", port=free_port, log_file="")  # 没设 key
    async with running_core_app(None, port=free_port, config=config):
        code = await _run_async("hello", config)

    assert code == 1
    assert "SHIWAR_DEEPSEEK_API_KEY" in capsys.readouterr().err


async def test_core_not_running_exits_1(free_port: int, capsys: pytest.CaptureFixture[str]) -> None:
    code = await _run_async("hello", core_app_config(free_port))  # 这个端口上什么都没起
    assert code == 1
    err = capsys.readouterr().err
    assert "core not running" in err
    assert "shiwar-core" in err


async def test_lost_connection_during_run_exits_1(
    free_port: int, capsys: pytest.CaptureFixture[str]
) -> None:
    async def subscribe(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        return {"subscription_id": "sub-1", "replayed_count": 0}

    async def agent_run(params: dict[str, Any], writer: asyncio.StreamWriter) -> dict[str, Any]:
        async def hang_up_later() -> None:
            await asyncio.sleep(0.05)  # 回了 run_id 之后、run.finished 之前把连接掐掉
            writer.close()

        asyncio.create_task(hang_up_later())
        return {"run_id": "r1"}

    server = SocketServer("127.0.0.1", free_port)
    server.register("event.subscribe", subscribe)
    server.register("agent.run", agent_run)
    await server.start()
    try:
        code = await _run_async("hello", Settings(host="127.0.0.1", port=free_port))
    finally:
        await server.stop()

    assert code == 1
    assert "lost connection to core" in capsys.readouterr().err


async def test_run_continues_after_the_client_disconnects(
    free_port: int, tmp_path: Path
) -> None:
    config = core_app_config(free_port)
    async with running_core_app(_SlowProvider(0.3), port=free_port, config=config) as (
        _app,
        _host,
        port,
    ):
        client = SocketClient("127.0.0.1", port)
        await client.connect()
        loop_task = asyncio.create_task(client.run_event_loop())
        try:
            await client.send_command(
                "event.subscribe", {"type": "event.subscribe", "topics": ["run.*"]}
            )
            result = await client.send_command(
                "agent.run", {"type": "agent.run", "goal": "hello"}
            )
        finally:
            loop_task.cancel()
            await asyncio.gather(loop_task, return_exceptions=True)
            await client.close()
        run_id = result["run_id"]

        # 客户端已经掉线，run 在 core 里继续跑完
        events_file = tmp_path / "runs" / run_id / "events.jsonl"
        await wait_until(lambda: _last_type(events_file) == "run.finished")

    logged = [
        json.loads(line)
        for line in events_file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert [e["type"] for e in logged] == [
        "run.started",
        "step.started",
        "step.finished",
        "run.finished",
    ]
    assert logged[-1]["status"] == "success"

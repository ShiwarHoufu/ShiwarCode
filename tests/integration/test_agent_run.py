import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.envelope import CONFIG_ERROR, INVALID_PARAMS, RUN_IN_PROGRESS
from shiwarcode.core.bus.events import RunFinishedEvent
from shiwarcode.core.config import Settings
from tests.conftest import BlockingProvider, MockProvider, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 订阅 app 内部总线并收集事件；这里测的是 agent.run 的语义，socket 订阅由 test_event_subscribe 覆盖
class _Collector:
    def __init__(self) -> None:
        self.events: list[BaseModel] = []
        self.finished = asyncio.Event()

    async def handle(self, event: BaseModel) -> None:
        # 会话事件（session.*）也走这条总线，但这个文件只关心 run 生命周期
        if event.model_dump()["type"].startswith("session."):
            return
        self.events.append(event)
        if isinstance(event, RunFinishedEvent):
            self.finished.set()

    def types(self) -> list[str]:
        return [str(e.model_dump()["type"]) for e in self.events]


# 向 app 发一条 JSON-RPC 请求，返回解析后的响应
async def call(host: str, port: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        req = {"jsonrpc": "2.0", "id": "t-1", "method": method, "params": params}
        writer.write(json.dumps(req).encode() + b"\n")
        await writer.drain()
        raw = await asyncio.wait_for(reader.readline(), timeout=5.0)
    finally:
        writer.close()
        await writer.wait_closed()
    return json.loads(raw)


# 读取 runs/<run_id>/events.jsonl 里每一行的 type
def _logged_types(tmp_path: Path, run_id: str) -> list[str]:
    lines = (tmp_path / "runs" / run_id / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["type"] for line in lines if line]


async def test_agent_run_returns_run_id_and_emits_events(free_port: int, tmp_path: Path) -> None:
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await call(host, port, "agent.run", {"type": "agent.run", "goal": "hello"})
        assert "error" not in resp, resp
        run_id = resp["result"]["run_id"]
        assert run_id

        await asyncio.wait_for(collector.finished.wait(), timeout=5.0)
        assert collector.types() == ["run.started", "step.started", "step.finished", "run.finished"]
        assert all(e.model_dump()["run_id"] == run_id for e in collector.events)
        finished = collector.events[-1]
        assert isinstance(finished, RunFinishedEvent)
        assert finished.status == "success"
        # 事件照常落盘
        assert _logged_types(tmp_path, run_id) == [
            "run.started",
            "step.started",
            "step.finished",
            "run.finished",
        ]


async def test_agent_run_without_api_key_returns_config_error(
    free_port: int, tmp_path: Path
) -> None:
    # 没有 deepseek_api_key，也不注入 provider：请求应该在前置校验就被拒
    config = Settings(host="127.0.0.1", port=free_port, log_file="")
    async with running_core_app(None, port=free_port, config=config) as (_app, host, port):
        resp = await call(host, port, "agent.run", {"type": "agent.run", "goal": "hello"})

    assert resp["error"]["code"] == CONFIG_ERROR
    assert "SHIWAR_DEEPSEEK_API_KEY" in resp["error"]["message"]
    assert not (tmp_path / "runs").exists()  # 连 run 目录都没建


async def test_agent_run_rejects_empty_goal(free_port: int) -> None:
    async with running_core_app(MockProvider([]), port=free_port) as (_app, host, port):
        resp = await call(host, port, "agent.run", {"type": "agent.run", "goal": ""})
    assert resp["error"]["code"] == INVALID_PARAMS


async def test_second_run_is_rejected_while_one_is_in_progress(free_port: int) -> None:
    provider = BlockingProvider()
    async with running_core_app(provider, port=free_port) as (_app, host, port):
        first = await call(host, port, "agent.run", {"type": "agent.run", "goal": "first"})
        assert "result" in first, first
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)

        second = await call(host, port, "agent.run", {"type": "agent.run", "goal": "second"})
        assert second["error"]["code"] == RUN_IN_PROGRESS


async def test_shutdown_cancels_the_running_run(free_port: int, tmp_path: Path) -> None:
    provider = BlockingProvider()
    collector = _Collector()
    async with running_core_app(provider, port=free_port) as (app, host, port):
        app._bus.subscribe(collector.handle)
        resp = await call(host, port, "agent.run", {"type": "agent.run", "goal": "slow"})
        run_id = resp["result"]["run_id"]
        await asyncio.wait_for(provider.started.wait(), timeout=5.0)
    # 离开 with 时 app 被 cancel：在跑的 run 收到 run.finished(cancelled) 并落盘

    finished = collector.events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.run_id == run_id
    assert finished.status == "failed"
    assert finished.reason == "cancelled"
    assert _logged_types(tmp_path, run_id)[-1] == "run.finished"


async def test_run_that_crashes_before_starting_still_finishes(
    free_port: int, tmp_path: Path
) -> None:
    # runs 是个普通文件：runner 建 run 目录时就会失败，run.started 永远发不出来
    (tmp_path / "runs").write_text("not a directory", encoding="utf-8")
    async with running_core_app(MockProvider([end_turn()]), port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await call(host, port, "agent.run", {"type": "agent.run", "goal": "hello"})
        run_id = resp["result"]["run_id"]
        await asyncio.wait_for(collector.finished.wait(), timeout=5.0)

    finished = collector.events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.run_id == run_id
    assert finished.status == "failed"
    assert finished.reason == "internal_error"
    assert finished.steps == 0

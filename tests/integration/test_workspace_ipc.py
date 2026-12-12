import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.events import (
    RunFinishedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
)
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock
from tests.conftest import MockProvider, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 订阅 app 内部总线，记录一次 run 的所有事件
class _Collector:
    def __init__(self) -> None:
        self.events: list[BaseModel] = []
        self.finished = asyncio.Event()

    async def handle(self, event: BaseModel) -> None:
        if event.model_dump()["type"].startswith("session."):
            return
        self.events.append(event)
        if isinstance(event, RunFinishedEvent):
            self.finished.set()

    def of_type(self, cls: type[BaseModel]) -> list[Any]:
        return [event for event in self.events if isinstance(event, cls)]


# 发一条 JSON-RPC 请求并读回响应
async def _call(
    host: str, port: int, method: str, params: dict[str, Any]
) -> dict[str, Any]:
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


# 让模型调用一次 read_file
def _read_file(path: str) -> LlmResponse:
    params = {"path": path}
    return LlmResponse(
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": "t1", "name": "read_file", "input": params}],
        tool_calls=[ToolCallBlock(id="t1", name="read_file", input=params)],
    )


# A 目录里的 run 以 A 为根：相对路径读 A 的文件，读不到 B
async def test_agent_run_uses_the_client_workspace(
    free_port: int, tmp_path: Path
) -> None:
    root = tmp_path / "A"
    other = tmp_path / "B"
    root.mkdir()
    other.mkdir()
    (root / "a.txt").write_text("A DATA", encoding="utf-8")
    (other / "b.txt").write_text("B DATA", encoding="utf-8")

    provider = MockProvider([_read_file("a.txt"), end_turn("done")])
    async with running_core_app(provider, port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await _call(
            host,
            port,
            "agent.run",
            {"type": "agent.run", "goal": "read", "workspace_root": str(root)},
        )
        assert "result" in resp, resp
        await asyncio.wait_for(collector.finished.wait(), timeout=5.0)

    finished = collector.of_type(ToolCallFinishedEvent)
    assert [event.output for event in finished] == ["A DATA"]
    assert collector.of_type(ToolCallFailedEvent) == []

    # one_shot 会话把 workspace_root 持久化进 meta.json
    metas = list((tmp_path / "sessions").glob("sess-*/meta.json"))
    assert len(metas) == 1
    assert json.loads(metas[0].read_text(encoding="utf-8"))["workspace_root"] == str(
        root.resolve()
    )


# 同一个 A 目录的 run 读 B 的绝对路径会被工具边界拒绝
async def test_agent_run_cannot_escape_the_client_workspace(
    free_port: int, tmp_path: Path
) -> None:
    root = tmp_path / "A"
    other = tmp_path / "B"
    root.mkdir()
    other.mkdir()
    (other / "b.txt").write_text("B DATA", encoding="utf-8")

    provider = MockProvider([_read_file(str(other / "b.txt")), end_turn("done")])
    async with running_core_app(provider, port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await _call(
            host,
            port,
            "agent.run",
            {"type": "agent.run", "goal": "escape", "workspace_root": str(root)},
        )
        assert "result" in resp, resp
        await asyncio.wait_for(collector.finished.wait(), timeout=5.0)

    failed = collector.of_type(ToolCallFailedEvent)
    assert len(failed) == 1
    assert "outside the workspace" in failed[0].error_message


# chat 会话绑定 root；skill.list 也按 root 找项目 skill
async def test_session_create_and_skill_list_follow_workspace(
    free_port: int, tmp_path: Path
) -> None:
    root = tmp_path / "projA"
    skill_dir = root / ".shiwar" / "skills"
    skill_dir.mkdir(parents=True)
    (skill_dir / "only-a.md").write_text(
        "---\nname: only-a\ndescription: from A\n---\nbody\n", encoding="utf-8"
    )

    async with running_core_app(MockProvider([]), port=free_port) as (
        _app,
        host,
        port,
    ):
        created = await _call(
            host,
            port,
            "session.create",
            {"type": "session.create", "mode": "chat", "workspace_root": str(root)},
        )
        assert "result" in created, created
        sid = created["result"]["session_id"]

        skills = await _call(
            host,
            port,
            "skill.list",
            {"type": "skill.list", "workspace_root": str(root)},
        )
        assert "result" in skills, skills

    meta = json.loads(
        (tmp_path / "sessions" / sid / "meta.json").read_text(encoding="utf-8")
    )
    assert meta["workspace_root"] == str(root.resolve())

    by_name = {skill["name"]: skill for skill in skills["result"]["skills"]}
    assert by_name["only-a"]["source"] == "project"


# 旧的调用方不带 workspace_root：仍回退到 daemon cwd，行为不变
async def test_missing_workspace_root_falls_back_to_daemon_cwd(
    free_port: int, tmp_path: Path
) -> None:
    (tmp_path / "cwd.txt").write_text("CWD DATA", encoding="utf-8")

    provider = MockProvider([_read_file("cwd.txt"), end_turn("done")])
    async with running_core_app(provider, port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await _call(host, port, "agent.run", {"type": "agent.run", "goal": "g"})
        assert "result" in resp, resp
        await asyncio.wait_for(collector.finished.wait(), timeout=5.0)

    finished = collector.of_type(ToolCallFinishedEvent)
    assert [event.output for event in finished] == ["CWD DATA"]

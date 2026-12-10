import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.envelope import SESSION_BUSY
from shiwarcode.core.bus.events import (
    PermissionDeniedEvent,
    PermissionRequestedEvent,
    RunFinishedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
)
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock
from shiwarcode.core.transport.socket_client import IpcError, SocketClient
from tests.conftest import MockProvider, core_app_config, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")

_TOPICS = ["run.*", "tool.*", "permission.*", "session.*"]


def _bash(command: str, uid: str = "t1") -> LlmResponse:
    return LlmResponse(
        stop_reason="tool_use",
        content=[
            {"type": "tool_use", "id": uid, "name": "bash", "input": {"command": command}}
        ],
        tool_calls=[ToolCallBlock(id=uid, name="bash", input={"command": command})],
    )


def _types(events: list[BaseModel]) -> list[str]:
    return [str(event.model_dump()["type"]) for event in events]


# 连接进程内 core：事件收集、审批请求入队、run.finished 置位
class _Client:
    def __init__(self, host: str, port: int) -> None:
        self.socket = SocketClient(host, port)
        self.events: list[BaseModel] = []
        self.permissions: asyncio.Queue[PermissionRequestedEvent] = asyncio.Queue()
        self.finished = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "_Client":
        await self.socket.connect()
        self._loop_task = asyncio.create_task(self.socket.run_event_loop())

        async def on_event(event: BaseModel) -> None:
            self.events.append(event)
            if isinstance(event, PermissionRequestedEvent):
                self.permissions.put_nowait(event)
            if isinstance(event, RunFinishedEvent):
                self.finished.set()

        self.socket.on_event(on_event)
        await self.socket.send_command(
            "event.subscribe", {"type": "event.subscribe", "topics": _TOPICS}
        )
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
        await self.socket.close()

    async def start_run(self, goal: str = "run") -> str:
        self.finished.clear()
        result = await self.socket.send_command(
            "agent.run", {"type": "agent.run", "goal": goal}
        )
        return str(result["run_id"])

    async def create_chat(self) -> str:
        result = await self.socket.send_command(
            "session.create", {"type": "session.create", "mode": "chat"}
        )
        return str(result["session_id"])

    async def next_permission(self, timeout: float = 5.0) -> PermissionRequestedEvent:
        return await asyncio.wait_for(self.permissions.get(), timeout=timeout)

    async def respond(self, event: PermissionRequestedEvent, decision: str) -> None:
        await self.socket.send_command(
            "permission.respond",
            {
                "type": "permission.respond",
                "tool_use_id": event.tool_use_id,
                "decision": decision,
            },
        )

    async def wait_finished(self, timeout: float = 10.0) -> None:
        await asyncio.wait_for(self.finished.wait(), timeout=timeout)


# agent.run 收到审批请求 → allow_once → 工具真的执行
async def test_permission_allow_once_via_agent_run(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([_bash("echo hello"), end_turn("done")])
    config = core_app_config(free_port, permission_policy_file=str(tmp_path / "policy.toml"))
    async with running_core_app(provider, port=free_port, config=config) as (_app, host, port):
        async with _Client(host, port) as client:
            await client.start_run("permission allow")
            request = await client.next_permission()
            assert request.tool_name == "bash"
            assert request.param_preview == "command='echo hello'"
            assert request.session_id

            await client.respond(request, "allow_once")
            await client.wait_finished()

    types = _types(client.events)
    assert "permission.requested" in types
    assert "permission.granted" in types
    finished = [e for e in client.events if isinstance(e, ToolCallFinishedEvent)]
    assert len(finished) == 1
    assert "hello" in finished[0].output
    assert not any(isinstance(e, ToolCallFailedEvent) for e in client.events)


# 关键：session.send_message 还是长 RPC，同一连接上的 permission.respond 必须能进来
async def test_permission_respond_while_send_message_pending(
    free_port: int, tmp_path: Path
) -> None:
    provider = MockProvider([_bash("echo hello"), end_turn("done")])
    config = core_app_config(free_port, permission_policy_file=str(tmp_path / "policy.toml"))
    async with running_core_app(provider, port=free_port, config=config) as (_app, host, port):
        async with _Client(host, port) as client:
            sid = await client.create_chat()
            send_task = asyncio.create_task(
                client.socket.send_command(
                    "session.send_message",
                    {"type": "session.send_message", "session_id": sid, "content": "use bash"},
                    timeout=None,
                )
            )

            request = await client.next_permission()
            assert request.session_id == sid
            await client.respond(request, "allow_once")

            result = await asyncio.wait_for(send_task, timeout=10.0)
            assert result["run_id"]

    assert len([e for e in client.events if isinstance(e, ToolCallFinishedEvent)]) == 1


# 拒绝：工具不执行，tool.call_failed 是 permission_denied
async def test_permission_deny_via_ipc(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([_bash("echo nope"), end_turn("gave up")])
    config = core_app_config(free_port, permission_policy_file=str(tmp_path / "policy.toml"))
    async with running_core_app(provider, port=free_port, config=config) as (_app, host, port):
        async with _Client(host, port) as client:
            await client.start_run("permission deny")
            request = await client.next_permission()
            await client.respond(request, "deny_once")
            await client.wait_finished()

    failed = [e for e in client.events if isinstance(e, ToolCallFailedEvent)]
    denied = [e for e in client.events if isinstance(e, PermissionDeniedEvent)]
    assert len(failed) == 1
    assert failed[0].error_type == "permission_denied"
    assert len(denied) == 1
    assert denied[0].decision == "deny_once"
    assert not any(isinstance(e, ToolCallFinishedEvent) for e in client.events)


# always_allow 落盘；第二次 run 不再发审批请求
async def test_always_allow_persists_across_runs(free_port: int, tmp_path: Path) -> None:
    policy_file = tmp_path / "policy.toml"
    provider = MockProvider(
        [_bash("echo one"), end_turn(), _bash("echo two", uid="t2"), end_turn()]
    )
    config = core_app_config(free_port, permission_policy_file=str(policy_file))
    async with running_core_app(provider, port=free_port, config=config) as (_app, host, port):
        async with _Client(host, port) as client:
            await client.start_run("first")
            request = await client.next_permission()
            await client.respond(request, "always_allow")
            await client.wait_finished()

            second_run = await client.start_run("second")
            await client.wait_finished()

    text = policy_file.read_text(encoding="utf-8")
    assert 'bash = "allow"' in text
    second_requests = [
        event
        for event in client.events
        if isinstance(event, PermissionRequestedEvent) and event.run_id == second_run
    ]
    assert second_requests == []
    second_finished = [
        event
        for event in client.events
        if isinstance(event, ToolCallFinishedEvent) and event.run_id == second_run
    ]
    assert len(second_finished) == 1


# 不回答审批：超时自动拒绝，run 继续收尾
async def test_permission_timeout_via_ipc(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider([_bash("echo hi"), end_turn("gave up")])
    config = core_app_config(
        free_port,
        permission_policy_file=str(tmp_path / "policy.toml"),
        permission_timeout_s=0.2,
    )
    async with running_core_app(provider, port=free_port, config=config) as (_app, host, port):
        async with _Client(host, port) as client:
            await client.start_run("permission timeout")
            request = await client.next_permission()
            assert request.tool_name == "bash"
            await client.wait_finished()

    denied = [e for e in client.events if isinstance(e, PermissionDeniedEvent)]
    failed = [e for e in client.events if isinstance(e, ToolCallFailedEvent)]
    assert len(denied) == 1
    assert denied[0].decision == "timeout"
    assert len(failed) == 1
    assert failed[0].error_type == "permission_denied"


# session.close 会先拒掉挂起的审批；关闭请求本身在 run 进行中返回 SESSION_BUSY
async def test_session_close_cancels_pending_permission(
    free_port: int, tmp_path: Path
) -> None:
    provider = MockProvider([_bash("echo hi"), end_turn()])
    config = core_app_config(free_port, permission_policy_file=str(tmp_path / "policy.toml"))
    async with running_core_app(provider, port=free_port, config=config) as (_app, host, port):
        async with _Client(host, port) as client:
            sid = await client.create_chat()
            send_task = asyncio.create_task(
                client.socket.send_command(
                    "session.send_message",
                    {"type": "session.send_message", "session_id": sid, "content": "use bash"},
                    timeout=None,
                )
            )

            request = await client.next_permission()
            assert request.session_id == sid

            with pytest.raises(IpcError) as excinfo:
                await client.socket.send_command(
                    "session.close", {"type": "session.close", "session_id": sid}
                )
            assert excinfo.value.code == SESSION_BUSY

            await asyncio.wait_for(send_task, timeout=10.0)
            denied = [e for e in client.events if isinstance(e, PermissionDeniedEvent)]
            assert len(denied) == 1
            assert denied[0].decision == "deny_once"

            closed = await client.socket.send_command(
                "session.close", {"type": "session.close", "session_id": sid}
            )
            assert closed["status"] == "closed"

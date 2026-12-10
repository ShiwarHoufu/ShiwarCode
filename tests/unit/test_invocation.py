import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import (
    PermissionDeniedEvent,
    PermissionGrantedEvent,
    PermissionRequestedEvent,
    ToolCallFailedEvent,
)
from shiwarcode.core.llm.types import ToolCallBlock
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.permissions.policy import PermissionDecision, ToolPolicy
from shiwarcode.core.tools.base import BaseTool, ToolResult
from shiwarcode.core.tools.builtin.bash import BashParams
from shiwarcode.core.tools.invocation import _MAX_EVENT_OUTPUT, invoke_tool
from shiwarcode.core.tools.registry import ToolRegistry

_EMPTY_SCHEMA: dict[str, Any] = {"type": "object", "properties": {}, "required": []}


class _EchoTool(BaseTool):
    name = "echo"
    description = "Echoes msg"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"msg": {"type": "string"}},
        "required": ["msg"],
    }

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        return ToolResult(content=str(params["msg"]))


class _FailingTool(BaseTool):
    name = "failing"
    description = "Returns an error result"
    input_schema = _EMPTY_SCHEMA

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        return ToolResult(content="bad path", is_error=True, error_type="schema_error")


class _RaisingTool(BaseTool):
    name = "raising"
    description = "Raises"
    input_schema = _EMPTY_SCHEMA

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        raise self._exc


class _MutatingTool(BaseTool):
    name = "mutating"
    description = "Mutates the params it receives"
    input_schema = _EMPTY_SCHEMA

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        params["extra"] = 1
        return ToolResult(content="ok")


class _SlowTool(BaseTool):
    name = "slow"
    description = "Sleeps until cancelled"
    input_schema = _EMPTY_SCHEMA

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancelled = False

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        return ToolResult(content="never")


class _SleepTool(BaseTool):
    name = "sleep"
    description = "Sleeps for a fixed delay"
    input_schema = _EMPTY_SCHEMA

    def __init__(self, delay: float, timeout: float = 10.0) -> None:
        self._delay = delay
        self.timeout = timeout

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        await asyncio.sleep(self._delay)
        return ToolResult(content="slept")


# 成功的空壳工具，用来隔离权限逻辑和真实工具
class _StubTool(BaseTool):
    name = "stub"
    description = "Succeeds without side effects"
    input_schema = _EMPTY_SCHEMA

    def __init__(self) -> None:
        self.calls = 0

    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        self.calls += 1
        return ToolResult(content="ok")


class _ReadFileStub(_StubTool):
    name = "read_file"


class _BashStub(_StubTool):
    name = "bash"


class _ModelBashStub(_BashStub):
    params_model = BashParams


# 一旦被调用就失败的 manager：证明 schema 校验发生在权限检查之前
class _FailManager(PermissionManager):
    async def check_and_wait(self, *args: Any, **kwargs: Any) -> tuple[bool, str]:
        raise AssertionError("permission check should not run")


def _tc(name: str, params: dict[str, Any] | None = None, uid: str = "t1") -> ToolCallBlock:
    return ToolCallBlock(id=uid, name=name, input=params or {})


# 订阅 bus 并返回收到的事件列表
def _events(bus: EventBus) -> list[BaseModel]:
    received: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handle)
    return received


def _registry(*tools: BaseTool) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in tools:
        registry.register(tool)
    return registry


# 订阅 bus：看到审批请求就按给定决策回复，模拟客户端
def _auto_respond(bus: EventBus, mgr: PermissionManager, decision: str) -> None:
    async def handler(event: BaseModel) -> None:
        if isinstance(event, PermissionRequestedEvent):
            mgr.respond(event.tool_use_id, decision)

    bus.subscribe(handler)


def _names(events: list[BaseModel]) -> list[str]:
    return [type(e).__name__ for e in events]


async def test_successful_call_publishes_started_then_finished() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": "hi"}), bus, "r1")
    assert result == ToolResult(content="hi")
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]
    assert events[0].params == {"msg": "hi"}
    assert events[0].tool_use_id == "t1"
    assert events[1].elapsed_ms >= 0


# 成功调用的 tool.call_finished 带上工具输出
async def test_finished_event_carries_the_tool_output() -> None:
    bus = EventBus()
    events = _events(bus)
    await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": "hi"}), bus, "r1")
    assert events[1].output == "hi"


# 超长输出在事件里被截断，喂给模型的 ToolResult 仍是完整内容
async def test_finished_event_output_is_truncated_but_the_result_is_not() -> None:
    bus = EventBus()
    events = _events(bus)
    long = "a" * (_MAX_EVENT_OUTPUT + 10)
    result = await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": long}), bus, "r1")
    assert events[1].output == "a" * _MAX_EVENT_OUTPUT + "\n[truncated]"
    assert result.content == long


# 刚好到上限的输出不截断
async def test_finished_event_output_at_the_limit_is_not_truncated() -> None:
    bus = EventBus()
    events = _events(bus)
    exact = "a" * _MAX_EVENT_OUTPUT
    await invoke_tool(_registry(_EchoTool()), _tc("echo", {"msg": exact}), bus, "r1")
    assert events[1].output == exact


# 失败的调用走 tool.call_failed，没有 output 字段
async def test_failed_event_has_no_output() -> None:
    bus = EventBus()
    events = _events(bus)
    await invoke_tool(_registry(_FailingTool()), _tc("failing"), bus, "r1")
    assert not hasattr(events[1], "output")


async def test_unknown_tool_fails_with_runtime_error() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(), _tc("nope"), bus, "r1")
    assert result == ToolResult(
        content="unknown tool: nope", is_error=True, error_type="runtime_error"
    )
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]
    assert events[1].error_type == "runtime_error"
    assert events[1].attempt == 1


async def test_missing_required_parameter_fails_with_schema_error() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_EchoTool()), _tc("echo", {}), bus, "r1")
    assert result.is_error
    assert result.error_type == "schema_error"
    assert result.content == "missing required parameters: msg"
    assert events[1].error_type == "schema_error"


async def test_tool_exception_fails_with_runtime_error() -> None:
    bus = EventBus()
    events = _events(bus)
    registry = _registry(_RaisingTool(RuntimeError("tool error")))
    result = await invoke_tool(registry, _tc("raising"), bus, "r1")
    assert result == ToolResult(content="tool error", is_error=True, error_type="runtime_error")
    assert events[1].error_message == "tool error"


async def test_tool_exception_without_message_uses_the_type_name() -> None:
    result = await invoke_tool(
        _registry(_RaisingTool(RuntimeError())), _tc("raising"), EventBus(), "r1"
    )
    assert result.content == "RuntimeError"


async def test_error_result_from_tool_becomes_a_failed_event() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_FailingTool()), _tc("failing"), bus, "r1")
    assert result == ToolResult(content="bad path", is_error=True, error_type="schema_error")
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]
    assert events[1].error_type == "schema_error"


async def test_timeout_fails_and_cancels_the_tool() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _SlowTool()
    result = await invoke_tool(_registry(tool), _tc("slow"), bus, "r1", timeout=0.01)
    assert result.is_error
    assert result.error_type == "timeout"
    assert result.content == "tool timed out after 0.01s"
    assert tool.cancelled
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]


async def test_tools_have_a_default_timeout() -> None:
    assert _EchoTool().timeout == 10.0


# 不传 timeout 时用工具自己声明的 timeout，而不是某个全局默认值
async def test_tool_own_timeout_is_used_by_default() -> None:
    bus = EventBus()
    events = _events(bus)
    result = await invoke_tool(_registry(_SleepTool(10, timeout=0.01)), _tc("sleep"), bus, "r1")
    assert result.is_error
    assert result.error_type == "timeout"
    assert result.content == "tool timed out after 0.01s"
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]


# 显式传入的 timeout 覆盖工具自己的（工具的 timeout 太短也照常成功）
async def test_explicit_timeout_overrides_the_tool_timeout() -> None:
    tool = _SleepTool(0.05, timeout=0.01)
    result = await invoke_tool(_registry(tool), _tc("sleep"), EventBus(), "r1", timeout=1.0)
    assert result == ToolResult(content="slept")


async def test_cancellation_propagates() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _SlowTool()
    task = asyncio.create_task(invoke_tool(_registry(tool), _tc("slow"), bus, "r1"))
    await tool.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tool.cancelled
    assert _names(events) == ["ToolCallStartedEvent"]  # 没有 failed / finished


async def test_tool_receives_a_copy_of_the_params() -> None:
    tool_call = _tc("mutating", {"msg": "hi"})
    await invoke_tool(_registry(_MutatingTool()), tool_call, EventBus(), "r1")
    assert tool_call.input == {"msg": "hi"}


# ── 权限闸门 ─────────────────────────────────────────────────────────────────

# 不传 manager 时保持旧行为：bash 直接执行，没有任何 permission 事件
async def test_without_permission_manager_bash_runs_directly() -> None:
    bus = EventBus()
    events = _events(bus)
    tool = _BashStub()

    result = await invoke_tool(
        _registry(tool), _tc("bash", {"command": "echo hi"}), bus, "r1"
    )

    assert result == ToolResult(content="ok")
    assert tool.calls == 1
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]


# 静态策略 ALLOW 的工具直接执行，不发 permission 事件
async def test_auto_allowed_tool_emits_no_permission_events() -> None:
    mgr = PermissionManager()
    bus = EventBus()
    events = _events(bus)
    tool = _ReadFileStub()

    result = await invoke_tool(
        _registry(tool),
        _tc("read_file", {"path": "a.txt"}),
        bus,
        "r1",
        permission_manager=mgr,
        session_id="s1",
    )

    assert result == ToolResult(content="ok")
    assert tool.calls == 1
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFinishedEvent"]


# 用户 allow_once：requested → granted → 执行 → finished
async def test_user_allow_emits_granted_and_executes() -> None:
    mgr = PermissionManager()
    bus = EventBus()
    events = _events(bus)
    _auto_respond(bus, mgr, "allow_once")
    tool = _BashStub()

    result = await invoke_tool(
        _registry(tool),
        _tc("bash", {"command": "echo hi"}),
        bus,
        "r1",
        permission_manager=mgr,
        session_id="s1",
    )

    assert result == ToolResult(content="ok")
    assert tool.calls == 1
    assert _names(events) == [
        "ToolCallStartedEvent",
        "PermissionRequestedEvent",
        "PermissionGrantedEvent",
        "ToolCallFinishedEvent",
    ]
    requested = events[1]
    assert isinstance(requested, PermissionRequestedEvent)
    assert requested.param_preview == "command='echo hi'"
    assert requested.session_id == "s1"
    assert requested.run_id == "r1"
    granted = events[2]
    assert isinstance(granted, PermissionGrantedEvent)
    assert granted.decision == "allow_once"


# 用户拒绝：工具不执行、不重试，返回 permission_denied
async def test_user_deny_blocks_execution() -> None:
    mgr = PermissionManager()
    bus = EventBus()
    events = _events(bus)
    _auto_respond(bus, mgr, "deny_once")
    tool = _BashStub()

    result = await invoke_tool(
        _registry(tool),
        _tc("bash", {"command": "echo hi"}),
        bus,
        "r1",
        permission_manager=mgr,
        session_id="s1",
    )

    assert result.is_error
    assert result.error_type == "permission_denied"
    assert "Permission denied by user" in result.content
    assert tool.calls == 0
    assert _names(events) == [
        "ToolCallStartedEvent",
        "PermissionRequestedEvent",
        "PermissionDeniedEvent",
        "ToolCallFailedEvent",
    ]
    denied = events[2]
    assert isinstance(denied, PermissionDeniedEvent)
    assert denied.decision == "deny_once"
    failed = events[3]
    assert isinstance(failed, ToolCallFailedEvent)
    assert failed.error_type == "permission_denied"
    assert failed.attempt == 1


# 策略直接拒绝（auto_deny）不打扰用户，也不发 denied 事件
async def test_auto_deny_emits_no_permission_event() -> None:
    mgr = PermissionManager({"bash": ToolPolicy(default=PermissionDecision.DENY)})
    bus = EventBus()
    events = _events(bus)
    tool = _BashStub()

    result = await invoke_tool(
        _registry(tool),
        _tc("bash", {"command": "echo hi"}),
        bus,
        "r1",
        permission_manager=mgr,
        session_id="s1",
    )

    assert result.error_type == "permission_denied"
    assert tool.calls == 0
    assert _names(events) == ["ToolCallStartedEvent", "ToolCallFailedEvent"]


# 审批超时：denied(decision="timeout")，工具不执行
async def test_permission_timeout_denies_execution() -> None:
    mgr = PermissionManager(timeout_s=0.05)
    bus = EventBus()
    events = _events(bus)
    tool = _BashStub()

    result = await invoke_tool(
        _registry(tool),
        _tc("bash", {"command": "echo hi"}),
        bus,
        "r1",
        permission_manager=mgr,
        session_id="s1",
    )

    assert result.error_type == "permission_denied"
    assert tool.calls == 0
    denied = [event for event in events if isinstance(event, PermissionDeniedEvent)]
    assert len(denied) == 1
    assert denied[0].decision == "timeout"


# always_allow 后同一 session 第二次不再发审批请求
async def test_always_allow_skips_the_second_prompt() -> None:
    mgr = PermissionManager()
    bus = EventBus()
    events = _events(bus)
    _auto_respond(bus, mgr, "always_allow")
    tool = _BashStub()

    for command in ("echo one", "echo two"):
        result = await invoke_tool(
            _registry(tool),
            _tc("bash", {"command": command}),
            bus,
            "r1",
            permission_manager=mgr,
            session_id="s1",
        )
        assert result == ToolResult(content="ok")

    assert tool.calls == 2
    assert _names(events).count("PermissionRequestedEvent") == 1


# 参数校验在权限之前：schema 错误时 manager 根本不会被调用
async def test_schema_error_skips_permission_check() -> None:
    mgr = _FailManager()

    # 没有 params_model 的工具走 required 字段检查
    fallback = await invoke_tool(
        _registry(_EchoTool()),
        _tc("echo", {}),
        EventBus(),
        "r1",
        permission_manager=mgr,
    )
    assert fallback.error_type == "schema_error"

    # 有 params_model 的工具走模型校验
    modeled = await invoke_tool(
        _registry(_ModelBashStub()),
        _tc("bash", {"command": "echo hi", "timeout": 0}),
        EventBus(),
        "r1",
        permission_manager=mgr,
    )
    assert modeled.error_type == "schema_error"

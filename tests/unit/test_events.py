from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from shiwarcode.core.bus.events import (
    ContextCompactedEvent,
    CoreStartedEvent,
    Event,
    LlmModelSelectedEvent,
    LlmTokenEvent,
    LlmUsageEvent,
    PermissionDeniedEvent,
    PermissionGrantedEvent,
    PermissionRequestedEvent,
    RunFinishedEvent,
    RunStartedEvent,
    SessionClosedEvent,
    SessionCreatedEvent,
    SessionMessageReceivedEvent,
    SessionResumedEvent,
    SessionWaitingForInputEvent,
    SkillInvokedEvent,
    StepFinishedEvent,
    StepStartedEvent,
    SubagentFinishedEvent,
    SubagentStartedEvent,
    ToolCallFailedEvent,
    ToolCallFinishedEvent,
    ToolCallStartedEvent,
)

_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(Event)


def test_core_started_event_roundtrip() -> None:
    evt = CoreStartedEvent(listen_addr="127.0.0.1:7438", version="0.1.0")
    evt2 = CoreStartedEvent.model_validate_json(evt.model_dump_json())
    assert evt2.listen_addr == "127.0.0.1:7438"
    assert evt2.version == "0.1.0"
    assert evt2.type == "core.started"


def test_core_started_event_default_type() -> None:
    evt = CoreStartedEvent(listen_addr="127.0.0.1:7438", version="0.1.0")
    assert evt.type == "core.started"


def test_core_started_event_missing_field_raises() -> None:
    with pytest.raises(ValidationError):
        CoreStartedEvent.model_validate({"listen_addr": "127.0.0.1:7438"})


def test_event_union_dispatches_by_type() -> None:
    evt = TypeAdapter(Event).validate_python(
        {"type": "core.started", "listen_addr": "127.0.0.1:7438", "version": "0.1.0"}
    )
    assert isinstance(evt, CoreStartedEvent)
    assert evt.version == "0.1.0"


def test_event_union_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(Event).validate_python({"type": "core.stopped"})


def test_run_started_event_roundtrip() -> None:
    evt = RunStartedEvent(run_id="r1", goal="总结 README")
    evt2 = RunStartedEvent.model_validate_json(evt.model_dump_json())
    assert evt2.type == "run.started"
    assert evt2.run_id == "r1"
    assert evt2.goal == "总结 README"
    assert evt2.ts == evt.ts


def test_ts_defaults_to_utc_now() -> None:
    before = datetime.now(UTC)
    evt = RunStartedEvent(run_id="r1", goal="g")
    after = datetime.now(UTC)
    assert evt.ts.tzinfo is not None
    assert before <= evt.ts <= after


def test_run_finished_event_defaults() -> None:
    evt = RunFinishedEvent(run_id="r1", status="success", steps=3)
    assert evt.type == "run.finished"
    assert evt.reason is None


def test_run_finished_event_with_reason_roundtrip() -> None:
    evt = RunFinishedEvent(run_id="r1", status="failed", reason="llm_error", steps=2)
    evt2 = RunFinishedEvent.model_validate_json(evt.model_dump_json())
    assert evt2.status == "failed"
    assert evt2.reason == "llm_error"
    assert evt2.steps == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "running"),
        ("status", "done"),
        ("reason", "boom"),
        ("reason", "internal"),  # 只接受完整的 "internal_error"
    ],
)
def test_run_finished_event_rejects_invalid_values(field: str, value: str) -> None:
    data: dict[str, Any] = {"run_id": "r1", "status": "failed", "steps": 1, field: value}
    with pytest.raises(ValidationError):
        RunFinishedEvent.model_validate(data)


def test_run_finished_event_accepts_internal_error_reason() -> None:
    evt = RunFinishedEvent(run_id="r1", status="failed", reason="internal_error", steps=0)
    evt2 = RunFinishedEvent.model_validate_json(evt.model_dump_json())
    assert evt2.reason == "internal_error"
    assert evt2.steps == 0


def test_tool_call_failed_event_rejects_invalid_error_type() -> None:
    data = {
        "run_id": "r1",
        "tool_use_id": "t1",
        "tool_name": "read_file",
        "error_type": "boom",
        "error_message": "x",
        "elapsed_ms": 1,
    }
    with pytest.raises(ValidationError):
        ToolCallFailedEvent.model_validate(data)


_TOOL = {"run_id": "r1", "tool_use_id": "t1", "tool_name": "read_file"}
_FAILED_TOOL = {**_TOOL, "error_type": "timeout", "error_message": "x", "elapsed_ms": 1}


# output 是可选字段：不带时默认为空串，老事件照样能校验
def test_tool_call_finished_event_output_defaults_to_empty() -> None:
    evt = ToolCallFinishedEvent(**_TOOL, elapsed_ms=3)
    assert evt.output == ""


def test_tool_call_finished_event_round_trips_output() -> None:
    evt = ToolCallFinishedEvent(**_TOOL, elapsed_ms=3, output="hello\n")
    evt2 = ToolCallFinishedEvent.model_validate_json(evt.model_dump_json())
    assert evt2.output == "hello\n"


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"type": "run.started", "run_id": "r1", "goal": "g"}, RunStartedEvent),
        (
            {"type": "run.finished", "run_id": "r1", "status": "success", "steps": 1},
            RunFinishedEvent,
        ),
        ({"type": "step.started", "run_id": "r1", "step": 1}, StepStartedEvent),
        ({"type": "step.finished", "run_id": "r1", "step": 1}, StepFinishedEvent),
        (
            {"type": "tool.call_started", **_TOOL, "params": {"path": "a.txt"}},
            ToolCallStartedEvent,
        ),
        ({"type": "tool.call_finished", **_TOOL, "elapsed_ms": 3}, ToolCallFinishedEvent),
        ({"type": "tool.call_failed", **_FAILED_TOOL}, ToolCallFailedEvent),
        (
            {"type": "llm.model_selected", "run_id": "r1", "model": "deepseek-flash"},
            LlmModelSelectedEvent,
        ),
        ({"type": "llm.token", "run_id": "r1", "token": "hi"}, LlmTokenEvent),
        (
            {
                "type": "llm.usage",
                "run_id": "r1",
                "input_tokens": 1,
                "output_tokens": 2,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
            LlmUsageEvent,
        ),
        ({"type": "session.created", "session_id": "s1", "mode": "chat"}, SessionCreatedEvent),
        (
            {"type": "session.message_received", "session_id": "s1", "content": "hi"},
            SessionMessageReceivedEvent,
        ),
        ({"type": "session.resumed", "session_id": "s1"}, SessionResumedEvent),
        (
            {"type": "session.waiting_for_input", "session_id": "s1", "last_run_id": "r1"},
            SessionWaitingForInputEvent,
        ),
        ({"type": "session.closed", "session_id": "s1"}, SessionClosedEvent),
        (
            {
                "type": "context.compacted",
                "session_id": "s1",
                "run_id": "r1",
                "original_tokens": 1000,
                "summary_tokens": 100,
                "trigger": "auto",
            },
            ContextCompactedEvent,
        ),
        (
            {
                "type": "permission.requested",
                "run_id": "r1",
                "tool_use_id": "t1",
                "tool_name": "bash",
                "params": {"command": "echo hi"},
                "param_preview": "command='echo hi'",
                "session_id": "s1",
            },
            PermissionRequestedEvent,
        ),
        (
            {
                "type": "permission.granted",
                "run_id": "r1",
                "tool_use_id": "t1",
                "decision": "allow_once",
            },
            PermissionGrantedEvent,
        ),
        (
            {
                "type": "permission.denied",
                "run_id": "r1",
                "tool_use_id": "t1",
                "decision": "timeout",
            },
            PermissionDeniedEvent,
        ),
        (
            {
                "type": "subagent.started",
                "run_id": "c1",
                "parent_run_id": "r1",
                "description": "plan the work",
            },
            SubagentStartedEvent,
        ),
        (
            {
                "type": "subagent.finished",
                "run_id": "c1",
                "parent_run_id": "r1",
                "status": "success",
            },
            SubagentFinishedEvent,
        ),
        (
            {"type": "skill.invoked", "skill_name": "review", "arguments": "src/"},
            SkillInvokedEvent,
        ),
    ],
)
def test_event_union_dispatches_new_types(
    payload: dict[str, Any], expected: type[BaseModel]
) -> None:
    evt = _EVENT_ADAPTER.validate_python(payload)
    assert isinstance(evt, expected)
    assert isinstance(_EVENT_ADAPTER.validate_json(_EVENT_ADAPTER.dump_json(evt)), expected)


# context.compacted 的 token 数、trigger 与时间戳完整往返
def test_context_compacted_event_roundtrip() -> None:
    evt = ContextCompactedEvent(
        session_id="s1",
        run_id="r1",
        original_tokens=1000,
        summary_tokens=100,
        trigger="manual",
    )
    evt2 = ContextCompactedEvent.model_validate_json(evt.model_dump_json())
    assert evt2 == evt
    assert evt2.trigger == "manual"
    assert evt2.ts.tzinfo is not None


# 非会话 run / 手动压缩可以不带 session_id / run_id
def test_context_compacted_optional_ids_default_to_empty() -> None:
    evt = ContextCompactedEvent(
        original_tokens=10, summary_tokens=2, trigger="auto"
    )
    assert evt.session_id == ""
    assert evt.run_id == ""


def test_context_compacted_rejects_invalid_trigger() -> None:
    with pytest.raises(ValidationError):
        ContextCompactedEvent(
            original_tokens=10, summary_tokens=2, trigger="sometimes"
        )


# 审批请求事件保留完整参数，ts 是 datetime 并随 JSON 往返
def test_permission_requested_event_roundtrip() -> None:
    evt = PermissionRequestedEvent(
        run_id="r1",
        tool_use_id="t1",
        tool_name="bash",
        params={"command": "echo hi"},
        param_preview="command='echo hi'",
        session_id="s1",
    )
    evt2 = PermissionRequestedEvent.model_validate_json(evt.model_dump_json())
    assert evt2.type == "permission.requested"
    assert evt2.params == {"command": "echo hi"}
    assert evt2.param_preview == "command='echo hi'"
    assert evt2.session_id == "s1"
    assert evt2.ts == evt.ts


# granted / denied 的 decision 原样往返
def test_permission_decision_events_roundtrip() -> None:
    granted = PermissionGrantedEvent(run_id="r1", tool_use_id="t1", decision="allow_once")
    denied = PermissionDeniedEvent(run_id="r1", tool_use_id="t1", decision="timeout")
    assert PermissionGrantedEvent.model_validate_json(granted.model_dump_json()) == granted
    assert PermissionDeniedEvent.model_validate_json(denied.model_dump_json()) == denied


# 缺少必填字段时拒绝
def test_permission_granted_event_requires_decision() -> None:
    with pytest.raises(ValidationError):
        PermissionGrantedEvent.model_validate({"run_id": "r1", "tool_use_id": "t1"})


# 子 Agent 的 session_id / subagent_type 可省略，往返后保持一致
def test_subagent_started_event_defaults_and_roundtrip() -> None:
    evt = SubagentStartedEvent(run_id="c1", parent_run_id="r1", description="plan")
    assert evt.session_id == ""
    assert evt.subagent_type == ""
    evt2 = SubagentStartedEvent.model_validate_json(evt.model_dump_json())
    assert evt2 == evt
    assert evt2.ts.tzinfo is not None


# 完成事件的 reason / elapsed_ms 可选，失败原因原样往返
def test_subagent_finished_event_roundtrip() -> None:
    evt = SubagentFinishedEvent(
        run_id="c1",
        parent_run_id="r1",
        status="failed",
        reason="exceeded_max_steps",
        elapsed_ms=1234,
    )
    evt2 = SubagentFinishedEvent.model_validate_json(evt.model_dump_json())
    assert evt2 == evt
    assert evt2.reason == "exceeded_max_steps"
    assert evt2.elapsed_ms == 1234


def test_subagent_finished_event_defaults() -> None:
    evt = SubagentFinishedEvent(run_id="c1", parent_run_id="r1", status="success")
    assert evt.reason is None
    assert evt.elapsed_ms == 0


def test_subagent_finished_rejects_invalid_status() -> None:
    with pytest.raises(ValidationError):
        SubagentFinishedEvent.model_validate(
            {"run_id": "c1", "parent_run_id": "r1", "status": "running"}
        )


# skill.invoked 的 session_id / run_id 可省略，参数原样往返
def test_skill_invoked_event_defaults_and_roundtrip() -> None:
    evt = SkillInvokedEvent(skill_name="review", arguments="src/")
    assert evt.session_id == ""
    assert evt.run_id == ""
    evt2 = SkillInvokedEvent.model_validate_json(evt.model_dump_json())
    assert evt2 == evt
    assert evt2.arguments == "src/"

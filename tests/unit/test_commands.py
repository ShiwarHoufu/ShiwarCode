from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from shiwarcode.core.bus.commands import (
    AgentRunCommand,
    AgentRunResult,
    Command,
    EventSubscribeCommand,
    EventSubscribeResult,
    PermissionRespondCommand,
    PermissionRespondResult,
    PingCommand,
    PongResult,
    SessionCloseCommand,
    SessionCloseResult,
    SessionCompactCommand,
    SessionCompactResult,
    SessionCreateCommand,
    SessionCreateResult,
    SessionGetHistoryCommand,
    SessionGetHistoryResult,
    SessionSendMessageCommand,
    SessionSendMessageResult,
    SkillInfo,
    SkillListCommand,
    SkillListResult,
)


def test_ping_command_roundtrip() -> None:
    cmd = PingCommand(client="cli/0.1.0")
    cmd2 = PingCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.client == "cli/0.1.0"
    assert cmd2.type == "core.ping"


def test_ping_command_default_type() -> None:
    cmd = PingCommand(client="x")
    assert cmd.type == "core.ping"


def test_ping_command_missing_client_raises() -> None:
    with pytest.raises(ValidationError):
        PingCommand.model_validate({})


def test_ping_command_wrong_type_raises() -> None:
    with pytest.raises(ValidationError):
        PingCommand.model_validate({"type": "core.pong", "client": "x"})


def test_command_union_dispatches_by_type() -> None:
    cmd = TypeAdapter(Command).validate_python({"type": "core.ping", "client": "cli/0.1.0"})
    assert isinstance(cmd, PingCommand)
    assert cmd.client == "cli/0.1.0"


def test_command_union_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(Command).validate_python({"type": "core.nope", "client": "x"})


def test_pong_result_roundtrip() -> None:
    pong = PongResult(
        server_version="0.1.0",
        uptime_ms=42,
        received_at=datetime(2026, 5, 11, tzinfo=UTC),
    )
    raw = pong.model_dump_json()
    assert '"received_at":"2026-05-11T00:00:00Z"' in raw
    pong2 = PongResult.model_validate_json(raw)
    assert pong2.server_version == "0.1.0"
    assert pong2.uptime_ms == 42
    assert pong2.received_at == pong.received_at


def test_pong_result_rejects_bad_timestamp() -> None:
    with pytest.raises(ValidationError):
        PongResult.model_validate(
            {"server_version": "0.1.0", "uptime_ms": 42, "received_at": "not-a-time"}
        )


def test_agent_run_command_roundtrip() -> None:
    cmd = AgentRunCommand(goal="总结 README")
    cmd2 = AgentRunCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.type == "agent.run"
    assert cmd2.goal == "总结 README"
    assert cmd2.workspace_root is None


def test_workspace_root_round_trips_through_commands() -> None:
    root = r"D:\work\projA"
    for cmd in (
        AgentRunCommand(goal="g", workspace_root=root),
        SessionCreateCommand(workspace_root=root),
        SkillListCommand(workspace_root=root),
    ):
        assert cmd.model_dump()["workspace_root"] == root
        assert type(cmd).model_validate_json(cmd.model_dump_json()).workspace_root == root


def test_agent_run_command_rejects_empty_goal() -> None:
    with pytest.raises(ValidationError):
        AgentRunCommand(goal="")


def test_agent_run_result_roundtrip() -> None:
    result = AgentRunResult(run_id="20261207-101500-a1b2c3")
    result2 = AgentRunResult.model_validate_json(result.model_dump_json())
    assert result2.run_id == "20261207-101500-a1b2c3"


def test_event_subscribe_command_defaults() -> None:
    cmd = EventSubscribeCommand(topics=["run.*"])
    assert cmd.type == "event.subscribe"
    assert cmd.replay_from_run is None


def test_event_subscribe_command_roundtrip() -> None:
    cmd = EventSubscribeCommand(topics=["run.*", "llm.*"], replay_from_run="r1")
    cmd2 = EventSubscribeCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.topics == ["run.*", "llm.*"]
    assert cmd2.replay_from_run == "r1"


def test_event_subscribe_command_rejects_empty_topics() -> None:
    with pytest.raises(ValidationError):
        EventSubscribeCommand(topics=[])


def test_event_subscribe_result_defaults() -> None:
    result = EventSubscribeResult(subscription_id="sub-abc123")
    assert result.replayed_count == 0
    assert EventSubscribeResult.model_validate_json(result.model_dump_json()) == result


def test_session_create_command_defaults() -> None:
    cmd = SessionCreateCommand()
    assert cmd.type == "session.create"
    assert cmd.mode == "chat"
    assert cmd.title == ""
    assert cmd.workspace_root is None


def test_session_create_command_roundtrip() -> None:
    cmd = SessionCreateCommand(mode="one_shot", title="demo")
    cmd2 = SessionCreateCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.mode == "one_shot"
    assert cmd2.title == "demo"


def test_session_create_command_rejects_invalid_mode() -> None:
    with pytest.raises(ValidationError):
        SessionCreateCommand(mode="thread")  # type: ignore[arg-type]


def test_session_create_result_roundtrip() -> None:
    result = SessionCreateResult(session_id="sess-1", status="active")
    assert SessionCreateResult.model_validate_json(result.model_dump_json()) == result


def test_session_send_message_command_roundtrip() -> None:
    cmd = SessionSendMessageCommand(session_id="sess-1", content="hello")
    cmd2 = SessionSendMessageCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.session_id == "sess-1"
    assert cmd2.content == "hello"
    assert SessionSendMessageResult(run_id="r1").run_id == "r1"


def test_session_send_message_rejects_empty_content() -> None:
    with pytest.raises(ValidationError):
        SessionSendMessageCommand(session_id="sess-1", content="")


def test_session_get_history_roundtrip() -> None:
    cmd = SessionGetHistoryCommand(session_id="sess-1")
    assert SessionGetHistoryCommand.model_validate_json(cmd.model_dump_json()) == cmd

    result = SessionGetHistoryResult(
        messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    )
    assert SessionGetHistoryResult.model_validate_json(result.model_dump_json()) == result


def test_session_close_models() -> None:
    cmd = SessionCloseCommand(session_id="sess-1")
    assert SessionCloseCommand.model_validate_json(cmd.model_dump_json()) == cmd

    result = SessionCloseResult(status="closed")
    assert SessionCloseResult.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError):
        SessionCloseResult(status="done")  # type: ignore[arg-type]


def test_session_compact_command_defaults() -> None:
    cmd = SessionCompactCommand(session_id="sess-1")
    assert cmd.type == "session.compact"
    assert cmd.focus == ""


def test_session_compact_command_roundtrip() -> None:
    cmd = SessionCompactCommand(session_id="sess-1", focus="timeline")
    cmd2 = SessionCompactCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.session_id == "sess-1"
    assert cmd2.focus == "timeline"


def test_session_compact_command_requires_session_id() -> None:
    with pytest.raises(ValidationError):
        SessionCompactCommand.model_validate({})


def test_session_compact_result_roundtrip() -> None:
    result = SessionCompactResult(summary_tokens=10, saved_tokens=90)
    assert SessionCompactResult.model_validate_json(result.model_dump_json()) == result


def test_permission_respond_command_roundtrip() -> None:
    cmd = PermissionRespondCommand(tool_use_id="t1", decision="always_allow")
    cmd2 = PermissionRespondCommand.model_validate_json(cmd.model_dump_json())
    assert cmd2.type == "permission.respond"
    assert cmd2.tool_use_id == "t1"
    assert cmd2.decision == "always_allow"

    result = PermissionRespondResult()
    assert result.ok is True
    assert PermissionRespondResult.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    "decision", ["allow_once", "always_allow", "deny_once", "always_deny"]
)
def test_permission_respond_accepts_all_decisions(decision: str) -> None:
    cmd = PermissionRespondCommand.model_validate(
        {"tool_use_id": "t1", "decision": decision}
    )
    assert cmd.decision == decision


def test_permission_respond_rejects_invalid_decision() -> None:
    with pytest.raises(ValidationError):
        PermissionRespondCommand.model_validate(
            {"tool_use_id": "t1", "decision": "maybe"}
        )


def test_skill_list_command_defaults() -> None:
    cmd = SkillListCommand()
    assert cmd.type == "skill.list"
    assert cmd.workspace_root is None
    assert SkillListCommand.model_validate_json(cmd.model_dump_json()) == cmd


def test_skill_list_result_roundtrip() -> None:
    result = SkillListResult(
        skills=[
            SkillInfo(
                name="review",
                description="审查代码",
                allowed_tools=["read_file", "bash"],
                source="project",
            )
        ]
    )
    result2 = SkillListResult.model_validate_json(result.model_dump_json())
    assert result2 == result
    assert result2.skills[0].allowed_tools == ["read_file", "bash"]
    assert result2.skills[0].source == "project"


def test_skill_info_defaults() -> None:
    info = SkillInfo(name="plain", description="")
    assert info.allowed_tools == []
    assert info.source == "builtin"


def test_skill_info_rejects_invalid_source() -> None:
    with pytest.raises(ValidationError):
        SkillInfo.model_validate({"name": "x", "description": "", "source": "user"})


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"type": "agent.run", "goal": "g"}, AgentRunCommand),
        ({"type": "event.subscribe", "topics": ["run.*"]}, EventSubscribeCommand),
        ({"type": "session.create", "mode": "chat"}, SessionCreateCommand),
        (
            {"type": "session.send_message", "session_id": "s1", "content": "hi"},
            SessionSendMessageCommand,
        ),
        ({"type": "session.get_history", "session_id": "s1"}, SessionGetHistoryCommand),
        ({"type": "session.close", "session_id": "s1"}, SessionCloseCommand),
        (
            {"type": "session.compact", "session_id": "s1", "focus": "goals"},
            SessionCompactCommand,
        ),
        (
            {"type": "permission.respond", "tool_use_id": "t1", "decision": "deny_once"},
            PermissionRespondCommand,
        ),
        ({"type": "skill.list"}, SkillListCommand),
    ],
)
def test_command_union_dispatches_new_types(
    payload: dict[str, Any], expected: type[BaseModel]
) -> None:
    cmd = TypeAdapter(Command).validate_python(payload)
    assert isinstance(cmd, expected)

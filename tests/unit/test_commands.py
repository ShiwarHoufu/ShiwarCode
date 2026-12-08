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
    PingCommand,
    PongResult,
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


@pytest.mark.parametrize(
    "payload,expected",
    [
        ({"type": "agent.run", "goal": "g"}, AgentRunCommand),
        ({"type": "event.subscribe", "topics": ["run.*"]}, EventSubscribeCommand),
    ],
)
def test_command_union_dispatches_new_types(
    payload: dict[str, Any], expected: type[BaseModel]
) -> None:
    cmd = TypeAdapter(Command).validate_python(payload)
    assert isinstance(cmd, expected)

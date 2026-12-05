from datetime import UTC, datetime

import pytest
from pydantic import TypeAdapter, ValidationError

from shiwarcode.core.bus.commands import Command, PingCommand, PongResult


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

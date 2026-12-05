import pytest
from pydantic import TypeAdapter, ValidationError

from shiwarcode.core.bus.events import CoreStartedEvent, Event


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

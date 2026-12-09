import json

import pytest
from pydantic import ValidationError

from shiwarcode.core.bus.envelope import (
    CONFIG_ERROR,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    RUN_IN_PROGRESS,
    SESSION_BUSY,
    SESSION_CLOSED,
    SESSION_NOT_FOUND,
    EventPushEnvelope,
    JsonRpcError,
    JsonRpcRequest,
    JsonRpcSuccess,
    RpcError,
    make_error,
)


def test_request_roundtrip() -> None:
    req = JsonRpcRequest(id="1", method="core.ping", params={"client": "test"})
    req2 = JsonRpcRequest.model_validate_json(req.model_dump_json())
    assert req2.id == "1"
    assert req2.method == "core.ping"
    assert req2.params == {"client": "test"}


def test_request_default_params() -> None:
    req = JsonRpcRequest(id="1", method="x")
    assert req.params == {}


def test_request_missing_id_raises() -> None:
    with pytest.raises(ValidationError):
        JsonRpcRequest.model_validate({"jsonrpc": "2.0", "method": "x"})


def test_request_wrong_version_raises() -> None:
    with pytest.raises(ValidationError):
        JsonRpcRequest.model_validate({"jsonrpc": "1.0", "id": "1", "method": "x"})


def test_success_roundtrip() -> None:
    resp = JsonRpcSuccess(id="1", result={"key": "value"})
    resp2 = JsonRpcSuccess.model_validate_json(resp.model_dump_json())
    assert resp2.id == "1"
    assert resp2.result == {"key": "value"}


def test_error_roundtrip_keeps_data() -> None:
    err = make_error("1", INVALID_PARAMS, "Invalid params", {"field": "port"})
    err2 = JsonRpcError.model_validate_json(err.model_dump_json())
    assert err2.error.code == INVALID_PARAMS
    assert err2.error.message == "Invalid params"
    assert err2.error.data == {"field": "port"}


def test_make_error_sets_code() -> None:
    err = make_error("1", PARSE_ERROR, "Parse error")
    assert err.error.code == PARSE_ERROR
    assert err.id == "1"
    assert err.error.data is None


def test_make_error_null_id() -> None:
    err = make_error(None, PARSE_ERROR, "bad json")
    assert err.id is None


def test_error_codes_match_jsonrpc_spec() -> None:
    assert (PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR) == (
        -32700,
        -32600,
        -32601,
        -32602,
        -32603,
    )


def test_event_push_envelope_roundtrip() -> None:
    push = EventPushEnvelope(event={"type": "step.started", "run_id": "r1", "step": 1})
    push2 = EventPushEnvelope.model_validate_json(push.model_dump_json())
    assert push2.kind == "event"
    assert push2.event == {"type": "step.started", "run_id": "r1", "step": 1}


def test_event_push_envelope_has_no_jsonrpc_field() -> None:
    # 客户端靠有没有 jsonrpc 字段区分 RPC 响应和事件推送
    raw = json.loads(EventPushEnvelope(event={"type": "llm.token"}).model_dump_json())
    assert "jsonrpc" not in raw


def test_event_push_envelope_rejects_other_kind() -> None:
    with pytest.raises(ValidationError):
        EventPushEnvelope.model_validate({"kind": "command", "event": {}})


def test_event_push_envelope_missing_event_raises() -> None:
    with pytest.raises(ValidationError):
        EventPushEnvelope.model_validate({"kind": "event"})


def test_application_error_codes_are_in_reserved_range() -> None:
    # JSON-RPC 把 -32000 ~ -32099 留给服务端自行定义
    codes = (RUN_IN_PROGRESS, CONFIG_ERROR, SESSION_NOT_FOUND, SESSION_CLOSED, SESSION_BUSY)
    assert codes == (-32001, -32002, -32010, -32011, -32012)
    assert all(-32099 <= code <= -32000 for code in codes)


def test_rpc_error_carries_code_and_message() -> None:
    err = RpcError(RUN_IN_PROGRESS, "a run is already in progress")
    assert err.code == RUN_IN_PROGRESS
    assert err.message == "a run is already in progress"
    assert str(err) == f"[{RUN_IN_PROGRESS}] a run is already in progress"


def test_rpc_error_is_an_exception() -> None:
    with pytest.raises(RpcError) as excinfo:
        raise RpcError(CONFIG_ERROR, "SHIWAR_DEEPSEEK_API_KEY is not set")
    assert excinfo.value.code == CONFIG_ERROR

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from shiwarcode.core.bus.events import RunFinishedEvent
from shiwarcode.core.config import Settings
from shiwarcode.core.transport.socket_client import SocketClient
from tests.conftest import MockProvider, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 开启 trace 的进程内 CoreApp 配置
def _config(port: int, trace_file: Path, *, include_payload: bool = True) -> Settings:
    return Settings(
        host="127.0.0.1",
        port=port,
        log_file="",
        trace_enabled=True,
        trace_file=str(trace_file),
        trace_include_llm_payload=include_payload,
        deepseek_api_key=SecretStr("test-key"),
    )


# 读 trace 文件
def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# 订阅事件、跑一次 run、等 run.finished
async def _run_once(host: str, port: int) -> str:
    client = SocketClient(host, port)
    await client.connect()
    finished = asyncio.Event()

    async def on_event(event: Any) -> None:
        if isinstance(event, RunFinishedEvent):
            finished.set()

    client.on_event(on_event)
    loop_task = asyncio.create_task(client.run_event_loop())
    try:
        await client.send_command(
            "event.subscribe", {"type": "event.subscribe", "topics": ["run.*"]}
        )
        result = await client.send_command("agent.run", {"type": "agent.run", "goal": "hello"})
        run_id = str(result["run_id"])
        await asyncio.wait_for(finished.wait(), timeout=10.0)
    finally:
        loop_task.cancel()
        await asyncio.gather(loop_task, return_exceptions=True)
        await client.close()
    return run_id


# 一次完整的 run：四层记录按顺序串起来，都能用 run_id 过滤出来
async def test_trace_covers_every_layer(free_port: int, tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    async with running_core_app(
        MockProvider([end_turn()]), port=free_port, config=_config(free_port, trace_file)
    ) as (_app, host, port):
        run_id = await _run_once(host, port)

    records = _records(trace_file)
    kinds = [r["kind"] for r in records]

    # 客户端命令 / 响应 / 内部事件 / LLM 请求响应 / 推送，一样不少
    for expected in ("command", "response", "event", "api_call", "api_response", "push"):
        assert expected in kinds, f"missing {expected} in {kinds}"

    # 客户端先 subscribe 再 agent.run，两条命令都记下来了
    commands = [r for r in records if r["kind"] == "command"]
    assert [c["data"]["method"] for c in commands] == ["event.subscribe", "agent.run"]
    assert all(c["direction"] == "CLIENT→CORE" for c in commands)

    # LLM 的两条记录用 run_id / step 定位，payload 里有完整的 messages
    llm = [r for r in records if r["layer"] == "llm"]
    assert [(r["kind"], r["run_id"], r["step"]) for r in llm] == [
        ("api_call", run_id, 1),
        ("api_response", run_id, 1),
    ]
    assert llm[0]["data"]["messages"] == [{"role": "user", "content": "hello"}]
    assert llm[1]["data"]["stop_reason"] == "end_turn"

    # 每条事件和推送都带 run_id，可以按 run_id 串出整条时间线
    timeline = [r for r in records if r["run_id"] == run_id]
    assert {"api_call", "api_response", "event", "push"} <= {r["kind"] for r in timeline}
    event_types = [
        r["data"]["type"] for r in timeline if r["kind"] == "event"
    ]
    assert event_types[0] == "run.started"
    assert event_types[-1] == "run.finished"

    # 时间顺序：请求先于响应，run.started 先于 run.finished
    assert [r["kind"] for r in records].index("command") < [r["kind"] for r in records].index(
        "response"
    )
    assert event_types.index("run.started") < event_types.index("run.finished")


# include_llm_payload=False：LLM 层只留摘要，prompt 内容不落盘
async def test_trace_without_llm_payload(free_port: int, tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    config = _config(free_port, trace_file, include_payload=False)
    async with running_core_app(
        MockProvider([end_turn("secret answer")]), port=free_port, config=config
    ) as (_app, host, port):
        await _run_once(host, port)

    llm = [r for r in _records(trace_file) if r["layer"] == "llm"]
    call_data = llm[0]["data"]
    assert call_data["message_count"] == 1
    # 八个内置工具 + spawn_agent / agent_result + one_shot 会话的 note_save
    assert call_data["tool_count"] == 11
    assert call_data["system_chars"] > 0  # 只记长度，不记 system prompt 原文
    assert "system" not in call_data
    assert "secret answer" not in trace_file.read_text(encoding="utf-8")


# trace 关掉时不创建文件
async def test_trace_disabled_writes_nothing(free_port: int, tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    config = Settings(
        host="127.0.0.1",
        port=free_port,
        log_file="",
        trace_enabled=False,
        trace_file=str(trace_file),
        deepseek_api_key=SecretStr("test-key"),
    )
    async with running_core_app(
        MockProvider([end_turn()]), port=free_port, config=config
    ) as (_app, host, port):
        await _run_once(host, port)

    assert not trace_file.exists()

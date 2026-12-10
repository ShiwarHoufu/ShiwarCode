import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.events import RunFinishedEvent
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock
from tests.conftest import MockProvider, auto_approve, end_turn, running_core_app

pytestmark = pytest.mark.usefixtures("isolated_env")


# 订阅 app 内部总线并收集事件，run.finished 到达时置位 finished
class _Collector:
    def __init__(self) -> None:
        self.events: list[BaseModel] = []
        self.finished = asyncio.Event()

    async def handle(self, event: BaseModel) -> None:
        # 会话事件（session.*）也走这条总线，但这个文件只关心 run 生命周期
        if event.model_dump()["type"].startswith("session."):
            return
        self.events.append(event)
        if isinstance(event, RunFinishedEvent):
            self.finished.set()

    def types(self) -> list[str]:
        return [str(e.model_dump()["type"]) for e in self.events]


# 向 app 发一条 JSON-RPC 请求，返回解析后的响应
async def _call(host: str, port: int, method: str, params: dict[str, Any]) -> dict[str, Any]:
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


# 读出 runs/<run_id>/events.jsonl 里每一行的 type
def _logged_types(tmp_path: Path, run_id: str) -> list[str]:
    lines = (tmp_path / "runs" / run_id / "events.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["type"] for line in lines if line]


# 模型请求调用一次工具
def _tool_use(uid: str, name: str, params: dict[str, Any]) -> LlmResponse:
    return LlmResponse(
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": uid, "name": name, "input": params}],
        tool_calls=[ToolCallBlock(id=uid, name=name, input=params)],
    )


# 工具链端到端：write_file → list_dir → bash 依次执行，文件真的落盘，事件完整
# 走的是真实链路：agent.run 命令 → CoreApp → AgentRunner → AgentLoop → invoke_tool → 真实工具
async def test_tool_chain_runs_for_real(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider(
        [
            _tool_use("t1", "write_file", {"path": "out/hello.txt", "content": "hello"}),
            _tool_use("t2", "list_dir", {"path": "out"}),
            # echo 在 cmd.exe 和 sh 下都能用，不需要引号
            _tool_use("t3", "bash", {"command": "echo ok"}),
            end_turn("all done"),
        ]
    )
    async with running_core_app(provider, port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)
        # write_file / bash 默认需要审批；测试里没有 UI，直接在总线上回答
        auto_approve(app)

        resp = await _call(host, port, "agent.run", {"type": "agent.run", "goal": "chain"})
        assert "error" not in resp, resp
        run_id = resp["result"]["run_id"]
        await asyncio.wait_for(collector.finished.wait(), timeout=15.0)

    # 工具真的在 workspace（isolated_env 把 cwd 切到了 tmp_path）里干活
    assert (tmp_path / "out" / "hello.txt").read_text(encoding="utf-8") == "hello"

    assert collector.types() == [
        "run.started",
        "step.started",
        "tool.call_started",
        "permission.requested",
        "permission.granted",
        "tool.call_finished",
        "step.finished",
        "step.started",
        "tool.call_started",
        "tool.call_finished",
        "step.finished",
        "step.started",
        "tool.call_started",
        "permission.requested",
        "permission.granted",
        "tool.call_finished",
        "step.finished",
        "step.started",
        "step.finished",
        "run.finished",
    ]
    outputs = {
        e.model_dump()["tool_name"]: e.model_dump()["output"]
        for e in collector.events
        if e.model_dump()["type"] == "tool.call_finished"
    }
    assert outputs["write_file"] == "wrote 5 bytes to out/hello.txt"
    assert outputs["list_dir"] == "out/\n└── hello.txt"
    assert outputs["bash"].strip() == "ok"

    finished = collector.events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.status == "success"
    assert finished.steps == 4
    # events.jsonl 和总线上的事件完全一致
    assert _logged_types(tmp_path, run_id) == collector.types()


# 任务图端到端：模型用任务工具拆解工作、标记完成，tasks.json 落在 run 目录下
async def test_task_graph_runs_for_real(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider(
        [
            _tool_use("t1", "task_create", {"subject": "第一步"}),
            _tool_use("t2", "task_create", {"subject": "第二步", "blocked_by": [1]}),
            _tool_use("t3", "task_update", {"task_id": 1, "status": "completed"}),
            _tool_use("t4", "task_list", {}),
            end_turn("all done"),
        ]
    )
    async with running_core_app(provider, port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await _call(host, port, "agent.run", {"type": "agent.run", "goal": "plan"})
        assert "error" not in resp, resp
        run_id = resp["result"]["run_id"]
        await asyncio.wait_for(collector.finished.wait(), timeout=15.0)

    # 任务按 run 隔离，存在 runs/<run_id>/tasks.json
    tasks = json.loads((tmp_path / "runs" / run_id / "tasks.json").read_text(encoding="utf-8"))
    assert [(t["id"], t["subject"], t["status"], t["blocked_by"]) for t in tasks] == [
        (1, "第一步", "completed", []),
        (2, "第二步", "pending", []),  # #1 完成时自动把它从 blocked_by 里清掉了
    ]

    outputs = {
        e.model_dump()["tool_name"]: e.model_dump()["output"]
        for e in collector.events
        if e.model_dump()["type"] == "tool.call_finished"
    }
    assert outputs["task_list"] == "[x] #1: 第一步\n[ ] #2: 第二步"

    finished = collector.events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.status == "success"
    assert finished.steps == 5


# 工具返回错误结果时不会中断 run：错误作为 tool_result 喂回模型，模型下一轮正常收尾
async def test_failing_tool_does_not_stop_the_run(free_port: int, tmp_path: Path) -> None:
    provider = MockProvider(
        [
            _tool_use("t1", "read_file", {"path": "missing.txt"}),
            end_turn("gave up"),
        ]
    )
    async with running_core_app(provider, port=free_port) as (app, host, port):
        collector = _Collector()
        app._bus.subscribe(collector.handle)

        resp = await _call(host, port, "agent.run", {"type": "agent.run", "goal": "read"})
        assert "error" not in resp, resp
        await asyncio.wait_for(collector.finished.wait(), timeout=15.0)

    assert collector.types() == [
        "run.started",
        "step.started",
        "tool.call_started",
        "tool.call_failed",
        "step.finished",
        "step.started",
        "step.finished",
        "run.finished",
    ]
    finished = collector.events[-1]
    assert isinstance(finished, RunFinishedEvent)
    assert finished.status == "success"

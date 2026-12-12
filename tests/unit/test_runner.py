import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import RunStartedEvent
from shiwarcode.core.config import Settings
from shiwarcode.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from shiwarcode.core.mcp.client import McpToolDef
from shiwarcode.core.mcp.tool import McpTool
from shiwarcode.core.runner import AgentRunner
from shiwarcode.core.session.model import Session, SessionMode
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.task.manager import TaskManager

pytestmark = pytest.mark.usefixtures("isolated_env")


# 按顺序返回预设响应；exc 不为 None 时每次调用都抛它
class _MockProvider:
    def __init__(self, responses: list[LlmResponse], exc: BaseException | None = None) -> None:
        self._responses = iter(responses)
        self._exc = exc

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        if self._exc is not None:
            raise self._exc
        return next(self._responses)


# 一直阻塞到被取消为止
class _BlockingProvider:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.started.set()
        await asyncio.sleep(10)
        return LlmResponse(stop_reason="end_turn")


# 记录每次 LLM 入参、返回固定响应的假 provider
class _CapturingProvider:
    def __init__(self, response: LlmResponse) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "tool_schemas": tool_schemas,
                "system": system,
            }
        )
        return self.response


def _end_turn(text: str = "done") -> LlmResponse:
    return LlmResponse(stop_reason="end_turn", text=text, content=[{"type": "text", "text": text}])


# 构造一个最小 Session，测试里通常只关心 id / mode / status
def _session(sid: str = "sess-1", mode: SessionMode = "chat") -> Session:
    return Session(
        id=sid,
        mode=mode,
        status="active",
        title="",
        created_at="2026-12-09T10:00:00+00:00",
        updated_at="2026-12-09T10:00:00+00:00",
    )


def _read_file(path: str) -> LlmResponse:
    return LlmResponse(
        stop_reason="tool_use",
        content=[{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": path}}],
        tool_calls=[ToolCallBlock(id="t1", name="read_file", input={"path": path})],
    )


# 带高上下文占用率的工具调用，用于触发自动压缩
def _read_file_with_pct(path: str = "a.txt", pct: float = 0.9) -> LlmResponse:
    response = _read_file(path)
    response.usage = UsageStats(
        input_tokens=900, output_tokens=10, context_pct=pct
    )
    return response


def _summary(text: str) -> LlmResponse:
    return LlmResponse(stop_reason="end_turn", text=text)


# 读取 runs_dir 下唯一的一份 events.jsonl
def _events_jsonl(runs_dir: Path) -> list[dict[str, Any]]:
    files = list(runs_dir.rglob("events.jsonl"))
    assert len(files) == 1, f"expected exactly one events.jsonl, got {files}"
    return [
        json.loads(line)
        for line in files[0].read_text(encoding="utf-8").splitlines()
        if line
    ]


def _types(events: list[dict[str, Any]]) -> list[str]:
    return [e["type"] for e in events]


async def test_successful_run_writes_events(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runner = AgentRunner(Settings(), provider=_MockProvider([_end_turn()]), runs_dir=runs_dir)
    run_path = await runner.run("test goal")

    assert run_path.parent == runs_dir
    assert (run_path / "events.jsonl").is_file()

    events = _events_jsonl(runs_dir)
    assert _types(events) == ["run.started", "step.started", "step.finished", "run.finished"]
    assert events[0]["goal"] == "test goal"
    assert events[-1]["status"] == "success"
    assert events[-1]["reason"] is None
    assert events[-1]["steps"] == 1
    assert len({e["run_id"] for e in events}) == 1


async def test_llm_error_still_finishes_the_run(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    provider = _MockProvider([], exc=RuntimeError("api down"))
    await AgentRunner(Settings(), provider=provider, runs_dir=runs_dir).run("g")

    events = _events_jsonl(runs_dir)
    assert _types(events)[0] == "run.started"
    assert _types(events)[-1] == "run.finished"
    assert events[-1]["status"] == "failed"
    assert events[-1]["reason"] == "llm_error"


async def test_max_steps_comes_from_config(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    provider = _MockProvider([_read_file("a.txt")] * 5)
    runner = AgentRunner(Settings(max_steps=2), provider=provider, runs_dir=runs_dir)
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    await runner.run("g")

    events = _events_jsonl(runs_dir)
    assert events[-1]["status"] == "failed"
    assert events[-1]["reason"] == "exceeded_max_steps"
    assert events[-1]["steps"] == 2


async def test_cancelled_run_finishes_and_re_raises(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    provider = _BlockingProvider()
    runner = AgentRunner(Settings(), provider=provider, runs_dir=runs_dir)
    task = asyncio.create_task(runner.run("g"))
    await provider.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    events = _events_jsonl(runs_dir)
    assert _types(events) == ["run.started", "step.started", "step.finished", "run.finished"]
    assert events[-1]["status"] == "failed"
    assert events[-1]["reason"] == "cancelled"


async def test_tool_call_is_executed_and_recorded(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    provider = _MockProvider([_read_file("a.txt"), _end_turn("summary")])
    await AgentRunner(Settings(), provider=provider, runs_dir=runs_dir).run("g")

    events = _events_jsonl(runs_dir)
    assert "tool.call_started" in _types(events)
    assert "tool.call_finished" in _types(events)
    started = next(e for e in events if e["type"] == "tool.call_started")
    assert started["tool_name"] == "read_file"
    assert started["params"] == {"path": "a.txt"}
    assert events[-1]["status"] == "success"
    assert events[-1]["steps"] == 2


# 注册表里是八个工具，顺序固定（顺序变了会打掉模型的缓存前缀）
def test_registry_has_all_eight_tools_in_a_stable_order(tmp_path: Path) -> None:
    registry = AgentRunner(Settings())._build_registry(TaskManager(tmp_path / "tasks.json"))
    assert [schema["name"] for schema in registry.tool_schemas()] == [
        "read_file",
        "write_file",
        "list_dir",
        "bash",
        "task_create",
        "task_update",
        "task_list",
        "task_get",
    ]


async def test_extra_handlers_receive_events(tmp_path: Path) -> None:
    received: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        received.append(event)

    runner = AgentRunner(
        Settings(),
        provider=_MockProvider([_end_turn()]),
        extra_handlers=[handle],
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g")
    assert [type(e).__name__ for e in received] == [
        "RunStartedEvent",
        "StepStartedEvent",
        "StepFinishedEvent",
        "RunFinishedEvent",
    ]


async def test_missing_api_key_raises_before_the_run_starts(tmp_path: Path) -> None:
    runner = AgentRunner(Settings(), runs_dir=tmp_path / "runs")
    with pytest.raises(RuntimeError, match="SHIWAR_DEEPSEEK_API_KEY"):
        await runner.run("g")
    assert not (tmp_path / "runs").exists()


async def test_injected_bus_receives_all_events(tmp_path: Path) -> None:
    bus = EventBus()
    received: list[BaseModel] = []

    async def handle(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handle)
    runner = AgentRunner(
        Settings(),
        bus=bus,
        provider=_MockProvider([_end_turn()]),
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g")

    assert [type(e).__name__ for e in received] == [
        "RunStartedEvent",
        "StepStartedEvent",
        "StepFinishedEvent",
        "RunFinishedEvent",
    ]
    # events.jsonl 照常落盘
    assert _types(_events_jsonl(tmp_path / "runs")) == [
        "run.started",
        "step.started",
        "step.finished",
        "run.finished",
    ]


async def test_explicit_run_id_is_used(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runner = AgentRunner(Settings(), provider=_MockProvider([_end_turn()]), runs_dir=runs_dir)
    run_path = await runner.run("g", run_id="20261207-101500-abc123")

    assert run_path == runs_dir / "20261207-101500-abc123"
    assert {e["run_id"] for e in _events_jsonl(runs_dir)} == {"20261207-101500-abc123"}


async def test_run_leaves_the_injected_bus_as_it_found_it(tmp_path: Path) -> None:
    bus = EventBus()
    calls: list[str] = []

    async def permanent(event: BaseModel) -> None:
        calls.append("permanent")

    async def temporary(event: BaseModel) -> None:
        calls.append("temporary")

    bus.subscribe(permanent)
    runner = AgentRunner(
        Settings(),
        bus=bus,
        provider=_MockProvider([_end_turn()]),
        extra_handlers=[temporary],
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g")
    assert "permanent" in calls and "temporary" in calls

    calls.clear()
    await bus.publish(RunStartedEvent(run_id="r2", goal="later"))
    assert calls == ["permanent"]  # run 期间加的 writer 和 extra_handlers 都已摘掉


# 会话 run 的注册表在前八个工具之后追加 note_save，原有前缀不变
def test_session_registry_appends_note_save(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    registry = AgentRunner(Settings())._build_registry(
        TaskManager(tmp_path / "tasks.json"),
        session=_session(),
        store=store,
        run_id="run-1",
    )

    names = [schema["name"] for schema in registry.tool_schemas()]
    assert names == [
        "read_file",
        "write_file",
        "list_dir",
        "bash",
        "task_create",
        "task_update",
        "task_list",
        "task_get",
        "note_save",
    ]


# 会话 run 从 thread 预填 messages、把 notes 注入 system，结束后只回写本轮增量
async def test_session_history_and_notes_are_injected(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = _session()
    store.write_meta(session)
    store.append_message(session.id, "user", "remember python")
    store.append_note(session.id, "Python 3.12", "run-old")

    provider = _CapturingProvider(_end_turn())
    runs_dir = tmp_path / "runs"
    run_path = await AgentRunner(Settings(), provider=provider, runs_dir=runs_dir).run(
        "remember python",
        run_id="run-new",
        session=session,
        store=store,
    )

    call = provider.calls[0]
    assert call["messages"] == [{"role": "user", "content": "remember python"}]
    assert "## Session Notes" in str(call["system"])
    assert "Python 3.12" in str(call["system"])
    assert run_path == runs_dir / "run-new"
    assert store.read_messages(session.id) == [
        {"role": "user", "content": "remember python"},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]


# global / project 两层记忆文件内容进入 system prompt，且 global 在 project 之前
async def test_memory_files_are_injected_into_system_prompt(tmp_path: Path) -> None:
    global_file = tmp_path / "global.md"
    global_file.write_text("GLOBAL RULE", encoding="utf-8")
    project_file = tmp_path / "project.md"
    project_file.write_text("PROJECT RULE", encoding="utf-8")

    provider = _CapturingProvider(_end_turn())
    runner = AgentRunner(
        Settings(
            global_context_file=str(global_file),
            project_context_file=str(project_file),
        ),
        provider=provider,
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g")

    system = str(provider.calls[0]["system"])
    assert "## Global Context\nGLOBAL RULE" in system
    assert "## Project Context\nPROJECT RULE" in system
    assert system.index("GLOBAL RULE") < system.index("PROJECT RULE")


# project 默认路径相对 cwd；isolated_env 已把 cwd 切到 tmp_path
async def test_default_project_context_path_is_relative_to_cwd(tmp_path: Path) -> None:
    project_file = tmp_path / ".shiwar" / "context.md"
    project_file.parent.mkdir()
    project_file.write_text("DEFAULT PROJECT RULE", encoding="utf-8")

    provider = _CapturingProvider(_end_turn())
    runner = AgentRunner(Settings(), provider=provider, runs_dir=tmp_path / "runs")
    await runner.run("g")

    system = str(provider.calls[0]["system"])
    assert "## Project Context\nDEFAULT PROJECT RULE" in system
    # isolated_env 把 global 指到了不存在的文件，不应出现 Global 小节
    assert "## Global Context" not in system


# workspace_root 决定项目记忆从哪里读：只读 A，不读 B，也不读 cwd
async def test_workspace_root_scopes_project_context(tmp_path: Path) -> None:
    root = tmp_path / "A"
    other = tmp_path / "B"
    for base, text in ((root, "A RULE"), (other, "B RULE")):
        (base / ".shiwar").mkdir(parents=True)
        (base / ".shiwar" / "context.md").write_text(text, encoding="utf-8")

    provider = _CapturingProvider(_end_turn())
    await AgentRunner(Settings(), provider=provider, runs_dir=tmp_path / "runs").run(
        "g", workspace_root=root
    )

    system = str(provider.calls[0]["system"])
    assert "## Project Context\nA RULE" in system
    assert "B RULE" not in system


# 子 Agent 通过 RegistryOptions 原样继承父 run 的 workspace root
def test_subagent_inherits_workspace_root(tmp_path: Path) -> None:
    root = tmp_path / "A"
    root.mkdir()
    runner = AgentRunner(Settings(), provider=_MockProvider([]))
    registry = runner._build_registry(
        TaskManager(tmp_path / "tasks.json"),
        provider=_MockProvider([]),
        bus=EventBus(),
        run_id="run-1",
        root=root,
    )

    spawn_agent = registry.get("spawn_agent")
    assert spawn_agent is not None
    assert spawn_agent._options.root == root.resolve()  # type: ignore[attr-defined]


# 会话 run 里模型可以调用 note_save，笔记真的落到 notes.md
async def test_session_run_can_call_note_save(tmp_path: Path) -> None:
    class _NoteProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(
            self,
            messages: list[dict[str, Any]],
            tool_schemas: list[dict[str, Any]],
            bus: EventBus,
            run_id: str,
            *,
            step: int = 0,
            system: str | None = None,
        ) -> LlmResponse:
            self.calls += 1
            if self.calls == 1:
                params = {"content": "Use Python 3.12"}
                return LlmResponse(
                    stop_reason="tool_use",
                    content=[
                        {"type": "tool_use", "id": "n1", "name": "note_save", "input": params}
                    ],
                    tool_calls=[ToolCallBlock(id="n1", name="note_save", input=params)],
                )
            return _end_turn("noted")

    store = SessionStore(tmp_path / "sessions")
    session = _session()
    store.append_message(session.id, "user", "remember python")
    runner = AgentRunner(Settings(), provider=_NoteProvider(), runs_dir=tmp_path / "runs")

    await runner.run("remember python", run_id="run-1", session=session, store=store)

    notes = store.read_notes(session.id)
    assert "Use Python 3.12" in notes
    assert "run-1" in notes


# 自动压缩落盘后，收尾只追加压缩之后的新消息，不重复写摘要、不丢历史
async def test_auto_compaction_persists_and_only_appends_after_baseline(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = _session()
    store.write_meta(session)
    store.append_message(session.id, "user", "g")
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    provider = _MockProvider(
        [
            _read_file_with_pct("a.txt", 0.9),
            _summary("HANDOFF"),
            _end_turn("done"),
        ]
    )
    runner = AgentRunner(
        Settings(compact_auto_threshold=0.5),
        provider=provider,
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g", run_id="run-1", session=session, store=store)

    assert store.read_messages(session.id) == [
        {"role": "user", "content": "HANDOFF"},
        {
            "role": "assistant",
            "content": "Understood, I'll continue from this summary.",
        },
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]

    backups = list(store.session_dir(session.id).glob("thread_*.jsonl.bak"))
    assert len(backups) == 1
    backup_rows = [
        json.loads(line) for line in backups[0].read_text(encoding="utf-8").splitlines()
    ]
    assert [row["content"] for row in backup_rows] == ["g"]

    summaries = list(store.session_dir(session.id).glob("summary_*.md"))
    assert len(summaries) == 1
    assert summaries[0].read_text(encoding="utf-8") == "HANDOFF"

    events = _events_jsonl(tmp_path / "runs")
    assert "context.compacted" in _types(events)
    compacted = next(e for e in events if e["type"] == "context.compacted")
    assert compacted["session_id"] == session.id
    assert compacted["run_id"] == "run-1"
    assert compacted["trigger"] == "auto"


# 一次 run 内连续压缩两次：thread 只保留最后一次摘要 + 之后的新消息
async def test_two_auto_compactions_keep_only_latest_summary(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = _session()
    store.write_meta(session)
    store.append_message(session.id, "user", "g")
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    provider = _MockProvider(
        [
            _read_file_with_pct("a.txt", 0.9),
            _summary("SUMMARY-1"),
            _read_file_with_pct("a.txt", 0.9),
            _summary("SUMMARY-2"),
            _end_turn("done"),
        ]
    )
    runner = AgentRunner(
        Settings(compact_auto_threshold=0.5),
        provider=provider,
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g", run_id="run-1", session=session, store=store)

    assert store.read_messages(session.id) == [
        {"role": "user", "content": "SUMMARY-2"},
        {
            "role": "assistant",
            "content": "Understood, I'll continue from this summary.",
        },
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    assert len(list(store.session_dir(session.id).glob("thread_*.jsonl.bak"))) == 2
    assert len(list(store.session_dir(session.id).glob("summary_*.md"))) == 2
    events = _events_jsonl(tmp_path / "runs")
    assert _types(events).count("context.compacted") == 2


# 写盘失败时按"没有压缩"处理：完整历史照常回写，不出现摘要
async def test_auto_compaction_persist_failure_falls_back_to_full_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = _session()
    store.write_meta(session)
    store.append_message(session.id, "user", "g")
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store, "write_compacted", boom)

    # 压缩 LLM 调用仍会发生，只是写盘失败；之后 run 继续到下一步
    provider = _MockProvider(
        [
            _read_file_with_pct("a.txt", 0.9),
            _summary("HANDOFF"),
            _end_turn("done"),
        ]
    )
    runner = AgentRunner(
        Settings(compact_auto_threshold=0.5),
        provider=provider,
        runs_dir=tmp_path / "runs",
    )
    await runner.run("g", run_id="run-1", session=session, store=store)

    messages = store.read_messages(session.id)
    assert [m["role"] for m in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert messages[0]["content"] == "g"
    assert messages[-1]["content"] == [{"type": "text", "text": "done"}]
    assert "context.compacted" not in _types(_events_jsonl(tmp_path / "runs"))


# 会话 run 被取消时不抛错地回写增量；thread 至少保持在本轮 user 消息
async def test_cancelled_session_run_keeps_thread_consistent(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = _session()
    store.append_message(session.id, "user", "g")

    provider = _BlockingProvider()
    runner = AgentRunner(Settings(), provider=provider, runs_dir=tmp_path / "runs")
    task = asyncio.create_task(runner.run("g", run_id="run-1", session=session, store=store))
    await provider.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert store.read_messages(session.id) == [{"role": "user", "content": "g"}]


# 工具白名单只注册列出的工具，注册顺序保持稳定
def test_registry_whitelist_filters_tools(tmp_path: Path) -> None:
    registry = AgentRunner(Settings())._build_registry(
        TaskManager(tmp_path / "tasks.json"),
        tool_whitelist=["read_file", "task_list"],
    )
    names = [schema["name"] for schema in registry.tool_schemas()]
    assert names == ["read_file", "task_list"]


# 空列表与 None 等价：不限制工具
def test_empty_whitelist_means_all_tools(tmp_path: Path) -> None:
    registry = AgentRunner(Settings())._build_registry(
        TaskManager(tmp_path / "tasks.json"),
        tool_whitelist=[],
    )
    assert len(registry.tool_schemas()) == 8


# run 透传 system_prompt_override，记忆层仍然注入
async def test_system_prompt_override_replaces_base(tmp_path: Path) -> None:
    provider = _CapturingProvider(_end_turn())
    runner = AgentRunner(Settings(), provider=provider, runs_dir=tmp_path / "runs")

    await runner.run("g", system_prompt_override="SKILL ROLE")

    system = str(provider.calls[0]["system"])
    assert system.startswith("SKILL ROLE")
    assert "You are a helpful AI assistant" not in system


# run 透传工具白名单，provider 看到的 schema 只有白名单里的工具
async def test_tool_whitelist_is_applied_to_run(tmp_path: Path) -> None:
    provider = _CapturingProvider(_end_turn())
    runner = AgentRunner(Settings(), provider=provider, runs_dir=tmp_path / "runs")

    await runner.run("g", tool_whitelist=["read_file"])

    names = [schema["name"] for schema in provider.calls[0]["tool_schemas"]]
    assert names == ["read_file"]


# 父 run 调用 spawn_agent(background) 后照常结束；收尾时后台子任务必须被取消
class _SpawnBackgroundProvider:
    def __init__(self) -> None:
        self.parent_calls = 0
        self.child_started = asyncio.Event()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        if run_id != "run-1":
            self.child_started.set()
            await asyncio.sleep(60)
        self.parent_calls += 1
        if self.parent_calls == 1:
            params = {"description": "bg", "prompt": "p", "run_in_background": True}
            return LlmResponse(
                stop_reason="tool_use",
                content=[
                    {"type": "tool_use", "id": "t1", "name": "spawn_agent", "input": params}
                ],
                tool_calls=[ToolCallBlock(id="t1", name="spawn_agent", input=params)],
            )
        await self.child_started.wait()
        return LlmResponse(
            stop_reason="end_turn",
            text="parent done",
            content=[{"type": "text", "text": "parent done"}],
        )


async def test_background_subagent_is_cancelled_when_parent_run_ends(
    tmp_path: Path,
) -> None:
    provider = _SpawnBackgroundProvider()
    runner = AgentRunner(Settings(), provider=provider, runs_dir=tmp_path / "runs")

    await runner.run("g", run_id="run-1")

    entries = runner._task_registry.all()
    assert len(entries) == 1
    task, _ = entries[0]
    assert task.done()
    assert task.cancelled()


class _NoopMcpClient:
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        return "ok"


class _FakeMcpManager:
    def __init__(self, tools: list[McpTool]) -> None:
        self._tools = tools

    def get_tools(self) -> list[McpTool]:
        return list(self._tools)


# runner 把 MCP manager 发现的工具追加到每次 run 的 registry
async def test_mcp_tools_are_injected_into_run(tmp_path: Path) -> None:
    mcp_tool = McpTool(
        _NoopMcpClient(), "fake", McpToolDef(name="echo", description="", input_schema={})
    )
    provider = _CapturingProvider(_end_turn())
    runner = AgentRunner(
        Settings(),
        provider=provider,
        runs_dir=tmp_path / "runs",
        mcp_manager=_FakeMcpManager([mcp_tool]),  # type: ignore[arg-type]
    )

    await runner.run("g")

    names = [schema["name"] for schema in provider.calls[0]["tool_schemas"]]
    assert names[-1] == "fake__echo"

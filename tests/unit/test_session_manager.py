import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from shiwarcode.core.bus.envelope import (
    COMPACTION_FAILED,
    CONFIG_ERROR,
    SESSION_BUSY,
    SESSION_CLOSED,
    SESSION_NOT_FOUND,
    RpcError,
)
from shiwarcode.core.bus.event_bus import EventBus
from shiwarcode.core.bus.events import SkillInvokedEvent
from shiwarcode.core.llm.types import LlmResponse, UsageStats
from shiwarcode.core.session.manager import SessionManager
from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.skills.loader import SkillLoader


# 收集总线上发布的事件，便于断言顺序
class _Collector:
    def __init__(self) -> None:
        self.events: list[BaseModel] = []

    async def handle(self, event: BaseModel) -> None:
        self.events.append(event)

    # 返回事件 type 列表
    def types(self) -> list[str]:
        return [str(e.model_dump()["type"]) for e in self.events]


# 假 runner：把一轮 assistant 回复写回 thread，并记录拿到的参数
class _FakeRunner:
    def __init__(self, *, exc: BaseException | None = None) -> None:
        self._exc = exc
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.block = False
        self.seen: dict[str, Any] = {}

    # 模拟一轮 run：可选阻塞，结束后追加 assistant 消息
    async def run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
        system_prompt_override: str | None = None,
        tool_whitelist: list[str] | None = None,
        workspace_root: Path | None = None,
    ) -> None:
        self.seen = {
            "goal": goal,
            "run_id": run_id,
            "session": session,
            "store": store,
            "system_prompt_override": system_prompt_override,
            "tool_whitelist": tool_whitelist,
            "workspace_root": workspace_root,
        }
        self.started.set()
        if self.block:
            await self.release.wait()
        if self._exc is not None:
            raise self._exc
        assert session is not None and store is not None and run_id is not None
        store.append_messages(
            session.id,
            [{"role": "assistant", "content": [{"type": "text", "text": f"done {goal}"}]}],
            run_id,
        )


# 手动压缩用的假 provider：返回固定摘要，记录传入的 messages
class _SummaryProvider:
    def __init__(
        self,
        text: str = "SUMMARY",
        exc: BaseException | None = None,
        output_tokens: int = 20,
    ) -> None:
        self.text = text
        self.exc = exc
        self.output_tokens = output_tokens
        self.calls: list[list[dict[str, Any]]] = []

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
        self.calls.append(messages)
        if self.exc is not None:
            raise self.exc
        return LlmResponse(
            stop_reason="end_turn",
            text=self.text,
            usage=UsageStats(
                input_tokens=100, output_tokens=self.output_tokens
            ),
        )


def _manager(
    tmp_path: Path,
    runner: _FakeRunner | None = None,
    provider_factory: Any = None,
    skill_loader: SkillLoader | None = None,
) -> tuple[SessionManager, _Collector]:
    bus = EventBus()
    collector = _Collector()
    bus.subscribe(collector.handle)
    fake = runner or _FakeRunner()
    return (
        SessionManager(
            SessionStore(tmp_path),
            lambda: fake,
            bus,
            provider_factory=provider_factory,
            skill_loader=skill_loader,
        ),
        collector,
    )


# 写一个隔离的 skill 目录；global / builtin 指向不存在的路径，避免读到真实环境
def _write_skill_loader(tmp_path: Path, name: str, text: str) -> SkillLoader:
    skill_dir = tmp_path / "skills"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / f"{name}.md").write_text(text, encoding="utf-8")
    return SkillLoader(
        project_dir=skill_dir,
        global_dir=tmp_path / "no-global",
        builtin_dir=tmp_path / "no-builtin",
    )


def _rpc_code(exc_info: pytest.ExceptionInfo[RpcError]) -> int:
    return exc_info.value.code


# create 写 meta、置 active 并发布 session.created
async def test_create_writes_meta_and_event(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)

    session = await manager.create("chat", "标题")

    assert session.status == "active"
    assert session.id.startswith("sess-")
    assert manager._store.read_meta(session.id).title == "标题"
    assert collector.types() == ["session.created"]


# create 接收 workspace_root 并存进 Session 与 meta.json；不传时为 None
async def test_create_saves_workspace_root(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    root = tmp_path / "projA"

    session = await manager.create("one_shot", workspace_root=root)

    assert session.workspace_root == str(root)
    assert manager._store.read_meta(session.id).workspace_root == str(root)


async def test_create_without_workspace_root(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)

    session = await manager.create("chat")

    assert session.workspace_root is None
    assert manager._store.read_meta(session.id).workspace_root is None


# send_message 把会话绑定的 workspace_root 传给 runner；没绑定时传 None
async def test_send_message_passes_workspace_root_to_runner(tmp_path: Path) -> None:
    runner = _FakeRunner()
    manager, _ = _manager(tmp_path, runner)
    root = tmp_path / "projA"

    session = await manager.create("chat", workspace_root=root)
    await manager.send_message(session.id, "hi")

    assert runner.seen["workspace_root"] == root


async def test_send_message_without_workspace_root_passes_none(tmp_path: Path) -> None:
    runner = _FakeRunner()
    manager, _ = _manager(tmp_path, runner)
    session = await manager.create("chat")

    await manager.send_message(session.id, "hi")

    assert runner.seen["workspace_root"] is None


# 未注入 loader 时，项目 skill 按 session 的 workspace_root 查找
async def test_skill_resolution_uses_session_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cwd_skill_dir = tmp_path / ".shiwar" / "skills"
    cwd_skill_dir.mkdir(parents=True)
    (cwd_skill_dir / "review.md").write_text("CWD $ARGUMENTS", encoding="utf-8")

    root = tmp_path / "projA"
    root_skill_dir = root / ".shiwar" / "skills"
    root_skill_dir.mkdir(parents=True)
    (root_skill_dir / "review.md").write_text("ROOT $ARGUMENTS", encoding="utf-8")

    runner = _FakeRunner()
    manager, _ = _manager(tmp_path, runner)
    session = await manager.create("chat", workspace_root=root)

    await manager.send_message(session.id, "/review src/")

    assert runner.seen["system_prompt_override"] == "ROOT src/"


# chat 一轮后进入 waiting_for_input，thread 里有本轮 user 和 assistant
async def test_chat_turn_writes_thread_and_waits(tmp_path: Path) -> None:
    runner = _FakeRunner()
    manager, collector = _manager(tmp_path, runner)

    session = await manager.create("chat")
    run_id = await manager.send_message(session.id, "hello")

    meta = manager._store.read_meta(session.id)
    assert meta.status == "waiting_for_input"
    assert meta.run_ids == [run_id]
    assert meta.title == "hello"
    assert manager._store.read_messages(session.id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "done hello"}]},
    ]
    assert runner.seen["run_id"] == run_id
    assert runner.seen["session"] is session
    assert collector.types() == [
        "session.created",
        "session.message_received",
        "session.waiting_for_input",
    ]


# one_shot 单轮后自动 closed
async def test_one_shot_auto_closes(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)

    session = await manager.create("one_shot")
    await manager.send_message(session.id, "hello")

    assert manager._store.read_meta(session.id).status == "closed"
    assert collector.types()[-1] == "session.closed"


# 从 waiting 状态发第二条消息会发布 session.resumed，并把两轮都留在 thread 里
async def test_second_turn_resumes_and_keeps_history(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)
    session = await manager.create("chat")

    await manager.send_message(session.id, "first")
    await manager.send_message(session.id, "second")

    run_ids = manager._store.read_meta(session.id).run_ids
    assert len(run_ids) == 2
    assert run_ids[0] != run_ids[1]
    messages = manager._store.read_messages(session.id)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    assert collector.types().count("session.resumed") == 1
    assert collector.types()[-2:] == ["session.message_received", "session.waiting_for_input"]


# 标题只取首条消息前 40 字
async def test_title_is_truncated_to_40_chars(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")

    await manager.send_message(session.id, "x" * 60)

    assert manager._store.read_meta(session.id).title == "x" * 40


# 不存在的 session_id 在 send / close / get_history 上都返回 SESSION_NOT_FOUND
async def test_missing_session_raises_not_found(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)

    with pytest.raises(RpcError) as send_exc:
        await manager.send_message("sess-missing", "hi")
    with pytest.raises(RpcError) as close_exc:
        await manager.close("sess-missing")
    with pytest.raises(RpcError) as history_exc:
        await manager.get_history("sess-missing")
    with pytest.raises(RpcError) as compact_exc:
        await manager.compact("sess-missing")

    assert _rpc_code(send_exc) == SESSION_NOT_FOUND
    assert _rpc_code(close_exc) == SESSION_NOT_FOUND
    assert _rpc_code(history_exc) == SESSION_NOT_FOUND
    assert _rpc_code(compact_exc) == SESSION_NOT_FOUND


# 已关闭的 session 拒绝新消息；重复 close 是幂等的，只发一次 session.closed
async def test_closed_session_rejects_message_and_close_is_idempotent(tmp_path: Path) -> None:
    manager, collector = _manager(tmp_path)
    session = await manager.create("chat")
    await manager.close(session.id)
    await manager.close(session.id)

    with pytest.raises(RpcError) as exc_info:
        await manager.send_message(session.id, "again")

    assert _rpc_code(exc_info) == SESSION_CLOSED
    assert collector.types().count("session.closed") == 1


# 同一 session 的 run 还没结束：第二个消息和 close 都返回 SESSION_BUSY
async def test_busy_session_rejects_concurrent_send_and_close(tmp_path: Path) -> None:
    runner = _FakeRunner()
    runner.block = True
    manager, _ = _manager(tmp_path, runner)
    session = await manager.create("chat")

    first = asyncio.create_task(manager.send_message(session.id, "first"))
    await asyncio.wait_for(runner.started.wait(), timeout=5.0)

    with pytest.raises(RpcError) as send_exc:
        await manager.send_message(session.id, "second")
    with pytest.raises(RpcError) as close_exc:
        await manager.close(session.id)

    runner.release.set()
    assert await first == manager._store.read_meta(session.id).run_ids[0]
    assert _rpc_code(send_exc) == SESSION_BUSY
    assert _rpc_code(close_exc) == SESSION_BUSY


# runner 抛异常时仍把 session 置回 waiting 并发结尾事件，异常本身继续向上抛
async def test_runner_error_still_ends_the_turn(tmp_path: Path) -> None:
    runner = _FakeRunner(exc=RuntimeError("boom"))
    manager, collector = _manager(tmp_path, runner)
    session = await manager.create("chat")

    with pytest.raises(RuntimeError, match="boom"):
        await manager.send_message(session.id, "hello")

    assert manager._store.read_meta(session.id).status == "waiting_for_input"
    assert collector.types()[-1] == "session.waiting_for_input"


# 显式传入的 run_id 会被沿用并写进 meta
async def test_explicit_run_id_is_used(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")

    assert await manager.send_message(session.id, "hello", run_id="run-fixed") == "run-fixed"
    assert manager._store.read_meta(session.id).run_ids == ["run-fixed"]


# get_history 返回修复后的 Anthropic messages
async def test_get_history_returns_messages(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")
    await manager.send_message(session.id, "hello")

    assert await manager.get_history(session.id) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": [{"type": "text", "text": "done hello"}]},
    ]


# 手动压缩：重写 thread、返回 token 统计、发 context.compacted(manual)
async def test_compact_rewrites_thread_and_publishes_manual_event(tmp_path: Path) -> None:
    provider = _SummaryProvider("SUMMARY")
    manager, collector = _manager(tmp_path, provider_factory=lambda: provider)
    session = await manager.create("chat")
    await manager.send_message(session.id, "first")

    result = await manager.compact(session.id, focus="timeline")

    assert result.summary_tokens == 20
    assert result.saved_tokens >= 0
    assert manager._store.read_messages(session.id) == [
        {"role": "user", "content": "SUMMARY"},
        {
            "role": "assistant",
            "content": "Understood, I'll continue from this summary.",
        },
    ]
    session_dir = tmp_path / session.id
    assert list(session_dir.glob("thread_*.jsonl.bak"))
    assert list(session_dir.glob("summary_*.md"))
    assert collector.types()[-1] == "context.compacted"
    assert "timeline" in provider.calls[0][0]["content"]


# 空会话没有可压缩内容
async def test_compact_empty_session_fails(tmp_path: Path) -> None:
    provider = _SummaryProvider()
    manager, _ = _manager(tmp_path, provider_factory=lambda: provider)
    session = await manager.create("chat")

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    assert _rpc_code(exc_info) == COMPACTION_FAILED
    assert provider.calls == []


# 会话有 run 在跑时拒绝压缩
async def test_compact_busy_session_rejected(tmp_path: Path) -> None:
    runner = _FakeRunner()
    runner.block = True
    provider = _SummaryProvider()
    manager, _ = _manager(tmp_path, runner, provider_factory=lambda: provider)
    session = await manager.create("chat")

    first = asyncio.create_task(manager.send_message(session.id, "first"))
    await asyncio.wait_for(runner.started.wait(), timeout=5.0)

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    runner.release.set()
    assert await first == manager._store.read_meta(session.id).run_ids[0]
    assert _rpc_code(exc_info) == SESSION_BUSY
    assert provider.calls == []


# 已关闭的会话不能压缩
async def test_compact_closed_session_rejected(tmp_path: Path) -> None:
    provider = _SummaryProvider()
    manager, _ = _manager(tmp_path, provider_factory=lambda: provider)
    session = await manager.create("chat")
    await manager.close(session.id)

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    assert _rpc_code(exc_info) == SESSION_CLOSED


# 没有配置 provider factory
async def test_compact_without_provider_factory_fails(tmp_path: Path) -> None:
    manager, _ = _manager(tmp_path)
    session = await manager.create("chat")
    await manager.send_message(session.id, "hello")

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    assert _rpc_code(exc_info) == CONFIG_ERROR


# provider 构造失败（例如缺 API key）映射成 CONFIG_ERROR
async def test_compact_provider_build_error_maps_to_config_error(tmp_path: Path) -> None:
    def factory() -> _SummaryProvider:
        raise RuntimeError("SHIWAR_DEEPSEEK_API_KEY is not set")

    manager, _ = _manager(tmp_path, provider_factory=factory)
    session = await manager.create("chat")
    await manager.send_message(session.id, "hello")

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    assert _rpc_code(exc_info) == CONFIG_ERROR


# LLM 压缩失败时 thread 保持原样
async def test_compact_llm_failure_keeps_thread(tmp_path: Path) -> None:
    provider = _SummaryProvider(exc=RuntimeError("api down"))
    manager, _ = _manager(tmp_path, provider_factory=lambda: provider)
    session = await manager.create("chat")
    await manager.send_message(session.id, "hello")
    before = manager._store.read_messages(session.id)

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    assert _rpc_code(exc_info) == COMPACTION_FAILED
    assert manager._store.read_messages(session.id) == before


# 写盘失败时 thread 保持原样
async def test_compact_write_failure_keeps_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = _SummaryProvider("SUMMARY")
    manager, _ = _manager(tmp_path, provider_factory=lambda: provider)
    session = await manager.create("chat")
    await manager.send_message(session.id, "hello")
    before = manager._store.read_messages(session.id)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(manager._store, "write_compacted", boom)

    with pytest.raises(RpcError) as exc_info:
        await manager.compact(session.id)

    assert _rpc_code(exc_info) == COMPACTION_FAILED
    assert manager._store.read_messages(session.id) == before


# 命中 skill：原始 /name args 进 thread，展开后的指令进 system prompt，工具白名单透传
async def test_skill_invocation_expands_prompt_and_whitelist(tmp_path: Path) -> None:
    loader = _write_skill_loader(
        tmp_path,
        "review",
        "---\nname: review\nallowed_tools:\n  - read_file\n  - bash\n---\n"
        "Review this path: $ARGUMENTS\n",
    )
    runner = _FakeRunner()
    manager, collector = _manager(tmp_path, runner, skill_loader=loader)
    session = await manager.create("chat")

    run_id = await manager.send_message(session.id, "/review src/")

    assert runner.seen["goal"] == "/review src/"
    assert runner.seen["system_prompt_override"] == "Review this path: src/"
    assert runner.seen["tool_whitelist"] == ["read_file", "bash"]
    assert manager._store.read_messages(session.id)[0] == {
        "role": "user",
        "content": "/review src/",
    }

    events = [e for e in collector.events if isinstance(e, SkillInvokedEvent)]
    assert len(events) == 1
    assert events[0].session_id == session.id
    assert events[0].run_id == run_id
    assert events[0].skill_name == "review"
    assert events[0].arguments == "src/"


# 参数可以包含空格，整体替换进 $ARGUMENTS
async def test_skill_arguments_can_contain_spaces(tmp_path: Path) -> None:
    loader = _write_skill_loader(tmp_path, "review", "检查：$ARGUMENTS")
    runner = _FakeRunner()
    manager, _ = _manager(tmp_path, runner, skill_loader=loader)
    session = await manager.create("chat")

    await manager.send_message(session.id, "/review src/a.py tests/")

    assert runner.seen["system_prompt_override"] == "检查：src/a.py tests/"


# 没有 allowed_tools 的 skill 不限制工具
async def test_skill_without_tools_means_no_whitelist(tmp_path: Path) -> None:
    loader = _write_skill_loader(tmp_path, "plain", "处理：$ARGUMENTS")
    runner = _FakeRunner()
    manager, _ = _manager(tmp_path, runner, skill_loader=loader)
    session = await manager.create("chat")

    await manager.send_message(session.id, "/plain x")

    assert runner.seen["system_prompt_override"] == "处理：x"
    assert runner.seen["tool_whitelist"] is None


# 未知 skill 按普通消息处理，不发 skill.invoked
async def test_unknown_skill_is_treated_as_normal_message(tmp_path: Path) -> None:
    loader = _write_skill_loader(tmp_path, "review", "body")
    runner = _FakeRunner()
    manager, collector = _manager(tmp_path, runner, skill_loader=loader)
    session = await manager.create("chat")

    await manager.send_message(session.id, "/nope x")

    assert runner.seen["goal"] == "/nope x"
    assert runner.seen["system_prompt_override"] is None
    assert runner.seen["tool_whitelist"] is None
    assert not any(isinstance(e, SkillInvokedEvent) for e in collector.events)


# 非法 skill 名（例如路径穿越）只按普通消息处理，不抛异常
async def test_invalid_skill_name_is_treated_as_normal_message(tmp_path: Path) -> None:
    runner = _FakeRunner()
    manager, collector = _manager(
        tmp_path, runner, skill_loader=_write_skill_loader(tmp_path, "x", "body")
    )
    session = await manager.create("chat")

    await manager.send_message(session.id, "/../etc/passwd")

    assert runner.seen["system_prompt_override"] is None
    assert not any(isinstance(e, SkillInvokedEvent) for e in collector.events)

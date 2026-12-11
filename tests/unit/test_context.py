from typing import Any

from shiwarcode.core.context import ExecutionContext


def _ctx(**overrides: Any) -> ExecutionContext:
    kwargs: dict[str, Any] = {"run_id": "r1", "goal": "test goal", "max_steps": 5}
    kwargs.update(overrides)
    return ExecutionContext(**kwargs)


def test_goal_becomes_first_user_message() -> None:
    assert _ctx().messages == [{"role": "user", "content": "test goal"}]


def test_existing_messages_are_kept() -> None:
    seeded = [{"role": "user", "content": "earlier"}]
    assert _ctx(messages=seeded).messages == seeded


# 会话历史原样保留，goal 不会再被追加成新的一条
def test_session_history_is_kept_verbatim() -> None:
    history = [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": "now"},
    ]
    ctx = _ctx(goal="ignored", messages=[dict(m) for m in history])
    assert ctx.messages == history


# 没有笔记时 system prompt 就是基础提示
def test_empty_notes_leave_system_prompt_untouched() -> None:
    assert _ctx().system_prompt("BASE") == "BASE"
    assert _ctx(session_notes="  \n\t").system_prompt("BASE") == "BASE"


# 有笔记时追加 Session Notes 小节，并提醒模型用 note_save 记持久事实
def test_notes_are_injected_into_system_prompt() -> None:
    ctx = _ctx(session_notes="\nPython 3.12\nUse uv\n")
    prompt = ctx.system_prompt("BASE")

    assert prompt.startswith("BASE\n\n## Session Notes\nPython 3.12\nUse uv")
    assert prompt.endswith("Remember durable facts by calling note_save.")


# 三层记忆都存在时按 global → project → session 顺序拼接
def test_all_memory_layers_are_injected_in_order() -> None:
    ctx = _ctx(
        global_context="global line",
        project_context="project line",
        session_notes="session note",
    )
    prompt = ctx.system_prompt("BASE")

    assert prompt.startswith("BASE\n\n## Global Context\nglobal line")
    assert "## Project Context\nproject line" in prompt
    assert "## Session Notes\nsession note" in prompt
    assert prompt.index("Global") < prompt.index("Project") < prompt.index("Session")


# 只有 global 时不会出现 project / session 标题
def test_only_global_layer() -> None:
    prompt = _ctx(global_context="global line").system_prompt("BASE")

    assert "## Global Context" in prompt
    assert "## Project Context" not in prompt
    assert "## Session Notes" not in prompt


# 空白层被忽略，不产生空标题
def test_blank_memory_layers_are_ignored() -> None:
    ctx = _ctx(global_context="  ", project_context="\n\t", session_notes="")
    assert ctx.system_prompt("BASE") == "BASE"


# skill / 角色 override 替换基础提示，记忆层仍然追加
def test_system_prompt_override_replaces_base() -> None:
    ctx = _ctx(system_prompt_override="ROLE PROMPT")
    assert ctx.system_prompt("BASE") == "ROLE PROMPT"

    with_memory = _ctx(system_prompt_override="ROLE PROMPT", project_context="rule")
    prompt = with_memory.system_prompt("BASE")
    assert prompt.startswith("ROLE PROMPT\n\n## Project Context\nrule")
    assert "BASE" not in prompt


# 空 override 视为没有配置，回退到 base
def test_empty_system_prompt_override_falls_back_to_base() -> None:
    assert _ctx(system_prompt_override="").system_prompt("BASE") == "BASE"


def test_initial_state() -> None:
    ctx = _ctx()
    assert ctx.step == 0
    assert ctx.status == "running"
    assert ctx.reason is None
    assert not ctx.is_done()


def test_add_assistant_message_appends_blocks_verbatim() -> None:
    ctx = _ctx()
    blocks = [
        {"type": "text", "text": "let me look"},
        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.txt"}},
    ]
    ctx.add_assistant_message(blocks)
    assert ctx.messages[-1] == {"role": "assistant", "content": blocks}


def test_tool_result_after_goal_starts_a_new_user_message() -> None:
    ctx = _ctx()
    ctx.add_assistant_message([{"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}])
    ctx.add_tool_result("t1", "hello")
    assert ctx.messages[-1] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "hello"}],
    }


def test_tool_results_of_one_step_share_a_single_message() -> None:
    ctx = _ctx()
    ctx.add_assistant_message(
        [
            {"type": "tool_use", "id": "t1", "name": "read_file", "input": {}},
            {"type": "tool_use", "id": "t2", "name": "read_file", "input": {}},
        ]
    )
    ctx.add_tool_result("t1", "first")
    ctx.add_tool_result("t2", "second")
    assert len(ctx.messages) == 3
    assert ctx.messages[-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "t1", "content": "first"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "second"},
    ]


def test_tool_result_after_a_new_assistant_message_starts_a_new_user_message() -> None:
    ctx = _ctx()
    ctx.add_assistant_message([{"type": "tool_use", "id": "t1", "name": "read_file", "input": {}}])
    ctx.add_tool_result("t1", "first")
    ctx.add_assistant_message([{"type": "tool_use", "id": "t2", "name": "read_file", "input": {}}])
    ctx.add_tool_result("t2", "second")
    assert [m["role"] for m in ctx.messages] == ["user", "assistant", "user", "assistant", "user"]


def test_tool_result_marks_errors() -> None:
    ctx = _ctx()
    ctx.add_tool_result("t1", "boom", is_error=True)
    assert ctx.messages[-1]["content"][0]["is_error"] is True


def test_successful_tool_result_has_no_error_flag() -> None:
    ctx = _ctx()
    ctx.add_tool_result("t1", "ok")
    assert "is_error" not in ctx.messages[-1]["content"][0]


def test_mark_success() -> None:
    ctx = _ctx()
    ctx.mark_success()
    assert ctx.status == "success"
    assert ctx.reason is None
    assert ctx.is_done()


def test_mark_failed_records_reason() -> None:
    ctx = _ctx()
    ctx.mark_failed("exceeded_max_steps")
    assert ctx.status == "failed"
    assert ctx.reason == "exceeded_max_steps"
    assert ctx.is_done()

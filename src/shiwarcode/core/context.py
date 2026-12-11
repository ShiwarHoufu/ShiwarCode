from dataclasses import dataclass, field
from typing import Any

from shiwarcode.core.bus.events import RunFailureReason, RunStatus


# 判断一条消息是不是"只装着工具结果的 user 消息"
def _is_tool_result_message(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if message.get("role") != "user" or not isinstance(content, list):
        return False
    return all(
        isinstance(block, dict) and block.get("type") == "tool_result" for block in content
    )


# 一次 agent run 的全部状态：消息历史、步数、终态
@dataclass
class ExecutionContext:
    run_id: str
    goal: str
    max_steps: int
    session_notes: str = ""  # 会话中沉淀的持久事实
    global_context: str = ""  # 跨项目、跨会话的全局规则
    project_context: str = ""  # 当前项目级规则
    # skill 或 subagent 角色可覆盖默认 system prompt；记忆层仍会追加
    system_prompt_override: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    step: int = 0
    status: RunStatus = "running"
    reason: RunFailureReason | None = None
    result: str = ""  # end_turn 时的最终文本；子 Agent 用它回传结果

    # 初始化时把 goal 作为第一条用户消息写入消息历史
    def __post_init__(self) -> None:
        if not self.messages:
            self.messages.append({"role": "user", "content": self.goal})

    # 返回本次 run 的 system prompt；有 override 时替换 base
    # 记忆层仍按 global → project → session 顺序注入
    def system_prompt(self, base: str) -> str:
        parts = [self.system_prompt_override or base]
        if self.global_context.strip():
            parts.append("\n\n## Global Context\n" + self.global_context.strip())
        if self.project_context.strip():
            parts.append("\n\n## Project Context\n" + self.project_context.strip())
        if self.session_notes.strip():
            parts.append(
                "\n\n## Session Notes\n"
                + self.session_notes.strip()
                + "\n\nRemember durable facts by calling note_save."
            )
        return "".join(parts)

    # 把 LLM 响应的 content blocks 原样追加为 assistant 消息
    def add_assistant_message(self, content: list[dict[str, Any]]) -> None:
        self.messages.append({"role": "assistant", "content": content})

    # 把工具调用结果追加为 user 消息；同一步的多个结果合并进同一条消息
    def add_tool_result(self, tool_use_id: str, content: str, is_error: bool = False) -> None:
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content,
        }
        if is_error:
            block["is_error"] = True

        if self.messages and _is_tool_result_message(self.messages[-1]):
            self.messages[-1]["content"].append(block)
        else:
            self.messages.append({"role": "user", "content": [block]})

    # 返回 True 表示 loop 应停止（状态不再是 running）
    def is_done(self) -> bool:
        return self.status != "running"

    # 将 run 标记为成功
    def mark_success(self) -> None:
        self.status = "success"

    # 将 run 标记为失败并记录原因
    def mark_failed(self, reason: RunFailureReason) -> None:
        self.status = "failed"
        self.reason = reason

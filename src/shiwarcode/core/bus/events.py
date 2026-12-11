from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field

# run 的状态：running 只在执行上下文里出现，run.finished 只会是 success / failed
RunStatus = Literal["running", "success", "failed"]
# run 失败的原因
RunFailureReason = Literal[
    "exceeded_max_steps",
    "cancelled",
    "llm_error",
    "unexpected_stop_reason",
    "internal_error",  # run 还没开始就崩了（守护进程兜底发的 run.finished）
]
# 工具调用失败的分类
ToolErrorType = Literal[
    "runtime_error",
    "timeout",
    "schema_error",
    "permission_denied",
    "rate_limited",
]


# 事件时间戳的默认值：当前 UTC 时间
def _now() -> datetime:
    return datetime.now(UTC)


class CoreStartedEvent(BaseModel):
    type: Literal["core.started"] = "core.started"
    listen_addr: str  # e.g. "127.0.0.1:7438"
    version: str


class RunStartedEvent(BaseModel):
    type: Literal["run.started"] = "run.started"
    run_id: str
    goal: str
    ts: datetime = Field(default_factory=_now)


class RunFinishedEvent(BaseModel):
    type: Literal["run.finished"] = "run.finished"
    run_id: str
    status: Literal["success", "failed"]
    reason: RunFailureReason | None = None
    steps: int
    ts: datetime = Field(default_factory=_now)


class StepStartedEvent(BaseModel):
    type: Literal["step.started"] = "step.started"
    run_id: str
    step: int
    ts: datetime = Field(default_factory=_now)


class StepFinishedEvent(BaseModel):
    type: Literal["step.finished"] = "step.finished"
    run_id: str
    step: int
    ts: datetime = Field(default_factory=_now)


class ToolCallStartedEvent(BaseModel):
    type: Literal["tool.call_started"] = "tool.call_started"
    run_id: str
    tool_use_id: str
    tool_name: str
    params: dict[str, Any]
    ts: datetime = Field(default_factory=_now)


class ToolCallFinishedEvent(BaseModel):
    type: Literal["tool.call_finished"] = "tool.call_finished"
    run_id: str
    tool_use_id: str
    tool_name: str
    elapsed_ms: int
    output: str = ""  # 工具输出（invoke_tool 截断到 8K 字符），供客户端显示
    ts: datetime = Field(default_factory=_now)


class ToolCallFailedEvent(BaseModel):
    type: Literal["tool.call_failed"] = "tool.call_failed"
    run_id: str
    tool_use_id: str
    tool_name: str
    error_type: ToolErrorType
    error_message: str
    elapsed_ms: int
    # 最终失败发生在第几次尝试：1=首次，2=第一次重试，3=第二次重试
    attempt: int = 1
    ts: datetime = Field(default_factory=_now)


class LlmModelSelectedEvent(BaseModel):
    type: Literal["llm.model_selected"] = "llm.model_selected"
    run_id: str
    model: str
    strategy: Literal["static"] = "static"  # S4 引入路由后会有别的取值
    ts: datetime = Field(default_factory=_now)


class LlmTokenEvent(BaseModel):
    type: Literal["llm.token"] = "llm.token"
    run_id: str
    token: str
    ts: datetime = Field(default_factory=_now)


class LlmUsageEvent(BaseModel):
    type: Literal["llm.usage"] = "llm.usage"
    run_id: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    context_pct: float = 0.0  # 输入 token 占上下文窗口的比例
    ts: datetime = Field(default_factory=_now)


class SessionCreatedEvent(BaseModel):
    type: Literal["session.created"] = "session.created"
    session_id: str
    mode: str  # "one_shot" | "chat"
    ts: datetime = Field(default_factory=_now)


class SessionMessageReceivedEvent(BaseModel):
    type: Literal["session.message_received"] = "session.message_received"
    session_id: str
    content: str
    ts: datetime = Field(default_factory=_now)


class SessionResumedEvent(BaseModel):
    type: Literal["session.resumed"] = "session.resumed"
    session_id: str
    ts: datetime = Field(default_factory=_now)


class SessionWaitingForInputEvent(BaseModel):
    type: Literal["session.waiting_for_input"] = "session.waiting_for_input"
    session_id: str
    last_run_id: str
    ts: datetime = Field(default_factory=_now)


class SessionClosedEvent(BaseModel):
    type: Literal["session.closed"] = "session.closed"
    session_id: str
    ts: datetime = Field(default_factory=_now)


class ContextCompactedEvent(BaseModel):
    type: Literal["context.compacted"] = "context.compacted"
    session_id: str = ""  # 非会话 run 为空
    run_id: str = ""  # 手动压缩为空
    original_tokens: int
    summary_tokens: int
    trigger: Literal["auto", "manual"]
    ts: datetime = Field(default_factory=_now)


class PermissionRequestedEvent(BaseModel):
    type: Literal["permission.requested"] = "permission.requested"
    run_id: str
    tool_use_id: str
    tool_name: str
    params: dict[str, Any]
    param_preview: str
    session_id: str
    ts: datetime = Field(default_factory=_now)


class PermissionGrantedEvent(BaseModel):
    type: Literal["permission.granted"] = "permission.granted"
    run_id: str
    tool_use_id: str
    # "allow_once" | "always_allow"
    decision: str
    ts: datetime = Field(default_factory=_now)


class PermissionDeniedEvent(BaseModel):
    type: Literal["permission.denied"] = "permission.denied"
    run_id: str
    tool_use_id: str
    # "deny_once" | "always_deny" | "timeout"
    decision: str
    ts: datetime = Field(default_factory=_now)


class SubagentStartedEvent(BaseModel):
    type: Literal["subagent.started"] = "subagent.started"
    run_id: str  # 子 agent 的 run_id
    parent_run_id: str
    session_id: str = ""
    description: str
    subagent_type: str = ""
    ts: datetime = Field(default_factory=_now)


class SubagentFinishedEvent(BaseModel):
    type: Literal["subagent.finished"] = "subagent.finished"
    run_id: str
    parent_run_id: str
    status: Literal["success", "failed"]
    reason: str | None = None
    elapsed_ms: int = 0
    ts: datetime = Field(default_factory=_now)


class SkillInvokedEvent(BaseModel):
    type: Literal["skill.invoked"] = "skill.invoked"
    session_id: str = ""
    run_id: str = ""
    skill_name: str
    arguments: str = ""
    ts: datetime = Field(default_factory=_now)


# 根据 type 字段决定事件类型的判别联合
Event = Annotated[
    CoreStartedEvent
    | RunStartedEvent
    | RunFinishedEvent
    | StepStartedEvent
    | StepFinishedEvent
    | ToolCallStartedEvent
    | ToolCallFinishedEvent
    | ToolCallFailedEvent
    | LlmModelSelectedEvent
    | LlmTokenEvent
    | LlmUsageEvent
    | SessionCreatedEvent
    | SessionMessageReceivedEvent
    | SessionResumedEvent
    | SessionWaitingForInputEvent
    | SessionClosedEvent
    | ContextCompactedEvent
    | PermissionRequestedEvent
    | PermissionGrantedEvent
    | PermissionDeniedEvent
    | SubagentStartedEvent
    | SubagentFinishedEvent
    | SkillInvokedEvent,
    Discriminator("type"),
]

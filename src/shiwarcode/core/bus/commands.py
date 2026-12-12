from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Field

from shiwarcode.core.session.model import SessionMode, SessionStatus


class PingCommand(BaseModel):
    type: Literal["core.ping"] = "core.ping"
    client: str


class PongResult(BaseModel):
    server_version: str
    uptime_ms: int
    received_at: datetime  # JSON 序列化为 ISO 8601 字符串


class AgentRunCommand(BaseModel):
    type: Literal["agent.run"] = "agent.run"
    goal: str = Field(min_length=1)
    # 客户端工作目录；None 表示旧客户端，回退到 daemon 的 cwd
    workspace_root: str | None = None


class AgentRunResult(BaseModel):
    run_id: str


class EventSubscribeCommand(BaseModel):
    type: Literal["event.subscribe"] = "event.subscribe"
    topics: list[str] = Field(min_length=1)  # fnmatch 模式，如 ["run.*", "llm.*"]
    replay_from_run: str | None = None  # 设置则先从该 run 的 events.jsonl 回放历史再接实时流


class EventSubscribeResult(BaseModel):
    subscription_id: str
    replayed_count: int = 0


class SessionCreateCommand(BaseModel):
    type: Literal["session.create"] = "session.create"
    mode: SessionMode = "chat"
    title: str = ""
    # 会话绑定到客户端工作目录；None 表示回退到 daemon 的 cwd
    workspace_root: str | None = None


class SessionCreateResult(BaseModel):
    session_id: str
    status: SessionStatus


class SessionSendMessageCommand(BaseModel):
    type: Literal["session.send_message"] = "session.send_message"
    session_id: str
    content: str = Field(min_length=1)


class SessionSendMessageResult(BaseModel):
    run_id: str


class SessionGetHistoryCommand(BaseModel):
    type: Literal["session.get_history"] = "session.get_history"
    session_id: str


class SessionGetHistoryResult(BaseModel):
    messages: list[dict[str, Any]]


class SessionCloseCommand(BaseModel):
    type: Literal["session.close"] = "session.close"
    session_id: str


class SessionCloseResult(BaseModel):
    status: SessionStatus


PermissionDecisionResponse = Literal[
    "allow_once", "always_allow", "deny_once", "always_deny"
]


class PermissionRespondCommand(BaseModel):
    type: Literal["permission.respond"] = "permission.respond"
    tool_use_id: str
    decision: PermissionDecisionResponse


class PermissionRespondResult(BaseModel):
    ok: bool = True


class SessionCompactCommand(BaseModel):
    type: Literal["session.compact"] = "session.compact"
    session_id: str
    focus: str = ""


class SessionCompactResult(BaseModel):
    summary_tokens: int
    saved_tokens: int


class SkillListCommand(BaseModel):
    type: Literal["skill.list"] = "skill.list"
    # 按客户端工作目录查找项目级 skill；None 表示回退到 daemon 的 cwd
    workspace_root: str | None = None


class SkillInfo(BaseModel):
    name: str
    description: str
    allowed_tools: list[str] = Field(default_factory=list)
    source: Literal["builtin", "project", "global"] = "builtin"


class SkillListResult(BaseModel):
    skills: list[SkillInfo]


# 根据 type 字段决定命令类型的判别联合
Command = Annotated[
    PingCommand
    | AgentRunCommand
    | EventSubscribeCommand
    | SessionCreateCommand
    | SessionSendMessageCommand
    | SessionGetHistoryCommand
    | SessionCloseCommand
    | PermissionRespondCommand
    | SessionCompactCommand
    | SkillListCommand,
    Discriminator("type"),
]

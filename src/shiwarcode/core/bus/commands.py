from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Discriminator, Field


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


class AgentRunResult(BaseModel):
    run_id: str


class EventSubscribeCommand(BaseModel):
    type: Literal["event.subscribe"] = "event.subscribe"
    topics: list[str] = Field(min_length=1)  # fnmatch 模式，如 ["run.*", "llm.*"]
    replay_from_run: str | None = None  # 设置则先从该 run 的 events.jsonl 回放历史再接实时流


class EventSubscribeResult(BaseModel):
    subscription_id: str
    replayed_count: int = 0


# 根据 type 字段决定命令类型的判别联合
Command = Annotated[
    PingCommand | AgentRunCommand | EventSubscribeCommand,
    Discriminator("type"),
]

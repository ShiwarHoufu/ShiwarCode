from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# 一条记录的方向：谁发给谁
TraceDirection = Literal[
    "CLIENT→CORE",
    "CORE→CLIENT",
    "CORE",
    "CORE→LLM",
    "LLM→CORE",
]
# 记录所在的层
TraceLayer = Literal["ipc", "event", "llm"]


def _now() -> datetime:
    return datetime.now(UTC)


# 系统级时间线上的一条记录：跨 IPC / 事件总线 / LLM 三个边界，按 ts 串起来看就是一次请求的完整路径
class TraceRecord(BaseModel):
    ts: datetime = Field(default_factory=_now)
    direction: TraceDirection
    layer: TraceLayer
    # command / response / error / push / event / api_call / api_response
    kind: str
    run_id: str | None = None
    step: int | None = None
    client_id: str | None = None
    data: dict[str, Any]

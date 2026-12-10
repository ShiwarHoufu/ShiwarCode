from dataclasses import dataclass, field
from typing import Any


# 一次 LLM 调用的 token 用量
@dataclass
class UsageStats:
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    context_pct: float = 0.0  # 本次调用占用上下文窗口的比例（0~1）


# 模型请求的一次工具调用
@dataclass
class ToolCallBlock:
    id: str
    name: str
    input: dict[str, Any]


# 一次 LLM 调用的完整结果
@dataclass
class LlmResponse:
    # end_turn | tool_use | max_tokens | stop_sequence | refusal | unknown
    stop_reason: str
    # 完整的 content blocks；回放给模型时原样传回，不能只留文本和工具调用
    content: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[ToolCallBlock] = field(default_factory=list)
    text: str = ""
    usage: UsageStats | None = None

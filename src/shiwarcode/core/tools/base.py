from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar

from pydantic import BaseModel

from shiwarcode.core.bus.events import ToolErrorType


# 工具执行的结果；失败时 is_error 为 True，error_type 说明失败类别
@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    error_type: ToolErrorType | None = None


class BaseTool(ABC):
    name: str
    description: str
    input_schema: dict[str, Any]
    # 单次调用允许跑多久（秒）；invoke_tool 默认用它，耗时的工具（bash）自己调大
    timeout: float = 10.0
    # 参数模型：invoke_tool 在权限检查和执行之前先用它校验一次
    params_model: ClassVar[type[BaseModel] | None] = None

    # 执行工具调用，返回结果或错误
    @abstractmethod
    async def invoke(self, params: dict[str, Any]) -> ToolResult: ...

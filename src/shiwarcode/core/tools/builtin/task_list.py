from typing import Any

from pydantic import BaseModel, ConfigDict

from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool, ToolResult


class TaskListParams(BaseModel):
    model_config = ConfigDict(extra="ignore")


class TaskListTool(BaseTool):
    params_model = TaskListParams
    name = "task_list"
    description = (
        "List all tasks with their current status and blocking dependencies. "
        "Use this to check what work remains and what can be started next."
    )
    input_schema: dict[str, Any] = {"type": "object", "properties": {}, "required": []}

    # 持有 TaskManager 实例，供 invoke 调用
    def __init__(self, task_manager: TaskManager) -> None:
        self._manager = task_manager

    # 返回格式化的任务列表摘要
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        _ = TaskListParams.model_validate(params)
        return ToolResult(content=self._manager.format_list())

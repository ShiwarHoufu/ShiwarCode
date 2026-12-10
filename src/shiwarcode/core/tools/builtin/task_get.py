import json
from typing import Any

from pydantic import BaseModel, ConfigDict

from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool, ToolResult


class TaskGetParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    task_id: int


class TaskGetTool(BaseTool):
    params_model = TaskGetParams
    name = "task_get"
    description = "Get full details of a task by its integer ID. Returns the task as JSON."
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "integer",
                "description": "ID of the task to retrieve.",
            },
        },
        "required": ["task_id"],
    }

    # 持有 TaskManager 实例，供 invoke 调用
    def __init__(self, task_manager: TaskManager) -> None:
        self._manager = task_manager

    # 获取任务详情并返回 JSON 字符串；任务不存在时返回错误结果
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = TaskGetParams.model_validate(params)
        try:
            task = self._manager.get(p.task_id)
        except ValueError as exc:
            return ToolResult(content=str(exc), is_error=True, error_type="runtime_error")
        return ToolResult(content=json.dumps(task.to_dict(), ensure_ascii=False))

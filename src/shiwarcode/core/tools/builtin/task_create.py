import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.base import BaseTool, ToolResult


class TaskCreateParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    subject: str
    description: str = ""
    blocked_by: list[int] = Field(default_factory=list)


class TaskCreateTool(BaseTool):
    params_model = TaskCreateParams
    name = "task_create"
    description = (
        "Create a new task to track a unit of work. "
        "Use this to break down a complex goal into smaller, trackable steps. "
        "Returns the created task as JSON."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "subject": {
                "type": "string",
                "description": "Short title for the task.",
            },
            "description": {
                "type": "string",
                "description": "Optional longer description of what needs to be done.",
            },
            "blocked_by": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "IDs of tasks that must be completed before this one.",
            },
        },
        "required": ["subject"],
    }

    # 持有 TaskManager 实例，供 invoke 调用
    def __init__(self, task_manager: TaskManager) -> None:
        self._manager = task_manager

    # 创建任务并返回 JSON 字符串；依赖不存在时返回错误结果
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = TaskCreateParams.model_validate(params)
        try:
            task = self._manager.create(p.subject, p.description, p.blocked_by)
        except ValueError as exc:
            return ToolResult(content=str(exc), is_error=True, error_type="runtime_error")
        return ToolResult(content=json.dumps(task.to_dict(), ensure_ascii=False))

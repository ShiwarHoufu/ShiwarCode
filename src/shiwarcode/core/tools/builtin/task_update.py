import json
from typing import Any

from pydantic import BaseModel, ConfigDict

from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.task.model import TaskStatus
from shiwarcode.core.tools.base import BaseTool, ToolResult


class TaskUpdateParams(BaseModel):
    model_config = ConfigDict(extra="ignore")
    task_id: int
    status: TaskStatus | None = None
    add_blocked_by: list[int] | None = None
    remove_blocked_by: list[int] | None = None


class TaskUpdateTool(BaseTool):
    params_model = TaskUpdateParams
    name = "task_update"
    description = (
        "Update a task's status or dependency list. "
        "Set status to 'in_progress' when starting work on a task, "
        "'completed' when finished (automatically clears it from other tasks' blocked_by). "
        "Returns the updated task as JSON."
    )
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "integer",
                "description": "ID of the task to update.",
            },
            "status": {
                "type": "string",
                "enum": ["pending", "in_progress", "completed"],
                "description": "New status for the task.",
            },
            "add_blocked_by": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Task IDs to add to blocked_by.",
            },
            "remove_blocked_by": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Task IDs to remove from blocked_by.",
            },
        },
        "required": ["task_id"],
    }

    # 持有 TaskManager 实例，供 invoke 调用
    def __init__(self, task_manager: TaskManager) -> None:
        self._manager = task_manager

    # 更新任务并返回 JSON 字符串；任务或依赖不存在时返回错误结果
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        p = TaskUpdateParams.model_validate(params)
        try:
            task = self._manager.update(
                p.task_id,
                status=p.status,
                add_blocked_by=p.add_blocked_by or None,
                remove_blocked_by=p.remove_blocked_by or None,
            )
        except ValueError as exc:
            return ToolResult(content=str(exc), is_error=True, error_type="runtime_error")
        return ToolResult(content=json.dumps(task.to_dict(), ensure_ascii=False))

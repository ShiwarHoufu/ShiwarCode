import json
from typing import Any

from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.task.model import TaskStatus
from shiwarcode.core.tools.base import BaseTool, ToolResult


class TaskUpdateTool(BaseTool):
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

    # 更新任务并返回 JSON 字符串；参数非法、任务或依赖不存在时返回错误结果
    async def invoke(self, params: dict[str, Any]) -> ToolResult:
        try:
            status: TaskStatus | None = params.get("status")
            task = self._manager.update(
                int(str(params["task_id"])),
                status=status,
                add_blocked_by=[int(str(x)) for x in params.get("add_blocked_by") or []] or None,
                remove_blocked_by=(
                    [int(str(x)) for x in params.get("remove_blocked_by") or []] or None
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(content=str(exc), is_error=True, error_type="runtime_error")
        return ToolResult(content=json.dumps(task.to_dict(), ensure_ascii=False))

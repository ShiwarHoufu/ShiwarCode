import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from shiwarcode.core.task.model import STATUSES, Task, TaskStatus

logger = logging.getLogger(__name__)

_MARKERS: dict[str, str] = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}


def _now() -> str:
    return datetime.now(UTC).isoformat()


# 去重并保持原有顺序
def _unique(ids: list[int]) -> list[int]:
    return list(dict.fromkeys(ids))


class TaskManager:
    # tasks_file 是这个 run 的 tasks.json；文件不存在时视为没有任务
    # 每次操作都整表读写：任务只有几十条，换来的是"任何时候看到的都是文件里的真实状态"
    def __init__(self, tasks_file: Path) -> None:
        self._file = tasks_file

    # 读出全部任务，按 ID 升序；文件不存在或为空返回 []，坏文件记日志后当空列表
    def _load(self) -> list[Task]:
        if not self._file.exists():
            return []
        text = self._file.read_text(encoding="utf-8")
        if not text.strip():
            return []

        try:
            raw = json.loads(text)
        except ValueError:
            logger.warning("tasks file %s is not valid JSON; treating it as empty", self._file)
            return []
        if not isinstance(raw, list):
            logger.warning("tasks file %s is not a JSON list; treating it as empty", self._file)
            return []

        tasks: list[Task] = []
        for item in raw:
            try:
                if not isinstance(item, dict):
                    raise TypeError("not an object")
                tasks.append(Task.from_dict(item))
            except (KeyError, TypeError, ValueError) as e:
                logger.warning("skipping malformed task in %s: %s", self._file, e)
        return sorted(tasks, key=lambda t: t.id)

    # 整表写回：先写临时文件再原子替换，写到一半崩了也不会留下半个 JSON
    def _save(self, tasks: list[Task]) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._file.with_name(self._file.name + ".tmp")
        payload = json.dumps([t.to_dict() for t in tasks], indent=2, ensure_ascii=False)
        tmp.write_text(payload, encoding="utf-8", newline="\n")
        tmp.replace(self._file)

    # 在任务列表里按 ID 找任务，找不到抛 ValueError
    @staticmethod
    def _find(tasks: list[Task], task_id: int) -> Task:
        for task in tasks:
            if task.id == task_id:
                return task
        raise ValueError(f"task {task_id} not found")

    # 创建新任务（状态 pending）；blocked_by 指向不存在的任务时抛 ValueError，什么都不写
    def create(
        self,
        subject: str,
        description: str = "",
        blocked_by: list[int] | None = None,
    ) -> Task:
        tasks = self._load()
        known = {t.id for t in tasks}
        blocked = _unique(list(blocked_by or []))
        for dep_id in blocked:
            if dep_id not in known:
                raise ValueError(f"blocked_by task {dep_id} not found")

        now = _now()
        task = Task(
            id=max(known, default=0) + 1,
            subject=subject,
            description=description,
            status="pending",
            blocked_by=blocked,
            created_at=now,
            updated_at=now,
        )
        tasks.append(task)
        self._save(tasks)
        return task

    # 读取指定 ID 的任务
    def get(self, task_id: int) -> Task:
        return self._find(self._load(), task_id)

    # 更新任务状态或依赖；status="completed" 时自动把该任务从其它任务的 blocked_by 里清掉
    # 任何校验失败都抛 ValueError，且不会写文件
    def update(
        self,
        task_id: int,
        *,
        status: TaskStatus | None = None,
        add_blocked_by: list[int] | None = None,
        remove_blocked_by: list[int] | None = None,
    ) -> Task:
        tasks = self._load()
        task = self._find(tasks, task_id)
        now = _now()

        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"invalid status: {status!r}")
            task.status = status
            if status == "completed":
                for other in tasks:
                    if task_id in other.blocked_by:
                        other.blocked_by = [x for x in other.blocked_by if x != task_id]
                        other.updated_at = now

        if add_blocked_by:
            known = {t.id for t in tasks}
            for dep_id in add_blocked_by:
                if dep_id == task_id:
                    raise ValueError(f"task {task_id} cannot block itself")
                if dep_id not in known:
                    raise ValueError(f"blocked_by task {dep_id} not found")
            task.blocked_by = _unique(task.blocked_by + list(add_blocked_by))

        if remove_blocked_by:
            task.blocked_by = [x for x in task.blocked_by if x not in remove_blocked_by]

        task.updated_at = now
        self._save(tasks)
        return task

    # 返回所有任务，按 ID 升序
    def list_all(self) -> list[Task]:
        return self._load()

    # 格式化任务列表摘要，供 task_list 工具返回给模型
    def format_list(self) -> str:
        tasks = self.list_all()
        if not tasks:
            return "No tasks."
        lines = []
        for t in tasks:
            blocked = f" (blocked by: {t.blocked_by})" if t.blocked_by else ""
            lines.append(f"{_MARKERS[t.status]} #{t.id}: {t.subject}{blocked}")
        return "\n".join(lines)

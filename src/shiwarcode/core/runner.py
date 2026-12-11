import asyncio
from pathlib import Path

from shiwarcode.core.bus.event_bus import EventBus, EventHandler
from shiwarcode.core.bus.events import RunFinishedEvent, RunStartedEvent
from shiwarcode.core.bus.writer import EventWriter
from shiwarcode.core.compact.compactor import Compactor
from shiwarcode.core.config import Settings
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.llm.provider import DeepSeekProvider
from shiwarcode.core.loop import AgentLoop
from shiwarcode.core.memory.loader import load_context_file
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.runs import RUNS_DIR, ensure_run_dir, events_file, new_run_id
from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.builtin import (
    BashTool,
    ListDirTool,
    NoteSaveTool,
    ReadFileTool,
    TaskCreateTool,
    TaskGetTool,
    TaskListTool,
    TaskUpdateTool,
    WriteFileTool,
)
from shiwarcode.core.tools.registry import ToolRegistry
from shiwarcode.core.trace.provider import TracingProvider
from shiwarcode.core.trace.writer import TraceWriter


class AgentRunner:
    # 组装所有运行时依赖，准备执行一次完整的 agent run
    def __init__(
        self,
        config: Settings,
        *,
        bus: EventBus | None = None,
        provider: LLMProvider | None = None,
        extra_handlers: list[EventHandler] | None = None,
        runs_dir: Path | None = None,
        trace: TraceWriter | None = None,
        permission_manager: PermissionManager | None = None,
    ) -> None:
        self._config = config
        self._bus = bus
        self._provider = provider
        self._extra_handlers: list[EventHandler] = list(extra_handlers or [])
        self._runs_dir = runs_dir or RUNS_DIR
        self._trace = trace
        self._permission_manager = permission_manager

    # 用配置里的模型和 API key 构造 DeepSeek provider
    def _build_provider(self) -> DeepSeekProvider:
        key = self._config.deepseek_api_key
        return DeepSeekProvider(
            self._config.llm_model,
            api_key=key.get_secret_value() if key else None,
            context_window=self._config.llm_context_window,
        )

    # 构建工具注册表：四个执行工具都以当前工作目录为根，四个任务工具共享同一个 TaskManager
    # 注册顺序固定：tool_schemas() 按注册顺序返回，前缀稳定，模型的缓存才稳定
    def _build_registry(
        self,
        task_manager: TaskManager,
        *,
        session: Session | None = None,
        store: SessionStore | None = None,
        run_id: str | None = None,
    ) -> ToolRegistry:
        root = Path.cwd()
        registry = ToolRegistry()
        registry.register(ReadFileTool(root))
        registry.register(WriteFileTool(root))
        registry.register(ListDirTool(root))
        registry.register(BashTool(root))
        registry.register(TaskCreateTool(task_manager))
        registry.register(TaskUpdateTool(task_manager))
        registry.register(TaskListTool(task_manager))
        registry.register(TaskGetTool(task_manager))
        # 会话专用的工具放在最后，前八个工具的前缀保持不变
        if session is not None and store is not None and run_id is not None:
            registry.register(NoteSaveTool(store, session.id, run_id))
        return registry

    # 执行一次完整的 agent run，返回 run 目录；run.finished 在任何路径下都会发布
    async def run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
    ) -> Path:
        # 先构造 provider：缺 API key 时在产生任何副作用（建 run 目录）之前就失败
        provider: LLMProvider = self._provider or self._build_provider()
        if self._trace is not None:  # 包一层：每次 chat() 前后写 trace
            provider = TracingProvider(
                provider,
                self._trace,
                include_payload=self._config.trace_include_llm_payload,
            )

        run_id = run_id or new_run_id()
        run_path = ensure_run_dir(run_id, self._runs_dir)

        # 会话模式下先回放完整 thread 和 notes；本轮 user 消息由 manager 事先写入
        if session is not None and store is not None:
            history = store.read_messages(session.id)
            notes = store.read_notes(session.id)
        else:
            history = []
            notes = ""
        prefill_len = len(history)

        bus = self._bus if self._bus is not None else EventBus()
        for handler in self._extra_handlers:
            bus.subscribe(handler)

        registry = self._build_registry(
            TaskManager(run_path / "tasks.json"),
            session=session,
            store=store,
            run_id=run_id,
        )

        # 收尾时只追加基线之后的消息；如果发生压缩，会更新该基线
        persisted_upto = prefill_len

        def on_compacted(new_len: int) -> None:
            nonlocal persisted_upto
            persisted_upto = new_len

        session_dir = (
            store.session_dir(session.id)
            if session is not None and store is not None
            else run_path
        )
        compactor = Compactor(
            bus,
            store=store if session is not None else None,
            session_id=session.id if session is not None else "",
            summary_dir=session_dir,
            on_persisted=on_compacted,
            tool_result_limit=self._config.compact_tool_result_limit,
            tool_result_keep=self._config.compact_tool_result_keep,
        )

        loop = AgentLoop(
            provider,
            registry,
            bus,
            permission_manager=self._permission_manager,
            compactor=compactor,
            compact_threshold=self._config.compact_auto_threshold,
            session_id=session.id if session is not None else "",
        )

        context = ExecutionContext(
            run_id=run_id,
            goal=goal,
            max_steps=self._config.max_steps,
            session_notes=notes,
            global_context=load_context_file(self._config.global_context_file),
            project_context=load_context_file(self._config.project_context_file),
            messages=[dict(m) for m in history],
        )

        cancelled: asyncio.CancelledError | None = None
        added: list[EventHandler] = []  # 本次 run 往总线上加的 handler，结束时都要摘掉
        try:
            async with EventWriter(events_file(run_id, self._runs_dir)) as writer:
                writer.subscribe(bus)
                added.append(writer.handle)
                await bus.publish(RunStartedEvent(run_id=run_id, goal=goal))

                try:
                    await loop.run(context)
                except asyncio.CancelledError as exc:
                    cancelled = exc
                    if not context.is_done():
                        context.mark_failed("cancelled")

                await bus.publish(
                    RunFinishedEvent(
                        run_id=run_id,
                        # loop 退出时状态一定是终态，不会是 running
                        status="success" if context.status == "success" else "failed",
                        reason=context.reason,
                        steps=context.step,
                    )
                )
        finally:
            # 总线可能是守护进程里那条全局的：只加不减的话，run 越多、每次 publish 要遍历的越多
            for handler in (*self._extra_handlers, *added):
                bus.unsubscribe(handler)

        # 回写本轮新增的消息；失败/取消的轮次也写，下一次读的时候会修复孤儿 tool block
        # 若中途压缩过，persisted_upto 已改为摘要对的长度
        if session is not None and store is not None:
            store.append_messages(session.id, context.messages[persisted_upto:], run_id=run_id)

        if cancelled is not None:  # 收尾（run.finished 落盘）之后再把取消抛出去
            raise cancelled
        return run_path

import asyncio
from collections.abc import Callable
from pathlib import Path

from shiwarcode.core.agents.loader import AgentProfileLoader
from shiwarcode.core.bus.event_bus import EventBus, EventHandler
from shiwarcode.core.bus.events import RunFinishedEvent, RunStartedEvent
from shiwarcode.core.bus.writer import EventWriter
from shiwarcode.core.compact.compactor import Compactor
from shiwarcode.core.config import Settings
from shiwarcode.core.context import ExecutionContext
from shiwarcode.core.llm.base import LLMProvider
from shiwarcode.core.llm.provider import DeepSeekProvider
from shiwarcode.core.loop import AgentLoop
from shiwarcode.core.mcp.server import McpServerManager
from shiwarcode.core.memory.loader import load_context_file, load_project_context
from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.runs import RUNS_DIR, ensure_run_dir, events_file, new_run_id
from shiwarcode.core.session.model import Session
from shiwarcode.core.session.store import SessionStore
from shiwarcode.core.subagent.registry import BackgroundTaskRegistry
from shiwarcode.core.task.manager import TaskManager
from shiwarcode.core.tools.factory import RegistryOptions, build_registry
from shiwarcode.core.tools.registry import ToolRegistry
from shiwarcode.core.trace.provider import TracingProvider
from shiwarcode.core.trace.writer import TraceWriter


# 用配置里的模型和 API key 构造 DeepSeek provider；runner 和手动压缩共用
# model 非空时覆盖配置里的默认模型（供 AgentProfile.model 使用）
def build_provider(config: Settings, model: str | None = None) -> DeepSeekProvider:
    key = config.deepseek_api_key
    return DeepSeekProvider(
        model or config.llm_model,
        api_key=key.get_secret_value() if key else None,
        context_window=config.llm_context_window,
        thinking_budget=config.llm_thinking_budget,
    )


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
        mcp_manager: McpServerManager | None = None,
    ) -> None:
        self._config = config
        self._bus = bus
        self._provider = provider
        self._extra_handlers: list[EventHandler] = list(extra_handlers or [])
        self._runs_dir = runs_dir or RUNS_DIR
        self._trace = trace
        self._permission_manager = permission_manager
        self._mcp_manager = mcp_manager
        # 跨本轮所有子 Agent 共享的后台任务注册表；runner 每个 run 新建一次
        self._task_registry = BackgroundTaskRegistry()
        # 注入 provider 时（测试）不按角色 model 新建；生产环境才让 model 字段生效
        self._provider_factory: Callable[[str], LLMProvider] | None = (
            None if provider is not None else self._provider_for_model
        )

    # 构建工具注册表；具体逻辑在 tools.factory，根 Agent 与子 Agent 共用
    # 注册顺序固定：tool_schemas() 按注册顺序返回，前缀稳定，模型的缓存才稳定
    def _build_registry(
        self,
        task_manager: TaskManager,
        *,
        session: Session | None = None,
        store: SessionStore | None = None,
        run_id: str | None = None,
        tool_whitelist: list[str] | None = None,
        provider: LLMProvider | None = None,
        bus: EventBus | None = None,
        root: Path | None = None,
    ) -> ToolRegistry:
        # 直接调用（测试 / 独立使用）时回退到 cwd；run() 总是传入已解析的 workspace root
        root = (root or Path.cwd()).resolve()
        return build_registry(
            RegistryOptions(
                root=root,
                task_manager=task_manager,
                scope="root",
                depth=0,
                tool_whitelist=tool_whitelist,
                session=session,
                store=store,
                run_id=run_id or "",
                session_id=session.id if session is not None else "",
                provider=provider,
                bus=bus,
                permission_manager=self._permission_manager,
                mcp_tools=(
                    self._mcp_manager.get_tools() if self._mcp_manager is not None else ()
                ),
                task_registry=self._task_registry,
                runs_dir=self._runs_dir,
                max_steps=self._config.max_steps,
                provider_factory=self._provider_factory,
                # 子 Agent 的角色配置跟随本次 run 的 workspace
                profile_loader=AgentProfileLoader(project_dir=root / ".shiwar" / "agents"),
            )
        )

    # 按角色配置里的 model 新建 provider；trace 开启时同样包一层
    def _provider_for_model(self, model: str) -> LLMProvider:
        provider: LLMProvider = build_provider(self._config, model)
        if self._trace is not None:
            provider = TracingProvider(
                provider,
                self._trace,
                include_payload=self._config.trace_include_llm_payload,
            )
        return provider

    # 执行一次完整的 agent run，返回 run 目录；run.finished 在任何路径下都会发布
    async def run(
        self,
        goal: str,
        *,
        run_id: str | None = None,
        session: Session | None = None,
        store: SessionStore | None = None,
        system_prompt_override: str | None = None,
        tool_whitelist: list[str] | None = None,
        workspace_root: Path | None = None,
    ) -> Path:
        # 本次 run 的工作区边界：工具、项目记忆、项目 skills / agents 都以它为准
        root = (workspace_root or Path.cwd()).resolve()

        # 先构造 provider：缺 API key 时在产生任何副作用（建 run 目录）之前就失败
        provider: LLMProvider = self._provider or build_provider(self._config)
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
            tool_whitelist=tool_whitelist,
            provider=provider,
            bus=bus,
            root=root,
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
            project_context=load_project_context(root, self._config.project_context_file),
            system_prompt_override=system_prompt_override,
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
            # 后台子 Agent 的生命周期跟随父 run：父 run 结束（成功 / 失败 / 取消）就取消
            background = self._task_registry.cancel_all()
            if background:
                await asyncio.gather(*background, return_exceptions=True)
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

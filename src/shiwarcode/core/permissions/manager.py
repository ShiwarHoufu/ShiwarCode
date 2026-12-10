import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from shiwarcode.core.permissions.policy import (
    DEFAULT_POLICIES,
    PermissionDecision,
    ToolPolicy,
    matches_outside_cwd,
)
from shiwarcode.core.permissions.policy import (
    evaluate as evaluate_policy,
)
from shiwarcode.core.permissions.storage import load_policy_file, save_policy_file

logger = logging.getLogger(__name__)

PermissionResponse = Literal["allow_once", "always_allow", "deny_once", "always_deny"]
_RESPONSES: frozenset[str] = frozenset(get_args(PermissionResponse))

# 需要审批时由调用方注入：发 permission.requested 事件
# 参数顺序：(tool_use_id, tool_name, params, session_id)
EventEmitter = Callable[[str, str, dict[str, Any], str], Awaitable[None]]


@dataclass
class _PendingRequest:
    future: asyncio.Future[str]
    session_id: str
    tool_name: str


class PermissionManager:
    # policies 为 None 时用内置默认策略；传入自定义表则完全替换（不想管理的工具会走 ASK）
    def __init__(
        self,
        policies: dict[str, ToolPolicy] | None = None,
        *,
        policy_file: Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self._policies: dict[str, ToolPolicy] = (
            dict(DEFAULT_POLICIES) if policies is None else dict(policies)
        )
        self._policy_file = policy_file
        # tool_name → "allow" | "deny"，启动时从 policy.toml 加载一次
        self._persistent: dict[str, str] = (
            load_policy_file(policy_file) if policy_file is not None else {}
        )
        # (session_id, tool_name) → "allow" | "deny"，只活在内存里
        self._session_always: dict[tuple[str, str], str] = {}
        # tool_use_id → 正在等审批的 Future
        self._pending: dict[str, _PendingRequest] = {}
        # 0 表示不超时
        self._timeout_s = timeout_s

    # 静态评估（不含缓存），用于测试和潜在预览
    def evaluate(self, tool_name: str, params: dict[str, Any]) -> PermissionDecision:
        policy = self._policies.get(tool_name)
        if policy is None:
            return PermissionDecision.ASK
        return evaluate_policy(tool_name, params, policy)

    # 需要 ASK 时发事件并挂起（完整 6 级检查），等客户端 respond
    async def check_and_wait(
        self,
        tool_use_id: str,
        tool_name: str,
        params: dict[str, Any],
        session_id: str,
        event_emitter: EventEmitter,
    ) -> tuple[bool, str]:
        command = str(params.get("command") or "") if tool_name == "bash" else ""
        policy = self._policies.get(tool_name)

        # Tier 1: deny_patterns，命中直接拒绝，缓存也绕不过
        if command and policy is not None:
            for pattern in policy.deny_patterns:
                if re.search(pattern, command):
                    logger.debug("permission: deny pattern hit tool=%s", tool_name)
                    return False, "auto_deny"

        # Tier 2: outside-cwd 强制 ASK，跳过所有缓存和白名单
        outside_cwd = bool(command and matches_outside_cwd(command))

        if not outside_cwd:
            # Tier 3: session always 缓存
            session_cached = self._session_always.get((session_id, tool_name))
            if session_cached is not None:
                logger.debug(
                    "permission: session cache hit tool=%s decision=%s",
                    tool_name,
                    session_cached,
                )
                return session_cached == "allow", f"auto_{session_cached}"

            # Tier 4: 持久化 always 缓存
            persistent_cached = self._persistent.get(tool_name)
            if persistent_cached is not None:
                logger.debug(
                    "permission: persistent cache hit tool=%s decision=%s",
                    tool_name,
                    persistent_cached,
                )
                return persistent_cached == "allow", f"auto_{persistent_cached}"

            # Tier 5: allow_patterns
            if command and policy is not None:
                for pattern in policy.allow_patterns:
                    if re.search(pattern, command):
                        return True, "auto_allow"

            # Tier 6: 工具默认决策
            if policy is not None:
                if policy.default == PermissionDecision.ALLOW:
                    return True, "auto_allow"
                if policy.default == PermissionDecision.DENY:
                    return False, "auto_deny"
            # policy 为 None（未登记工具）或 default == ASK → 落到审批

        loop = asyncio.get_running_loop()
        future: asyncio.Future[str] = loop.create_future()
        self._pending[tool_use_id] = _PendingRequest(
            future=future,
            session_id=session_id,
            tool_name=tool_name,
        )

        try:
            await event_emitter(tool_use_id, tool_name, params, session_id)
            if self._timeout_s > 0:
                raw = await asyncio.wait_for(future, timeout=self._timeout_s)
            else:
                raw = await future
        except TimeoutError:
            logger.info("permission: timeout tool_use_id=%s tool=%s", tool_use_id, tool_name)
            return False, "timeout"
        finally:
            # respond / timeout / run 取消都要清理，不留悬挂 Future
            self._pending.pop(tool_use_id, None)

        return self._apply_response(raw, session_id, tool_name), raw

    # 处理客户端返回的审批决策；未知 id 幂等忽略，未知决策按 deny_once 处理
    def respond(self, tool_use_id: str, decision: str) -> None:
        request = self._pending.pop(tool_use_id, None)
        if request is None:
            logger.warning("permission.respond: unknown tool_use_id=%s", tool_use_id)
            return
        if decision not in _RESPONSES:
            logger.warning(
                "permission.respond: unknown decision=%r; treating as deny_once", decision
            )
            decision = "deny_once"
        if not request.future.done():
            request.future.set_result(decision)

    # session 关闭 / 断连时，把该 session 所有挂起审批直接拒掉
    def cancel_session(self, session_id: str, reason: str = "session_closed") -> None:
        to_cancel = [
            tool_use_id
            for tool_use_id, request in self._pending.items()
            if request.session_id == session_id
        ]
        for tool_use_id in to_cancel:
            request = self._pending.pop(tool_use_id)
            if not request.future.done():
                logger.debug(
                    "permission: cancel pending tool_use_id=%s reason=%s", tool_use_id, reason
                )
                request.future.set_result("deny_once")

    # 应用审批决策：always_* 同时更新 session 与持久化缓存
    def _apply_response(self, decision: str, session_id: str, tool_name: str) -> bool:
        if decision == "allow_once":
            return True
        if decision == "deny_once":
            return False
        if decision == "always_allow":
            self._remember(session_id, tool_name, "allow")
            return True
        if decision == "always_deny":
            self._remember(session_id, tool_name, "deny")
            return False
        logger.warning("permission: unknown decision %r; treating as deny", decision)
        return False

    # 更新两级缓存；写盘失败只记日志，内存缓存仍然生效
    def _remember(self, session_id: str, tool_name: str, cached: str) -> None:
        self._session_always[(session_id, tool_name)] = cached
        self._persistent[tool_name] = cached
        if self._policy_file is None:
            logger.debug("permission: no policy file, keeping %s=%s in memory", tool_name, cached)
            return
        try:
            save_policy_file(self._persistent, self._policy_file)
        except OSError:
            logger.exception(
                "permission: failed to write policy file %s", self._policy_file
            )

import asyncio
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.permissions.manager import PermissionManager
from shiwarcode.core.permissions.policy import PermissionDecision, ToolPolicy
from shiwarcode.core.permissions.storage import load_policy_file

_Emitted = list[tuple[str, str, dict[str, Any], str]]


# 记录每次审批事件；只有需要 ASK 的调用才会触发
async def _no_event(
    tool_use_id: str, tool_name: str, params: dict[str, Any], session_id: str
) -> None:
    raise AssertionError(
        f"permission should not be requested: {tool_use_id} {tool_name} {params} {session_id}"
    )


# 发起一次 check_and_wait，并在收到审批事件后自动按给定决策回复
async def _run_with_decision(
    mgr: PermissionManager,
    tool_use_id: str,
    tool_name: str,
    params: dict[str, Any],
    session_id: str,
    decision: str,
    emitted: _Emitted,
) -> tuple[bool, str]:
    requested = asyncio.Event()

    async def emitter(uid: str, name: str, p: dict[str, Any], sid: str) -> None:
        emitted.append((uid, name, p, sid))
        requested.set()

    async def responder() -> None:
        await requested.wait()
        mgr.respond(tool_use_id, decision)

    task = asyncio.create_task(responder())
    try:
        return await mgr.check_and_wait(
            tool_use_id, tool_name, params, session_id, emitter
        )
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# ── evaluate() 委托 ──────────────────────────────────────────────────────────

# 功能：验证 evaluate 走静态策略，不依赖缓存
# 设计：直接调用 evaluate，断言内置默认值和未登记工具的兜底
def test_evaluate_delegates_to_policy() -> None:
    mgr = PermissionManager()
    assert mgr.evaluate("read_file", {"path": "x"}) == PermissionDecision.ALLOW
    assert mgr.evaluate("bash", {"command": "echo hi"}) == PermissionDecision.ASK
    assert mgr.evaluate("mystery", {}) == PermissionDecision.ASK


# 功能：验证传入自定义策略表时完全替换默认表
# 设计：空表 / 只含 bash 的表都不应回退到 DEFAULT_POLICIES
def test_custom_policies_replace_defaults() -> None:
    mgr = PermissionManager({"bash": ToolPolicy(default=PermissionDecision.ALLOW)})
    assert mgr.evaluate("bash", {"command": "echo hi"}) == PermissionDecision.ALLOW
    assert mgr.evaluate("read_file", {"path": "x"}) == PermissionDecision.ASK

    empty = PermissionManager({})
    assert empty.evaluate("read_file", {"path": "x"}) == PermissionDecision.ASK


# ── 自动放行 ─────────────────────────────────────────────────────────────────

# 功能：ALLOW 工具直接放行，不产生审批事件
# 设计：read_file 默认 ALLOW，emitter 一旦被调用就断言失败
async def test_allow_tool_emits_no_event() -> None:
    mgr = PermissionManager()
    allowed, decision = await mgr.check_and_wait(
        "t1", "read_file", {"path": "README.md"}, "s1", _no_event
    )
    assert (allowed, decision) == (True, "auto_allow")


# 功能：deny_patterns 命中时直接拒绝，不打扰用户
# 设计：自定义 bash 策略带 deny 规则，emitter 不允许被调用
async def test_deny_pattern_denies_without_asking() -> None:
    mgr = PermissionManager(
        {"bash": ToolPolicy(default=PermissionDecision.ASK, deny_patterns=[r"^rm "])}
    )
    allowed, decision = await mgr.check_and_wait(
        "t1", "bash", {"command": "rm -rf build"}, "s1", _no_event
    )
    assert (allowed, decision) == (False, "auto_deny")


# ── ASK + respond ────────────────────────────────────────────────────────────

# 功能：ASK 策略发审批事件，respond 后放行
# 设计：事件携带完整参数；在后台回复 allow_once，主协程 await 结束
async def test_ask_waits_for_respond() -> None:
    mgr = PermissionManager()
    emitted: _Emitted = []
    allowed, decision = await _run_with_decision(
        mgr, "t2", "bash", {"command": "echo hi"}, "s1", "allow_once", emitted
    )
    assert (allowed, decision) == (True, "allow_once")
    assert emitted == [("t2", "bash", {"command": "echo hi"}, "s1")]


# 功能：未登记工具走 ASK，不会因为查不到策略就崩溃
# 设计：tool_name 不在表里，回复 deny_once，断言拒绝
async def test_unknown_tool_asks() -> None:
    mgr = PermissionManager()
    emitted: _Emitted = []
    allowed, decision = await _run_with_decision(
        mgr, "t3", "mystery_tool", {"x": 1}, "s1", "deny_once", emitted
    )
    assert (allowed, decision) == (False, "deny_once")
    assert emitted == [("t3", "mystery_tool", {"x": 1}, "s1")]


# 功能：allow_once 不写缓存，第二次仍然要问
# 设计：连续两次调用都走 _run_with_decision，断言 emitter 被调用两次
async def test_allow_once_is_not_cached() -> None:
    mgr = PermissionManager()
    emitted: _Emitted = []
    first = await _run_with_decision(
        mgr, "t1", "bash", {"command": "echo hi"}, "s1", "allow_once", emitted
    )
    second = await _run_with_decision(
        mgr, "t2", "bash", {"command": "echo hi"}, "s1", "allow_once", emitted
    )
    assert first == (True, "allow_once")
    assert second == (True, "allow_once")
    assert len(emitted) == 2


# ── always 缓存 ──────────────────────────────────────────────────────────────

# 功能：always_allow 只在本 session 内生效，第二次不再问
# 设计：第一次审批，第二次用会失败的 emitter，断言走 auto_allow
async def test_always_allow_caches_for_session() -> None:
    mgr = PermissionManager()
    emitted: _Emitted = []
    first = await _run_with_decision(
        mgr, "t1", "bash", {"command": "echo hi"}, "s1", "always_allow", emitted
    )
    assert first == (True, "always_allow")

    second = await mgr.check_and_wait(
        "t2", "bash", {"command": "echo again"}, "s1", _no_event
    )
    assert second == (True, "auto_allow")
    assert len(emitted) == 1


# 功能：always_allow 落盘后，新 manager 从同一文件加载也不再问
# 设计：用 tmp_path 下的 policy.toml，第二个 manager 换一个 session_id
async def test_always_allow_persists_across_managers(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    first_mgr = PermissionManager(policy_file=path)
    emitted: _Emitted = []
    assert await _run_with_decision(
        first_mgr, "t1", "bash", {"command": "echo hi"}, "s1", "always_allow", emitted
    ) == (True, "always_allow")
    assert load_policy_file(path) == {"bash": "allow"}

    second_mgr = PermissionManager(policy_file=path)
    assert await second_mgr.check_and_wait(
        "t2", "bash", {"command": "echo hi"}, "s2", _no_event
    ) == (True, "auto_allow")


# 功能：always_deny 同时写 session 和持久化缓存
# 设计：第一次拒绝并落盘；同 session 第二次 auto_deny；新 manager 也是 auto_deny
async def test_always_deny_caches_and_persists(tmp_path: Path) -> None:
    path = tmp_path / "policy.toml"
    mgr = PermissionManager(policy_file=path)
    emitted: _Emitted = []
    assert await _run_with_decision(
        mgr, "t1", "bash", {"command": "echo hi"}, "s1", "always_deny", emitted
    ) == (False, "always_deny")
    assert await mgr.check_and_wait(
        "t2", "bash", {"command": "echo hi"}, "s1", _no_event
    ) == (False, "auto_deny")
    assert load_policy_file(path) == {"bash": "deny"}

    other = PermissionManager(policy_file=path)
    assert await other.check_and_wait(
        "t3", "bash", {"command": "echo hi"}, "s2", _no_event
    ) == (False, "auto_deny")


# 功能：policy_file=None 时 always 决策只留在内存
# 设计：不传文件，第一次 always_allow，第二次同 session 直接放行
async def test_always_without_policy_file_stays_in_memory() -> None:
    mgr = PermissionManager(policy_file=None)
    emitted: _Emitted = []
    assert await _run_with_decision(
        mgr, "t1", "bash", {"command": "echo hi"}, "s1", "always_allow", emitted
    ) == (True, "always_allow")
    assert await mgr.check_and_wait(
        "t2", "bash", {"command": "echo hi"}, "s1", _no_event
    ) == (True, "auto_allow")


# 功能：outside-cwd 命令不能被 session / persistent allow 绕过，仍然强制 ASK
# 设计：先对普通命令 always_allow（同时写两级缓存），再发 cd .. / ls ~，
#       断言两次都产生了审批事件
async def test_outside_cwd_cannot_be_bypassed_by_caches(tmp_path: Path) -> None:
    mgr = PermissionManager(policy_file=tmp_path / "policy.toml")
    emitted: _Emitted = []
    assert await _run_with_decision(
        mgr, "t1", "bash", {"command": "echo hi"}, "s1", "always_allow", emitted
    ) == (True, "always_allow")

    # session 缓存存在，但 cd .. 仍然要问
    assert await _run_with_decision(
        mgr, "t2", "bash", {"command": "cd .."}, "s1", "deny_once", emitted
    ) == (False, "deny_once")

    # 换一个 session，持久化 allow 存在，但 ls ~ 仍然要问
    assert await _run_with_decision(
        mgr, "t3", "bash", {"command": "ls ~"}, "s2", "deny_once", emitted
    ) == (False, "deny_once")

    assert len(emitted) == 3


# ── 超时 / 取消 / 异常路径 ───────────────────────────────────────────────────

# 功能：审批超时自动拒绝，并清理 pending
# 设计：timeout_s=0.05，不调用 respond，断言 (False, "timeout") 且 _pending 为空
async def test_timeout_denies_and_cleans_pending() -> None:
    mgr = PermissionManager(timeout_s=0.05)
    emitted: _Emitted = []

    async def emitter(uid: str, name: str, p: dict[str, Any], sid: str) -> None:
        emitted.append((uid, name, p, sid))

    allowed, decision = await mgr.check_and_wait(
        "t1", "bash", {"command": "echo hi"}, "s1", emitter
    )
    assert (allowed, decision) == (False, "timeout")
    assert emitted == [("t1", "bash", {"command": "echo hi"}, "s1")]
    assert mgr._pending == {}


# 功能：等待被取消时不留悬挂 Future
# 设计：timeout_s=0（不超时），等 emitter 被调用后 cancel 任务
async def test_cancelled_wait_cleans_pending() -> None:
    mgr = PermissionManager(timeout_s=0)
    requested = asyncio.Event()

    async def emitter(uid: str, name: str, p: dict[str, Any], sid: str) -> None:
        requested.set()

    task = asyncio.create_task(
        mgr.check_and_wait("t1", "bash", {"command": "echo hi"}, "s1", emitter)
    )
    await requested.wait()
    assert "t1" in mgr._pending

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert mgr._pending == {}


# 功能：未知 tool_use_id 的 respond 是幂等的
# 设计：直接调用 respond，断言不抛异常
def test_respond_unknown_id_is_ignored() -> None:
    mgr = PermissionManager()
    mgr.respond("missing", "allow_once")
    assert mgr._pending == {}


# 功能：未知决策按 deny_once 处理，不会卡住等待方
# 设计：手动启动等待，respond 一个非法值，断言结果为拒绝
async def test_respond_unknown_decision_becomes_deny() -> None:
    mgr = PermissionManager(timeout_s=0)
    requested = asyncio.Event()

    async def emitter(uid: str, name: str, p: dict[str, Any], sid: str) -> None:
        requested.set()

    task = asyncio.create_task(
        mgr.check_and_wait("t1", "bash", {"command": "echo hi"}, "s1", emitter)
    )
    await requested.wait()
    mgr.respond("t1", "maybe")
    assert await task == (False, "deny_once")


# 功能：cancel_session 只结束目标 session 的等待
# 设计：两个 session 各挂一个审批，cancel s2 后 s2 返回 deny_once，s1 仍未完成；
#       再 respond s1 的 allow_once，断言它正常放行
async def test_cancel_session_only_affects_target() -> None:
    mgr = PermissionManager(timeout_s=0)
    started = {"u1": asyncio.Event(), "u2": asyncio.Event()}

    async def emitter(uid: str, name: str, p: dict[str, Any], sid: str) -> None:
        started[uid].set()

    task1 = asyncio.create_task(
        mgr.check_and_wait("u1", "bash", {"command": "echo one"}, "s1", emitter)
    )
    task2 = asyncio.create_task(
        mgr.check_and_wait("u2", "bash", {"command": "echo two"}, "s2", emitter)
    )
    await started["u1"].wait()
    await started["u2"].wait()

    mgr.cancel_session("s2")
    assert await task2 == (False, "deny_once")
    assert not task1.done()

    mgr.respond("u1", "allow_once")
    assert await task1 == (True, "allow_once")
    assert mgr._pending == {}

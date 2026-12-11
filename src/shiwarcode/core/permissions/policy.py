import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ASK = "ask"


# 单个工具的静态策略：默认决策 + 命令级白/黑名单（目前只对 bash 生效）
@dataclass
class ToolPolicy:
    default: PermissionDecision
    allow_patterns: list[str] = field(default_factory=list)
    deny_patterns: list[str] = field(default_factory=list)


DEFAULT_POLICIES: dict[str, ToolPolicy] = {
    "bash": ToolPolicy(default=PermissionDecision.ASK),
    "write_file": ToolPolicy(default=PermissionDecision.ASK),
    "read_file": ToolPolicy(default=PermissionDecision.ALLOW),
    "list_dir": ToolPolicy(default=PermissionDecision.ALLOW),
    "note_save": ToolPolicy(default=PermissionDecision.ALLOW),
    "task_create": ToolPolicy(default=PermissionDecision.ALLOW),
    "task_update": ToolPolicy(default=PermissionDecision.ALLOW),
    "task_list": ToolPolicy(default=PermissionDecision.ALLOW),
    "task_get": ToolPolicy(default=PermissionDecision.ALLOW),
    # 派生子 Agent 给用户一次决定权；子 Agent 内部的工具仍各自审批
    "spawn_agent": ToolPolicy(default=PermissionDecision.ASK),
    # 只读查询，不会产生新的执行
    "agent_result": ToolPolicy(default=PermissionDecision.ALLOW),
}

# 未登记的工具一律走审批，新工具默认落在安全侧
_UNKNOWN_TOOL_DEFAULT = PermissionDecision.ASK

# bash 命令是否在操作 cwd 之外路径的启发式规则；命中后强制 ASK，不可被任何缓存绕过
OUTSIDE_CWD_HEURISTICS: list[str] = [
    # POSIX
    r"(^|\s)/[^\s]",                                  # /etc、/tmp
    r"(^|\s)~",                                       # ~/.ssh
    r"(^|\s)\.\.([\\/]|$|\s)",                        # ../、..\、..
    r"\$\{?HOME\b",                                   # $HOME
    r"\$\{?PWD\b",                                    # $PWD
    # Windows（bash 工具在 Windows 上走 cmd.exe）
    r"(^|\s)[A-Za-z]:[\\/]",                          # C:\、D:/
    r"(^|\s)\\\\",                                    # \\server\share
    r"%USERPROFILE%|%HOMEPATH%|%HOMEDRIVE%|%SYSTEMROOT%",
    r"\$env:(USERPROFILE|HOMEPATH|HOMEDRIVE|SYSTEMROOT)",
    # 显式切换目录
    r"(^|\s|;|&&|\|\|)cd(\s|$)",
]

# Windows 环境变量大小写不敏感，统一按忽略大小写编译
_OUTSIDE_CWD_RE: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE) for pattern in OUTSIDE_CWD_HEURISTICS
]

# 生成审批摘要时优先展示的关键字段；取不到再退化成一整段参数的截断
_PREVIEW_KEY: dict[str, str] = {
    "bash": "command",
    "read_file": "path",
    "write_file": "path",
    "list_dir": "path",
    "note_save": "content",
    "task_create": "subject",
    "task_update": "task_id",
    "task_get": "task_id",
    "spawn_agent": "description",
    "agent_result": "run_id",
}
_PREVIEW_MAX = 60


# 判断 bash 命令是否命中 outside-cwd 启发式规则
def matches_outside_cwd(command: str) -> bool:
    return any(pattern.search(command) for pattern in _OUTSIDE_CWD_RE)


# 为审批事件生成人类可读的参数摘要
def param_preview(tool_name: str, params: dict[str, Any]) -> str:
    key = _PREVIEW_KEY.get(tool_name)
    if key is not None and key in params:
        value = str(params[key])
        if len(value) > _PREVIEW_MAX:
            value = value[:_PREVIEW_MAX] + "…"
        return f"{key}={value!r}"
    snippet = str(params)
    return snippet[:_PREVIEW_MAX] + "…" if len(snippet) > _PREVIEW_MAX else snippet


# 对工具名 + 参数做静态策略评估（不含 session / 持久化缓存）
def evaluate(
    tool_name: str,
    params: dict[str, Any],
    policy: ToolPolicy | None = None,
) -> PermissionDecision:
    if policy is None:
        policy = DEFAULT_POLICIES.get(tool_name)
    if policy is None:
        return _UNKNOWN_TOOL_DEFAULT

    command = str(params.get("command") or "") if tool_name == "bash" else ""

    # Tier 1: deny_patterns，优先级最高
    if command:
        for pattern in policy.deny_patterns:
            if re.search(pattern, command):
                return PermissionDecision.DENY

    # Tier 2: outside-cwd 强制 ASK，放在 allow_patterns 之前，白名单绕不过去
    if command and matches_outside_cwd(command):
        return PermissionDecision.ASK

    # Tier 3: allow_patterns
    if command:
        for pattern in policy.allow_patterns:
            if re.search(pattern, command):
                return PermissionDecision.ALLOW

    # Tier 4: 工具默认决策
    return policy.default

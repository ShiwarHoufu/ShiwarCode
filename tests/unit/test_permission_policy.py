import pytest

from shiwarcode.core.permissions.policy import (
    DEFAULT_POLICIES,
    PermissionDecision,
    ToolPolicy,
    evaluate,
    matches_outside_cwd,
    param_preview,
)


# 每个内置工具的默认决策：写文件和 shell 要审批，其余只读或 run 内数据直接放行
@pytest.mark.parametrize(
    ("tool_name", "decision"),
    [
        ("bash", PermissionDecision.ASK),
        ("write_file", PermissionDecision.ASK),
        ("read_file", PermissionDecision.ALLOW),
        ("list_dir", PermissionDecision.ALLOW),
        ("note_save", PermissionDecision.ALLOW),
        ("task_create", PermissionDecision.ALLOW),
        ("task_update", PermissionDecision.ALLOW),
        ("task_list", PermissionDecision.ALLOW),
        ("task_get", PermissionDecision.ALLOW),
        ("spawn_agent", PermissionDecision.ASK),
        ("agent_result", PermissionDecision.ALLOW),
    ],
)
def test_default_policy(tool_name: str, decision: PermissionDecision) -> None:
    assert tool_name in DEFAULT_POLICIES
    assert evaluate(tool_name, {}) == decision


# 未登记的工具兜底为 ASK，新工具默认落在安全侧
def test_unknown_tool_defaults_to_ask() -> None:
    assert evaluate("brand_new_tool", {}) == PermissionDecision.ASK


# deny_patterns 的优先级高于 allow_patterns 和 default
def test_deny_pattern_wins_over_allow_pattern() -> None:
    policy = ToolPolicy(
        default=PermissionDecision.ASK,
        allow_patterns=[r"^git status$"],
        deny_patterns=[r"^git "],
    )
    assert evaluate("bash", {"command": "git status"}, policy) == PermissionDecision.DENY


# allow_patterns 命中时直接放行，不用审批
def test_allow_pattern() -> None:
    policy = ToolPolicy(
        default=PermissionDecision.ASK,
        allow_patterns=[r"^git status$"],
    )
    assert evaluate("bash", {"command": "git status"}, policy) == PermissionDecision.ALLOW
    assert evaluate("bash", {"command": "git push"}, policy) == PermissionDecision.ASK


# 普通命令不命中 outside-cwd，保持工具默认值
@pytest.mark.parametrize(
    "command",
    [
        "echo hello",
        "dir",
        "type a.txt",
        "python -m pytest",
        "git status",
        "echo a:b",
    ],
)
def test_plain_commands_are_not_outside_cwd(command: str) -> None:
    assert matches_outside_cwd(command) is False


# 绝对路径、家目录、父级遍历、盘符、UNC、环境变量和显式 cd 都算 outside-cwd
@pytest.mark.parametrize(
    "command",
    [
        "cat /etc/passwd",
        "ls ~",
        "cd ..",
        r"cd ..\foo",
        r"type C:\Windows\win.ini",
        "dir D:/data",
        r"dir \\server\share",
        r"type %USERPROFILE%\.ssh\id_rsa",
        r"type %userprofile%\x",
        r"dir $env:USERPROFILE",
        "cd /tmp",
        "echo hi && cd ..",
    ],
)
def test_outside_cwd_commands_are_detected(command: str) -> None:
    assert matches_outside_cwd(command) is True


# outside-cwd 命中时强制 ASK：即使工具默认放行、命令也被 allow_patterns 覆盖
def test_outside_cwd_forces_ask_even_when_patterns_allow() -> None:
    policy = ToolPolicy(
        default=PermissionDecision.ALLOW,
        allow_patterns=[r".*"],
    )
    assert evaluate("bash", {"command": "cat /etc/passwd"}, policy) == PermissionDecision.ASK
    assert evaluate("bash", {"command": "cd .. && echo hi"}, policy) == PermissionDecision.ASK


# 模式匹配只对 bash 生效，其它工具不看 command 字段
def test_patterns_only_apply_to_bash() -> None:
    policy = ToolPolicy(default=PermissionDecision.ALLOW, deny_patterns=[r".*"])
    assert evaluate("write_file", {"command": "rm -rf"}, policy) == PermissionDecision.ALLOW


# 摘要优先展示工具的关键参数
@pytest.mark.parametrize(
    ("tool_name", "params", "expected"),
    [
        ("bash", {"command": "echo hi"}, "command='echo hi'"),
        ("read_file", {"path": "a.txt"}, "path='a.txt'"),
        ("write_file", {"path": "a.txt", "content": "x"}, "path='a.txt'"),
        ("note_save", {"content": "remember"}, "content='remember'"),
        ("task_update", {"task_id": 3}, "task_id='3'"),
    ],
)
def test_param_preview_uses_key_field(
    tool_name: str, params: dict[str, object], expected: str
) -> None:
    assert param_preview(tool_name, params) == expected


# 没有关键字段时退化成整段参数的截断
def test_param_preview_falls_back_to_params_dict() -> None:
    assert param_preview("task_list", {}) == "{}"
    long = param_preview("task_list", {"a": "x" * 100})
    assert long.endswith("…")
    assert len(long) <= 61


# 超长参数只保留前缀，避免审批行被撑爆
def test_param_preview_truncates_long_values() -> None:
    command = "echo " + "a" * 100
    preview = param_preview("bash", {"command": command})
    assert preview.startswith("command='echo ")
    assert preview.endswith("…'")
    assert "a" * 100 not in preview

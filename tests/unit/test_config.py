from pathlib import Path

import pytest
from pydantic import ValidationError

from shiwarcode.core.config import Settings, TuiDisplayConfig, get_config

pytestmark = pytest.mark.usefixtures("isolated_env")


# 写一个 TOML 配置文件，并把 SHIWAR_CONFIG 指过去
def use_toml(monkeypatch: pytest.MonkeyPatch, path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv("SHIWAR_CONFIG", str(path))


# 写一个 .env 文件并返回路径
def write_env(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    # isolated_env 会注入策略 / 记忆 / 存储路径；这里要看真正的字段默认值
    monkeypatch.delenv("SHIWAR_PERMISSION_POLICY_FILE", raising=False)
    monkeypatch.delenv("SHIWAR_GLOBAL_CONTEXT_FILE", raising=False)
    monkeypatch.delenv("SHIWAR_RUNS_DIR", raising=False)
    monkeypatch.delenv("SHIWAR_SESSIONS_DIR", raising=False)
    s = Settings()
    assert s.host == "127.0.0.1"
    assert s.port == 7438
    assert s.log_level == "INFO"
    assert s.log_file == "~/.shiwar/logs/core.log"
    assert s.log_format == "text"
    assert s.max_steps == 20
    assert s.llm_model == "deepseek-flash"
    assert s.llm_context_window == 128_000
    assert s.deepseek_api_key is None
    assert s.trace_enabled is True
    assert s.trace_file == "~/.shiwar/traces/core.jsonl"
    assert s.trace_include_llm_payload is True
    assert s.permission_timeout_s == 60.0
    assert s.permission_policy_file == "~/.shiwar/policy.toml"
    assert s.compact_tool_result_limit == 8_000
    assert s.compact_tool_result_keep == 4_000
    assert s.compact_auto_threshold == 0.85
    assert s.global_context_file == "~/.shiwar/context.md"
    assert s.project_context_file == ".shiwar/context.md"
    assert s.runs_dir == "~/.shiwar/runs"
    assert s.sessions_dir == "~/.shiwar/sessions"
    assert s.allow_remote_workspace is False
    assert s.tui_show_host is True
    assert s.tui_show_session_id is True
    assert s.tui_show_usage is True
    assert s.tui_show_run_id is True
    assert s.tui_show_steps is True


def test_toml_overrides_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", 'host = "0.0.0.0"\nport = 8000\n')
    s = Settings()
    assert s.host == "0.0.0.0"
    assert s.port == 8000
    assert s.log_format == "text"  # TOML 里没写的仍用默认值


def test_dotenv_overrides_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", 'host = "0.0.0.0"\nport = 8000\n')
    env = write_env(tmp_path / ".env", "SHIWAR_PORT=9000\n")
    s = Settings(_env_file=env)
    assert s.port == 9000
    assert s.host == "0.0.0.0"  # TOML 里的其它值仍然生效


def test_env_overrides_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = write_env(tmp_path / ".env", "SHIWAR_PORT=9000\n")
    monkeypatch.setenv("SHIWAR_PORT", "9999")
    assert Settings(_env_file=env).port == 9999


def test_init_kwargs_override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_PORT", "9999")
    assert Settings(port=1234).port == 1234


def test_missing_toml_is_ignored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SHIWAR_CONFIG", str(tmp_path / "nope.toml"))
    assert Settings().port == 7438


def test_empty_config_env_uses_default_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config_dir = tmp_path / ".shiwar"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text("port = 8000\n", encoding="utf-8")
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # 让 ~ 指向 tmp_path
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SHIWAR_CONFIG", "")
    assert Settings().port == 8000


def test_unknown_toml_key_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", "unknown = 1\n")
    with pytest.raises(ValidationError):
        Settings()


def test_unknown_dotenv_key_raises(tmp_path: Path) -> None:
    env = write_env(tmp_path / ".env", "ANTHROPIC_API_KEY=sk-ant-x\n")
    with pytest.raises(ValidationError):
        Settings(_env_file=env)


# cwd 下的 .env 不再自动读取：别的项目的配置（甚至非法的 SHIWAR 值）都不影响
def test_cwd_dotenv_is_not_read_automatically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    write_env(
        tmp_path / ".env",
        "ANTHROPIC_API_KEY=sk-ant-x\nSHIWAR_PORT=9999\nSHIWAR_MAX_STEPS=abc\n",
    )
    s = Settings()
    assert s.port == 7438
    assert s.max_steps == 20


# 显式设置 SHIWAR_ENV_FILE 后才读取；文件里的非 SHIWAR 键被忽略
def test_shivar_env_file_is_read_when_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = write_env(
        tmp_path / "custom.env",
        "SHIWAR_PORT=9001\nANTHROPIC_API_KEY=sk-ant-x\n",
    )
    monkeypatch.setenv("SHIWAR_ENV_FILE", str(env))
    assert Settings().port == 9001


# 显式指定的 .env 里，拼错的 SHIWAR_* 仍然报错
def test_shivar_env_file_rejects_unknown_shivar_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = write_env(tmp_path / "custom.env", "SHIWAR_PORTT=9001\n")
    monkeypatch.setenv("SHIWAR_ENV_FILE", str(env))
    with pytest.raises(ValidationError):
        Settings()


def test_unknown_env_var_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_UNKNOWN", "x")
    monkeypatch.setenv("TOTALLY_UNRELATED", "y")
    assert Settings().port == 7438


def test_invalid_port_type_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_PORT", "abc")
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("value", ["0", "70000"])
def test_port_out_of_range_raises(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("SHIWAR_PORT", value)
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_log_level_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_LOG_LEVEL", "TRACE")
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_log_format_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_LOG_FORMAT", "xml")
    with pytest.raises(ValidationError):
        Settings()


def test_empty_log_file_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_LOG_FILE", "")
    assert Settings().log_file == ""


def test_llm_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_MAX_STEPS", "5")
    monkeypatch.setenv("SHIWAR_LLM_MODEL", "deepseek-v4-pro")
    monkeypatch.setenv("SHIWAR_DEEPSEEK_API_KEY", "sk-test")
    s = Settings()
    assert s.max_steps == 5
    assert s.llm_model == "deepseek-v4-pro"
    assert s.deepseek_api_key is not None
    assert s.deepseek_api_key.get_secret_value() == "sk-test"
    assert "sk-test" not in repr(s)  # 密钥不会随配置打印出来


def test_llm_settings_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    toml = 'max_steps = 5\nllm_model = "deepseek-v4-pro"\n'
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert s.max_steps == 5
    assert s.llm_model == "deepseek-v4-pro"


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_invalid_max_steps_raises(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("SHIWAR_MAX_STEPS", value)
    with pytest.raises(ValidationError):
        Settings()


def test_llm_context_window_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_LLM_CONTEXT_WINDOW", "64000")
    assert Settings().llm_context_window == 64_000


def test_llm_context_window_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", "llm_context_window = 32000\n")
    assert Settings().llm_context_window == 32_000


@pytest.mark.parametrize("value", ["0", "-1", "999", "abc"])
def test_invalid_llm_context_window_raises(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SHIWAR_LLM_CONTEXT_WINDOW", value)
    with pytest.raises(ValidationError):
        Settings()


def test_trace_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_TRACE_ENABLED", "false")
    monkeypatch.setenv("SHIWAR_TRACE_FILE", "/tmp/x.jsonl")
    monkeypatch.setenv("SHIWAR_TRACE_INCLUDE_LLM_PAYLOAD", "no")
    s = Settings()
    assert s.trace_enabled is False
    assert s.trace_file == "/tmp/x.jsonl"
    assert s.trace_include_llm_payload is False


def test_trace_settings_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    toml = 'trace_enabled = false\ntrace_file = "traces/a.jsonl"\n'
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert s.trace_enabled is False
    assert s.trace_file == "traces/a.jsonl"
    assert s.trace_include_llm_payload is True  # TOML 里没写的仍用默认值


def test_invalid_trace_enabled_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_TRACE_ENABLED", "maybe")
    with pytest.raises(ValidationError):
        Settings()


def test_permission_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_PERMISSION_TIMEOUT_S", "2.5")
    monkeypatch.setenv("SHIWAR_PERMISSION_POLICY_FILE", "/tmp/policy.toml")
    s = Settings()
    assert s.permission_timeout_s == 2.5
    assert s.permission_policy_file == "/tmp/policy.toml"


def test_permission_settings_from_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 环境变量优先级高于 TOML；先清掉 isolated_env 注入的值
    monkeypatch.delenv("SHIWAR_PERMISSION_POLICY_FILE", raising=False)
    toml = 'permission_timeout_s = 1.5\npermission_policy_file = "policy.toml"\n'
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert s.permission_timeout_s == 1.5
    assert s.permission_policy_file == "policy.toml"


def test_permission_timeout_zero_means_no_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_PERMISSION_TIMEOUT_S", "0")
    assert Settings().permission_timeout_s == 0.0


@pytest.mark.parametrize("value", ["-1", "abc"])
def test_invalid_permission_timeout_raises(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SHIWAR_PERMISSION_TIMEOUT_S", value)
    with pytest.raises(ValidationError):
        Settings()


def test_compact_tool_budget_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_COMPACT_TOOL_RESULT_LIMIT", "2000")
    monkeypatch.setenv("SHIWAR_COMPACT_TOOL_RESULT_KEEP", "500")
    s = Settings()
    assert s.compact_tool_result_limit == 2_000
    assert s.compact_tool_result_keep == 500


def test_compact_tool_budget_from_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    toml = "compact_tool_result_limit = 2000\ncompact_tool_result_keep = 500\n"
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert s.compact_tool_result_limit == 2_000
    assert s.compact_tool_result_keep == 500


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SHIWAR_COMPACT_TOOL_RESULT_LIMIT", "0"),
        ("SHIWAR_COMPACT_TOOL_RESULT_LIMIT", "-1"),
        ("SHIWAR_COMPACT_TOOL_RESULT_LIMIT", "abc"),
        ("SHIWAR_COMPACT_TOOL_RESULT_KEEP", "0"),
        ("SHIWAR_COMPACT_TOOL_RESULT_KEEP", "abc"),
    ],
)
def test_invalid_compact_tool_budget_raises(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_compact_auto_threshold_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_COMPACT_AUTO_THRESHOLD", "0.6")
    assert Settings().compact_auto_threshold == 0.6


def test_compact_auto_threshold_from_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", "compact_auto_threshold = 0.7\n")
    assert Settings().compact_auto_threshold == 0.7


def test_compact_auto_threshold_zero_disables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_COMPACT_AUTO_THRESHOLD", "0")
    assert Settings().compact_auto_threshold == 0.0


@pytest.mark.parametrize("value", ["-0.1", "1.1", "abc"])
def test_invalid_compact_auto_threshold_raises(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SHIWAR_COMPACT_AUTO_THRESHOLD", value)
    with pytest.raises(ValidationError):
        Settings()


def test_allow_remote_workspace_can_be_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_ALLOW_REMOTE_WORKSPACE", "true")
    assert Settings().allow_remote_workspace is True


def test_allow_remote_workspace_rejects_non_bool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_ALLOW_REMOTE_WORKSPACE", "maybe")
    with pytest.raises(ValidationError):
        Settings()


def test_storage_dirs_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_RUNS_DIR", "/tmp/my-runs")
    monkeypatch.setenv("SHIWAR_SESSIONS_DIR", "/tmp/my-sessions")
    s = Settings()
    assert s.runs_dir == "/tmp/my-runs"
    assert s.sessions_dir == "/tmp/my-sessions"


def test_storage_dirs_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SHIWAR_RUNS_DIR", raising=False)
    monkeypatch.delenv("SHIWAR_SESSIONS_DIR", raising=False)
    toml = 'runs_dir = "runs-here"\nsessions_dir = "sessions-here"\n'
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert s.runs_dir == "runs-here"
    assert s.sessions_dir == "sessions-here"


def test_memory_files_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_GLOBAL_CONTEXT_FILE", "/tmp/global.md")
    monkeypatch.setenv("SHIWAR_PROJECT_CONTEXT_FILE", "./project.md")
    s = Settings()
    assert s.global_context_file == "/tmp/global.md"
    assert s.project_context_file == "./project.md"


def test_memory_files_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # 环境变量优先级高于 TOML；先清掉 isolated_env 注入的值
    monkeypatch.delenv("SHIWAR_GLOBAL_CONTEXT_FILE", raising=False)
    monkeypatch.delenv("SHIWAR_PROJECT_CONTEXT_FILE", raising=False)
    toml = 'global_context_file = "g.md"\nproject_context_file = "p.md"\n'
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert s.global_context_file == "g.md"
    assert s.project_context_file == "p.md"


def test_memory_file_paths_can_be_disabled_with_empty_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHIWAR_GLOBAL_CONTEXT_FILE", "")
    monkeypatch.setenv("SHIWAR_PROJECT_CONTEXT_FILE", "")
    s = Settings()
    assert s.global_context_file == ""
    assert s.project_context_file == ""


def test_get_config_returns_settings() -> None:
    assert get_config().port == 7438


def test_get_config_exits_on_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_PORT", "abc")
    with pytest.raises(SystemExit) as excinfo:
        get_config()
    assert "Config error" in str(excinfo.value)


def test_get_config_exits_on_bad_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", "port = \n")
    with pytest.raises(SystemExit) as excinfo:
        get_config()
    assert "Config error" in str(excinfo.value)


def test_mcp_servers_default_empty() -> None:
    assert Settings().mcp_servers == []


def test_llm_thinking_budget_default() -> None:
    assert Settings().llm_thinking_budget == 1024


# 显式设 0 可以关闭 thinking
def test_llm_thinking_budget_can_be_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_LLM_THINKING_BUDGET", "0")
    assert Settings().llm_thinking_budget == 0


def test_mcp_servers_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    toml = """
[[mcp_servers]]
name = "filesystem"
transport = "stdio"
command = "npx"
args = ["-y", "server-filesystem"]
env = { TOKEN = "x" }

[[mcp_servers]]
name = "local"
transport = "tcp"
host = "127.0.0.1"
port = 3100
"""
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    s = Settings()
    assert len(s.mcp_servers) == 2

    fs = s.mcp_servers[0]
    assert fs.name == "filesystem"
    assert fs.transport == "stdio"
    assert fs.command == "npx"
    assert fs.args == ["-y", "server-filesystem"]
    assert fs.env == {"TOKEN": "x"}

    local = s.mcp_servers[1]
    assert local.transport == "tcp"
    assert local.host == "127.0.0.1"
    assert local.port == 3100
    assert local.command == ""


def test_mcp_servers_from_env_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "SHIWAR_MCP_SERVERS",
        '[{"name": "fs", "command": "python", "args": ["server.py"]}]',
    )
    servers = Settings().mcp_servers
    assert len(servers) == 1
    assert servers[0].name == "fs"
    assert servers[0].command == "python"
    assert servers[0].args == ["server.py"]


def test_mcp_server_tcp_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_MCP_SERVERS", '[{"name": "x", "transport": "tcp"}]')
    server = Settings().mcp_servers[0]
    assert server.host == "localhost"
    assert server.port == 3000


def test_mcp_server_stdio_requires_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_MCP_SERVERS", '[{"name": "x", "transport": "stdio"}]')
    with pytest.raises(ValidationError, match="requires 'command'"):
        Settings()


def test_mcp_server_duplicate_name_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "SHIWAR_MCP_SERVERS",
        '[{"name": "x", "command": "a"}, {"name": "x", "command": "b"}]',
    )
    with pytest.raises(ValidationError, match="duplicated"):
        Settings()


@pytest.mark.parametrize("transport", ["http", "sse"])
def test_mcp_server_invalid_transport_raises(
    monkeypatch: pytest.MonkeyPatch, transport: str
) -> None:
    monkeypatch.setenv(
        "SHIWAR_MCP_SERVERS",
        f'[{{"name": "x", "transport": "{transport}", "command": "a"}}]',
    )
    with pytest.raises(ValidationError):
        Settings()


def test_mcp_server_unknown_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "SHIWAR_MCP_SERVERS",
        '[{"name": "x", "command": "a", "bogus": 1}]',
    )
    with pytest.raises(ValidationError):
        Settings()


def test_mcp_server_invalid_name_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_MCP_SERVERS", '[{"name": "bad name", "command": "a"}]')
    with pytest.raises(ValidationError):
        Settings()


def test_mcp_server_invalid_port_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "SHIWAR_MCP_SERVERS",
        '[{"name": "x", "transport": "tcp", "port": 70000}]',
    )
    with pytest.raises(ValidationError):
        Settings()


def test_tui_display_defaults_to_everything_visible() -> None:
    assert Settings().tui_display() == TuiDisplayConfig()


def test_tui_display_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_TUI_SHOW_HOST", "false")
    monkeypatch.setenv("SHIWAR_TUI_SHOW_SESSION_ID", "false")
    monkeypatch.setenv("SHIWAR_TUI_SHOW_USAGE", "false")
    monkeypatch.setenv("SHIWAR_TUI_SHOW_RUN_ID", "false")
    monkeypatch.setenv("SHIWAR_TUI_SHOW_STEPS", "false")
    assert Settings().tui_display() == TuiDisplayConfig(
        show_host=False,
        show_session_id=False,
        show_usage=False,
        show_run_id=False,
        show_steps=False,
    )


def test_tui_display_from_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    toml = """
tui_show_host = false
tui_show_session_id = false
tui_show_usage = false
tui_show_run_id = false
tui_show_steps = false
"""
    use_toml(monkeypatch, tmp_path / "config.toml", toml)
    assert Settings().tui_display() == TuiDisplayConfig(
        show_host=False,
        show_session_id=False,
        show_usage=False,
        show_run_id=False,
        show_steps=False,
    )


@pytest.mark.parametrize("value", ["maybe", "not-bool", ""])
def test_invalid_tui_display_flag_raises(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SHIWAR_TUI_SHOW_USAGE", value)
    with pytest.raises(ValidationError):
        Settings()


def test_llm_thinking_budget_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHIWAR_LLM_THINKING_BUDGET", "2048")
    assert Settings().llm_thinking_budget == 2048


def test_llm_thinking_budget_from_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    use_toml(monkeypatch, tmp_path / "config.toml", "llm_thinking_budget = 1024\n")
    assert Settings().llm_thinking_budget == 1024


@pytest.mark.parametrize("value", ["-1", "8192", "abc"])
def test_invalid_llm_thinking_budget_raises(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("SHIWAR_LLM_THINKING_BUDGET", value)
    with pytest.raises(ValidationError):
        Settings()

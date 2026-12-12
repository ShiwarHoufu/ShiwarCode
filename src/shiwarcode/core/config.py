import os
import tomllib
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

_DEFAULT_CONFIG_PATH = "~/.shiwar/config.toml"


# 单个 MCP server 的配置；stdio 与 tcp 共用一个模型，按 transport 取对应字段
class McpServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    transport: Literal["stdio", "tcp"] = "stdio"
    command: str = ""  # stdio 专用：可执行文件路径
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    host: str = "localhost"  # tcp 专用
    port: int = Field(default=3000, ge=1, le=65535)

    # stdio 必须有可执行命令；把校验放在模型上，直接构造 config 也能拦住
    @model_validator(mode="after")
    def _check_transport(self) -> Self:
        if self.transport == "stdio" and not self.command.strip():
            raise ValueError("stdio transport requires 'command'")
        return self


# TUI 显示开关；默认全部开启，保证原有行为不变
class TuiDisplayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    show_host: bool = True  # 顶部状态栏里的 host:port
    show_session_id: bool = True  # 顶部状态栏里的 session id
    show_usage: bool = True  # usage 行 + 状态栏的 ctx 占用率
    show_run_id: bool = True  # run / subagent 的 id
    show_steps: bool = True  # step 行以及 run 结束时的步数


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHIWAR_",
        # 不自动读取 cwd 下的 .env：需要时用 SHIWAR_ENV_FILE 显式指定。
        env_file=None,
        extra="forbid",  # TOML / 显式指定的 .env 里出现未定义键直接报错
    )

    host: str = "127.0.0.1"
    port: int = Field(default=7438, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: str = "~/.shiwar/logs/core.log"  # 留空则只输出 stderr
    log_format: Literal["text", "json"] = "text"

    # ---- 工作区 / 安全 ----
    # 允许非 loopback 客户端指定 workspace_root；默认关闭（任意 root = 任意读写）
    allow_remote_workspace: bool = False

    # ---- Agent 循环与 LLM ----
    max_steps: int = Field(default=20, ge=1)  # 单次 run 最多循环多少步
    llm_model: str = "deepseek-flash"  # DeepSeek 模型名，也可用 deepseek-v4-pro
    deepseek_api_key: SecretStr | None = None  # 不设则无法调用 LLM，provider 构造时会报错
    # 模型上下文窗口大小
    llm_context_window: int = Field(default=128_000, ge=1_000)
    # extended thinking 的预算；0 = 关闭。必须小于 max_tokens（provider 里固定 8192）
    llm_thinking_budget: int = Field(default=1024, ge=0, lt=8192)

    # ---- trace（系统级统一时间线，调试用）----
    trace_enabled: bool = True
    trace_file: str = "~/.shiwar/traces/core.jsonl"
    # 关掉后 LLM 层只记条数 / stop_reason / usage，不记完整 messages 和工具结果
    trace_include_llm_payload: bool = True

    # ---- 工具权限审批 ----
    permission_timeout_s: float = Field(default=60.0, ge=0)  # 0 = 不超时
    permission_policy_file: str = "~/.shiwar/policy.toml"

    # ---- 上下文预算与压缩 ----
    compact_tool_result_limit: int = Field(default=8_000, ge=1)  # 超过则截断
    compact_tool_result_keep: int = Field(default=4_000, ge=1)  # 截断后保留的前缀
    compact_auto_threshold: float = Field(default=0.85, ge=0.0, le=1.0)  # 0 = 关闭自动压缩

    # ---- 存储路径（daemon 全局，与客户端工作目录无关）----
    runs_dir: str = "~/.shiwar/runs"  # 每次 run 的事件、任务、摘要产物
    sessions_dir: str = "~/.shiwar/sessions"  # 会话的 meta / thread / notes

    # ---- 分层记忆 ----
    global_context_file: str = "~/.shiwar/context.md"  # 全局记忆：跨项目、跨会话
    project_context_file: str = ".shiwar/context.md"  # 项目记忆：相对当前工作目录

    # ---- MCP ----
    # TOML 里用 [[mcp_servers]] 数组表；环境变量 SHIWAR_MCP_SERVERS 传 JSON 数组
    mcp_servers: list[McpServerConfig] = Field(default_factory=list)

    # ---- TUI 显示 ----
    # 界面默认展示全部信息；关掉某项后对应内容不再渲染
    tui_show_host: bool = True
    tui_show_session_id: bool = True
    tui_show_usage: bool = True
    tui_show_run_id: bool = True
    tui_show_steps: bool = True

    # 跨字段校验：MCP server 名唯一
    @model_validator(mode="after")
    def _validate_mcp_servers(self) -> Self:
        seen: set[str] = set()
        for i, server in enumerate(self.mcp_servers):
            if server.name in seen:
                raise ValueError(f"mcp_servers[{i}].name duplicated: {server.name}")
            seen.add(server.name)
        return self

    # 把扁平配置打包成 TUI 使用的显示开关，界面代码不用依赖整个 Settings
    def tui_display(self) -> TuiDisplayConfig:
        return TuiDisplayConfig(
            show_host=self.tui_show_host,
            show_session_id=self.tui_show_session_id,
            show_usage=self.tui_show_usage,
            show_run_id=self.tui_show_run_id,
            show_steps=self.tui_show_steps,
        )

    # 声明配置来源优先级：构造参数 > 环境变量 > .env（显式指定时）> TOML > 字段默认值
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        config_path = Path(os.environ.get("SHIWAR_CONFIG") or _DEFAULT_CONFIG_PATH).expanduser()
        toml_settings = TomlConfigSettingsSource(settings_cls, toml_file=config_path)

        # .env 只在两种情况下读取：
        # 调用方显式传 _env_file（测试 / 库用法），或用户设置 SHIWAR_ENV_FILE。
        env_file = os.environ.get("SHIWAR_ENV_FILE")
        explicit_env_file = (
            dotenv_settings.env_file
            if isinstance(dotenv_settings, DotEnvSettingsSource)
            else None
        )
        if env_file and explicit_env_file is None:
            dotenv_settings = DotEnvSettingsSource(
                settings_cls,
                env_file=Path(env_file).expanduser(),
                dotenv_filtering="match_prefix",
            )
        return init_settings, env_settings, dotenv_settings, toml_settings


# 加载配置；TOML 解析失败或字段校验失败时以清晰信息退出进程
def get_config() -> Settings:
    try:
        return Settings()
    except (ValidationError, tomllib.TOMLDecodeError) as e:
        raise SystemExit(f"Config error: {e}") from e

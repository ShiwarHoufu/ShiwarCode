import os
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, ValidationError
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

_DEFAULT_CONFIG_PATH = "~/.shiwar/config.toml"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SHIWAR_",  # .env 里的键同样要带前缀
        env_file=".env",
        extra="forbid",  # TOML / .env 里的未知键直接报错
    )

    host: str = "127.0.0.1"
    port: int = Field(default=7438, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_file: str = "~/.shiwar/logs/core.log"  # 留空则只输出 stderr
    log_format: Literal["text", "json"] = "text"

    # ---- Agent 循环与 LLM ----
    max_steps: int = Field(default=20, ge=1)  # 单次 run 最多循环多少步
    llm_model: str = "deepseek-flash"  # DeepSeek 模型名，也可用 deepseek-v4-pro
    deepseek_api_key: SecretStr | None = None  # 不设则无法调用 LLM，provider 构造时会报错
    # 模型上下文窗口大小，用于把 usage 换算成上下文占用率（context_pct）
    llm_context_window: int = Field(default=128_000, ge=1_000)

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

    # ---- 分层记忆 ----
    global_context_file: str = "~/.shiwar/context.md"  # 全局记忆：跨项目、跨会话
    project_context_file: str = ".shiwar/context.md"  # 项目记忆：相对当前工作目录

    # 声明配置来源优先级：构造参数 > 环境变量 > .env > TOML > 字段默认值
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
        return init_settings, env_settings, dotenv_settings, toml_settings


# 加载配置；TOML 解析失败或字段校验失败时以清晰信息退出进程
def get_config() -> Settings:
    try:
        return Settings()
    except (ValidationError, tomllib.TOMLDecodeError) as e:
        raise SystemExit(f"Config error: {e}") from e

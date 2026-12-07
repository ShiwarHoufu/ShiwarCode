import json
import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any

from shiwarcode.core.config import Settings

_TEXT_FMT = 'level=%(levelname)s ts=%(asctime)s source=%(name)s msg="%(message)s"'
_DATE_FMT = "%Y-%m-%dT%H:%M:%S"
_MAX_BYTES = 10 * 1024 * 1024  # 单个日志文件上限 10 MB
_BACKUP_COUNT = 5  # 保留的滚动文件数


class _JsonFormatter(logging.Formatter):
    # 把一条日志记录序列化成一行合法的 JSON，异常栈也放进 JSON 里
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "ts": self.formatTime(record, self.datefmt),
            "source": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


# 根据配置初始化 root logger：设置级别与格式，并挂载 stderr 和可选的滚动文件 handler
def setup_logging(config: Settings) -> None:
    formatter: logging.Formatter
    if config.log_format == "json":
        formatter = _JsonFormatter(datefmt=_DATE_FMT)
    else:
        formatter = logging.Formatter(_TEXT_FMT, datefmt=_DATE_FMT)

    root = logging.getLogger()
    root.setLevel(config.log_level)
    root.handlers.clear()

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(formatter)
    root.addHandler(stderr_handler)

    if config.log_file:
        log_path = Path(config.log_file).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # HTTP 客户端每次请求都会打一条 INFO 日志，对 CLI 来说只是噪音
    logging.getLogger("httpx2").setLevel(logging.WARNING)

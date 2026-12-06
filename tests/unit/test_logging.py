import json
import logging
import logging.handlers
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from shiwarcode.core.config import Settings
from shiwarcode.core.logging_setup import setup_logging

pytestmark = pytest.mark.usefixtures("isolated_env")

_TEXT_LINE = re.compile(
    r'^level=WARNING ts=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2} source=test msg="hello"$'
)


# setup_logging 会改 root logger 的 handlers 和级别，用完要还原，避免影响其它测试
@pytest.fixture(autouse=True)
def restore_root_logger() -> Iterator[None]:
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    yield
    for handler in root.handlers:
        handler.close()
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def test_text_format_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(Settings(log_file=""))
    logging.getLogger("test").warning("hello")
    assert _TEXT_LINE.match(capsys.readouterr().err.strip())


def test_text_format_appends_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(Settings(log_file=""))
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("test").exception("failed")
    err = capsys.readouterr().err
    assert 'msg="failed"' in err
    assert "Traceback (most recent call last)" in err
    assert "ValueError: boom" in err


def test_json_format_is_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(Settings(log_file="", log_format="json"))
    logging.getLogger("test").error('say "hi"')
    payload = json.loads(capsys.readouterr().err)
    assert payload["level"] == "ERROR"
    assert payload["source"] == "test"
    assert payload["msg"] == 'say "hi"'
    assert "ts" in payload


def test_json_format_includes_exception(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(Settings(log_file="", log_format="json"))
    try:
        raise ValueError("boom")
    except ValueError:
        logging.getLogger("test").exception("failed")
    payload = json.loads(capsys.readouterr().err)
    assert "ValueError: boom" in payload["exc"]


def test_file_handler_writes_and_creates_parent_dir(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "core.log"
    setup_logging(Settings(log_file=str(log_path)))
    logging.getLogger("test").info("to file")
    assert "to file" in log_path.read_text(encoding="utf-8")

    handlers = logging.getLogger().handlers
    assert [type(h) for h in handlers] == [
        logging.StreamHandler,
        logging.handlers.RotatingFileHandler,
    ]
    file_handler = handlers[1]
    assert isinstance(file_handler, logging.handlers.RotatingFileHandler)
    assert file_handler.maxBytes == 10 * 1024 * 1024
    assert file_handler.backupCount == 5


def test_empty_log_file_only_stderr_handler() -> None:
    setup_logging(Settings(log_file=""))
    assert [type(h) for h in logging.getLogger().handlers] == [logging.StreamHandler]


def test_repeated_calls_do_not_duplicate_handlers() -> None:
    setup_logging(Settings(log_file=""))
    setup_logging(Settings(log_file=""))
    assert len(logging.getLogger().handlers) == 1


def test_level_filters_messages(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging(Settings(log_file="", log_level="WARNING"))
    logger = logging.getLogger("test")
    logger.info("hidden")
    logger.error("shown")
    err = capsys.readouterr().err
    assert "hidden" not in err
    assert "shown" in err


def test_tilde_in_log_file_is_expanded(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # 让 ~ 指向 tmp_path
    monkeypatch.setenv("HOME", str(tmp_path))
    setup_logging(Settings(log_file="~/logs/core.log"))
    logging.getLogger("test").info("tilde")
    assert "tilde" in (tmp_path / "logs" / "core.log").read_text(encoding="utf-8")

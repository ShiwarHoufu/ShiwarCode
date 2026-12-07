import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.config import get_config
from shiwarcode.core.runner import AgentRunner

pytestmark = pytest.mark.integration

MAGIC_NUMBER = "7391"


# 打真实 DeepSeek API 的端到端测试：goal → 工具调用 → events.jsonl
async def test_run_reads_a_file_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = get_config()  # 必须在 chdir 之前读：.env 在仓库根目录
    if not (config.deepseek_api_key and config.deepseek_api_key.get_secret_value()):
        pytest.skip("SHIWAR_DEEPSEEK_API_KEY not set")
    config = config.model_copy(update={"max_steps": 5})

    (tmp_path / "sample.txt").write_text(
        f"# Test Document\n\nThe magic number mentioned in this file is {MAGIC_NUMBER}.\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)  # read_file 的路径相对当前工作目录

    runs_dir = tmp_path / "runs"
    await AgentRunner(config, runs_dir=runs_dir).run(
        "Use the read_file tool to read the file 'sample.txt' "
        "and report the magic number it mentions."
    )

    files = list(runs_dir.rglob("events.jsonl"))
    assert len(files) == 1, "expected exactly one events.jsonl"
    events: list[dict[str, Any]] = [
        json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines() if line
    ]
    types = [e["type"] for e in events]

    assert types[0] == "run.started"
    assert types[-1] == "run.finished"
    assert "step.started" in types
    assert "tool.call_started" in types
    assert "tool.call_finished" in types
    assert "llm.usage" in types

    finished = events[-1]
    assert finished["status"] == "success", f"run failed: reason={finished['reason']!r}"

    tool_starts = [e for e in events if e["type"] == "tool.call_started"]
    assert any(e["tool_name"] == "read_file" for e in tool_starts)

    run_id = events[0]["run_id"]
    assert all(e["run_id"] == run_id for e in events)

    # 模型最终的回答由 llm.token 事件拼出来，里面应当有文件里的数字
    answer = "".join(e["token"] for e in events if e["type"] == "llm.token")
    assert MAGIC_NUMBER in answer

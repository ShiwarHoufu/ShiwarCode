import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from shiwarcode.core.app import CoreApp
from shiwarcode.core.bus.events import StepStartedEvent
from tests.conftest import core_app_config

pytestmark = pytest.mark.usefixtures("isolated_env")


# 假的连接 writer：write 记下来，drain 一直等到 released 被置位
class _GatedWriter:
    def __init__(self) -> None:
        self.written: list[dict[str, Any]] = []
        self.released = asyncio.Event()

    def write(self, data: bytes) -> None:
        self.written.append(json.loads(data))

    async def drain(self) -> None:
        await self.released.wait()


# 在 runs/r1/events.jsonl 里写若干条 step.started 历史事件
def _write_history(tmp_path: Path, *steps: int) -> None:
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "events.jsonl").write_text(
        "".join(
            StepStartedEvent(run_id="r1", step=step).model_dump_json() + "\n" for step in steps
        ),
        encoding="utf-8",
    )


# 回放和实时订阅之间不留空窗：handler 写出回放内容时卡住，这期间产生的事件也必须收到
async def test_event_published_during_replay_is_not_lost(tmp_path: Path) -> None:
    _write_history(tmp_path, 1, 2)
    app = CoreApp(core_app_config(7438))  # 只测 handler，不启动服务器，端口用不上
    writer = _GatedWriter()

    task = asyncio.create_task(
        app._subscribe_handler(
            {"type": "event.subscribe", "topics": ["step.*"], "replay_from_run": "r1"},
            writer,  # type: ignore[arg-type]
        )
    )
    await asyncio.sleep(0)  # handler 一路跑到 drain 才让出控制权
    assert [msg["event"]["step"] for msg in writer.written] == [1, 2]

    publish = asyncio.create_task(app._bus.publish(StepStartedEvent(run_id="r1", step=3)))
    writer.released.set()
    result = await task
    await publish

    assert result.replayed_count == 2
    # 如果先 drain 再注册订阅，step 3 会落进空窗里收不到
    assert [msg["event"]["step"] for msg in writer.written] == [1, 2, 3]

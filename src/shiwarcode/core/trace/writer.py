import asyncio
import logging
from pathlib import Path
from typing import IO

from shiwarcode.core.trace.record import TraceRecord

logger = logging.getLogger(__name__)


class TraceWriter:
    # 初始化 TraceWriter；文件只在 start() 里创建，目录不存在则自动创建
    def __init__(self, path: Path) -> None:
        self._path = path
        self._queue: asyncio.Queue[TraceRecord] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._file: IO[str] | None = None

    # 创建目录、打开文件、启动后台 drain task
    async def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path, "a", encoding="utf-8", newline="\n")
        self._task = asyncio.create_task(self._drain())

    # 等队列写完再停：否则停机时最后几条记录会丢
    async def stop(self) -> None:
        await self._queue.join()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._file is not None:
            self._file.close()
            self._file = None

    # 非阻塞地入队；可以在任何地方调用（包括同步代码里）
    def emit(self, record: TraceRecord) -> None:
        self._queue.put_nowait(record)

    # 持续从队列取记录追加写文件；每条写完都 flush，进程崩了也留得下已写的部分
    async def _drain(self) -> None:
        assert self._file is not None
        while True:
            record = await self._queue.get()
            try:
                self._file.write(record.model_dump_json() + "\n")
                self._file.flush()
            except (OSError, ValueError) as e:
                logger.error("TraceWriter: failed to write record: %s", e)
            finally:
                self._queue.task_done()

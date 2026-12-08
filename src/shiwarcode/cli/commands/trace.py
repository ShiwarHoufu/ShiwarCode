import json
import sys
import time
from pathlib import Path

from shiwarcode.cli.console import use_utf8_output
from shiwarcode.core.config import Settings
from shiwarcode.core.trace.record import TraceRecord

_COLORS = {
    "CLIENT→CORE": "\033[36m",
    "CORE→CLIENT": "\033[33m",
    "CORE": "\033[32m",
    "CORE→LLM": "\033[35m",
    "LLM→CORE": "\033[34m",
}
_RESET = "\033[0m"
_BOLD = "\033[1m"
_POLL_INTERVAL = 0.05  # --follow 时轮询新行的间隔


# shiwar trace 子命令：读 trace 文件，按 run_id / layer / direction 过滤后展示
def cmd_trace(
    run_id: str | None,
    config: Settings,
    *,
    layer: str | None = None,
    direction: str | None = None,
    raw: bool = False,
    follow: bool = False,
) -> None:
    use_utf8_output()
    trace_path = Path(config.trace_file).expanduser()
    if not trace_path.exists():
        print(f"trace file not found: {trace_path}", file=sys.stderr)
        sys.exit(1)

    # 过滤条件对"已有内容"和"跟随到的新行"是同一套
    def emit(line: str) -> None:
        _process_line(line.strip(), run_id=run_id, layer=layer, direction=direction, raw=raw)

    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            emit(line)

        if not follow:
            return

        # 先跳到末尾，只看之后追加的记录
        f.seek(0, 2)
        while True:
            line = f.readline()
            if line:
                emit(line)
            else:
                time.sleep(_POLL_INTERVAL)


# 解析单行并按过滤条件决定是否输出；坏行（JSON 不合法 / 字段不对）静默跳过
def _process_line(
    line: str,
    *,
    run_id: str | None,
    layer: str | None,
    direction: str | None,
    raw: bool,
) -> None:
    if not line:
        return
    try:
        record = TraceRecord.model_validate(json.loads(line))
    except ValueError:  # JSONDecodeError / ValidationError 都是 ValueError
        return

    if run_id is not None and record.run_id != run_id:
        return
    if layer is not None and record.layer != layer:
        return
    if direction is not None and record.direction != direction:
        return

    print(line if raw else _format_record(record))


# 把一条记录格式化成「时间 方向 类别 摘要」的单行彩色文本
def _format_record(record: TraceRecord) -> str:
    color = _COLORS.get(record.direction, "")
    # 记录里存的是 UTC；转成本地时间
    ts = record.ts.astimezone().strftime("%H:%M:%S.%f")[:-3]
    direction = f"{color}{_BOLD}{record.direction:<14}{_RESET}"
    kind = f"{record.kind:<13}"

    parts: list[str] = []
    if record.run_id:
        parts.append(f"run={record.run_id[:8]}")
    if record.step is not None:
        parts.append(f"step={record.step}")
    parts.append(_summarize(record))
    return f"{ts}  {direction}  {kind}  {'  '.join(parts)}"


# 从 data 里提取要点，不打印完整 payload
def _summarize(record: TraceRecord) -> str:
    data = record.data
    kind = record.kind

    if kind == "command":
        params = data.get("params")
        goal = str(params.get("goal", "")) if isinstance(params, dict) else ""
        suffix = f'  goal="{goal[:50]}"' if goal else ""
        return f"method={data.get('method')}{suffix}"

    if kind == "response":
        result = data.get("result")
        if isinstance(result, dict) and "run_id" in result:
            return f"run_id={str(result['run_id'])[:8]}"
        return str(result)[:60]

    if kind == "error":
        error = data.get("error")
        if isinstance(error, dict):
            return f"code={error.get('code')}  {error.get('message', '')}"
        return str(error)[:60]

    if kind == "push":
        return f"event={data.get('event_type')}  sub={data.get('sub_id')}"

    if kind == "event":
        return f"type={data.get('type')}"

    if kind == "api_call":
        messages, schemas = data.get("messages"), data.get("tool_schemas")
        message_count = len(messages) if isinstance(messages, list) else data.get("message_count")
        tool_count = len(schemas) if isinstance(schemas, list) else data.get("tool_count")
        return f"msgs={message_count}  tools={tool_count}"

    if kind == "api_response":
        usage = data.get("usage")
        output_tokens = usage.get("output_tokens", "?") if isinstance(usage, dict) else "?"
        return (
            f"stop={data.get('stop_reason')}  "
            f"latency={data.get('latency_ms')}ms  out_tokens={output_tokens}"
        )

    return str(data)[:60]

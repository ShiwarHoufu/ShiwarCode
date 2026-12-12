import uuid
from datetime import UTC, datetime
from pathlib import Path

RUNS_DIR = Path("runs")  # 模块级默认值；CoreApp 启动时注入 config.runs_dir（~/.shiwar/runs）


# 返回指定 run_id 对应的目录路径
def run_dir(run_id: str, base: Path = RUNS_DIR) -> Path:
    return base / run_id


# 返回指定 run_id 的事件日志文件路径
def events_file(run_id: str, base: Path = RUNS_DIR) -> Path:
    return run_dir(run_id, base) / "events.jsonl"


# 生成格式为 YYYYMMDD-HHMMSS-xxxxxx 的唯一 run ID
def new_run_id() -> str:
    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{ts}-{suffix}"


# 创建 run 目录（含父级）并返回路径；目录已存在时原样返回
def ensure_run_dir(run_id: str, base: Path = RUNS_DIR) -> Path:
    path = run_dir(run_id, base)
    path.mkdir(parents=True, exist_ok=True)
    return path

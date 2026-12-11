from typing import Any, Literal

from pydantic import BaseModel, Field


class JsonRpcRequest(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class EventPushEnvelope(BaseModel):
    kind: Literal["event"] = "event"
    event: dict[str, Any]  # 事件模型 model_dump(mode="json") 的结果


class JsonRpcSuccess(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str
    result: Any


class JsonRpcErrorObject(BaseModel):
    code: int
    message: str
    data: Any = None


class JsonRpcError(BaseModel):
    jsonrpc: Literal["2.0"] = "2.0"
    id: str | None = None
    error: JsonRpcErrorObject


PARSE_ERROR = -32700  # 解析错误
INVALID_REQUEST = -32600  # 请求格式错误
METHOD_NOT_FOUND = -32601  # 方法不存在
INVALID_PARAMS = -32602  # 参数错误
INTERNAL_ERROR = -32603  # 服务器内部错误

# 应用层错误码：JSON-RPC 把 -32000 ~ -32099 留给服务端自行定义
RUN_IN_PROGRESS = -32001  # 已有一个 run 在执行
CONFIG_ERROR = -32002  # 配置缺失或非法（例如没设 API key）
SESSION_NOT_FOUND = -32010  # session_id 不存在
SESSION_CLOSED = -32011  # 已关闭的 session 不能再发消息
SESSION_BUSY = -32012  # 同一 session 或 core 正在执行 run
COMPACTION_FAILED = -32020  # 手动压缩失败（空历史 / 空摘要 / 写盘失败）


# handler 主动抛出的应用层错误；SocketServer 捕获后原样转成 JSON-RPC 错误响应
class RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


# 构造一个 JSON-RPC 错误响应对象
def make_error(req_id: str | None, code: int, message: str, data: Any = None) -> JsonRpcError:
    return JsonRpcError(id=req_id, error=JsonRpcErrorObject(code=code, message=message, data=data))

# 工具显式声明"被上游限流"；invoke_tool 只对这种错误做自动重试
class RateLimitedError(Exception):
    pass

import sys


# 统一用 UTF-8 输出：Windows 上 stdout 接到管道（如 Git Bash）时默认按 GBK 编码，
# 中文和箭头会变乱码；
# 遇到无法编码的字符用替换字符，而不是抛 UnicodeEncodeError
def use_utf8_output() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path


# 把工具参数里的路径解析成 workspace 内的绝对路径
# root 自己也会被 resolve；越界（.. 逃逸、workspace 外的绝对路径）抛 PermissionError
def resolve_in_workspace(root: Path, path_str: str) -> Path:
    base = root.resolve()
    path = (base / path_str).resolve()
    # 判断 path 是否位于 base 之下
    if not path.is_relative_to(base):
        raise PermissionError(f"path outside the workspace: {path_str}")
    return path

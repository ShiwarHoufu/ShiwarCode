from importlib.metadata import version

# 版本号以 pyproject.toml 为准，避免两处维护
__version__ = version("shiwarcode")

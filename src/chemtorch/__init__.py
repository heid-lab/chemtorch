"""Deep learning of chemical reactions"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("chemtorch")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "unknown"

__all__ = ["chemtorch"]

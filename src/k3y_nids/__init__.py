"""k3y-nids: an end-to-end network intrusion detection system."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("k3y-nids")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]

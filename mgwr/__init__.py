import contextlib
from importlib.metadata import PackageNotFoundError, version

from . import diagnostics, gwr, kernels, sel_bw

with contextlib.suppress(PackageNotFoundError):
    __version__ = version("mgwr")

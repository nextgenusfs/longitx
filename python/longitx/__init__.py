"""longitx: Zero-R Python (AnnData) + Rust longitudinal bulk RNA-seq analysis."""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.1.0"

_LAZY_SUBMODULES = frozenset(
    {"cli", "datasets", "design", "io", "pl", "results", "schema", "tl"}
)
_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    "ContrastResult": (".results", "ContrastResult"),
    "LongitxResult": (".results", "LongitxResult"),
    "TrajectoryTensor": (".results", "TrajectoryTensor"),
    "smoke_check_matrix": ("._core", "smoke_check_matrix"),
}

__all__ = [
    "cli",
    "datasets",
    "design",
    "io",
    "pl",
    "results",
    "schema",
    "tl",
    "ContrastResult",
    "LongitxResult",
    "TrajectoryTensor",
    "smoke_check_matrix",
    "__version__",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name, __name__)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

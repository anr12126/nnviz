"""nnviz — Zero-build drafting-table neural network visualizer."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__version__ = "0.1.0"

__all__ = [
    "watch",
    "Watcher",
    "CaptureConfig",
    "RunReader",
    "trace_model",
    "compute_layout",
    "serve",
    "__version__",
]

if TYPE_CHECKING:
    from nnviz.capture.watcher import Watcher, watch
    from nnviz.config import CaptureConfig
    from nnviz.graph.layout import compute_layout
    from nnviz.graph.tracer import trace_model
    from nnviz.server.http_server import serve
    from nnviz.storage.reader import RunReader

_EXPORTS = {
    "watch": ("nnviz.capture.watcher", "watch"),
    "Watcher": ("nnviz.capture.watcher", "Watcher"),
    "CaptureConfig": ("nnviz.config", "CaptureConfig"),
    "RunReader": ("nnviz.storage.reader", "RunReader"),
    "trace_model": ("nnviz.graph.tracer", "trace_model"),
    "compute_layout": ("nnviz.graph.layout", "compute_layout"),
    "serve": ("nnviz.server.http_server", "serve"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'nnviz' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

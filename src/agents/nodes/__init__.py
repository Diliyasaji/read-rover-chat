# src/agents/nodes/__init__.py
# Export node classes to make imports stable.
# Keep this file minimal; import lazily to avoid circular imports.

from importlib import import_module

# explicit re-exports - add other nodes here as needed
_router = import_module(".router", package=__name__)
_clarifier = import_module(".clarifier", package=__name__)

RouterNode = getattr(_router, "RouterNode")
ClarifierNode = getattr(_clarifier, "ClarifierNode")

__all__ = ["RouterNode", "ClarifierNode"]

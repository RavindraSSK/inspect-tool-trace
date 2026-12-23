"""Register the scorer when Inspect loads the package entry point."""

from .scoring import tool_trace

__all__ = ["tool_trace"]

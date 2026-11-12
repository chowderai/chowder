"""Public progress configuration for Chowder's lazy query streams.

Runtime reporters, sinks, routers, and lifecycle helpers are implementation details. Configure
public engine progress with :class:`ProgressMode` through :class:`chowder.Engine`.
"""

from chowder._progress import ProgressMode

__all__ = ["ProgressMode"]

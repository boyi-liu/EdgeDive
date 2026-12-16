"""Streaming inference and measurement for visual agents."""

__version__ = "1.0.0"

from .backends import Backend, Result
from .live import stream
from .schedule import Policy
from .sources import Frame

__all__ = ["Backend", "Frame", "Policy", "Result", "stream"]

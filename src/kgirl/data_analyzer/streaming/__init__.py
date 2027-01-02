"""
Streaming module for real-time data analysis.

Provides file watching, incremental analysis, and WebSocket dashboard.
"""

from .watcher import FileWatcher
from .incremental import IncrementalAnalyzer
from .server import create_analyzer_app

__all__ = [
    "FileWatcher",
    "IncrementalAnalyzer",
    "create_analyzer_app",
]

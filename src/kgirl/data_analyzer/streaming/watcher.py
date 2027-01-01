"""
File watcher using os.stat() polling.

No external dependencies (no watchdog). Works on all platforms including NFS.
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional

logger = logging.getLogger(__name__)


class FileWatcher:
    """Watch a file for changes using polling.

    Uses os.stat() to detect modifications by checking mtime and size.
    """

    def __init__(
        self,
        path: str,
        interval: float = 2.0,
        on_change: Optional[Callable[[str], Coroutine]] = None,
    ):
        """
        Args:
            path: File path to watch.
            interval: Polling interval in seconds.
            on_change: Async callback invoked with the file path on change.
        """
        self.path = str(path)
        self.interval = interval
        self.on_change = on_change
        self._running = False
        self._last_mtime: Optional[float] = None
        self._last_size: Optional[int] = None
        self._task: Optional[asyncio.Task] = None

    def _get_file_state(self) -> Optional[tuple]:
        """Get current file mtime and size, or None if unavailable."""
        try:
            stat = os.stat(self.path)
            return (stat.st_mtime, stat.st_size)
        except OSError:
            return None

    async def _poll_loop(self):
        """Main polling loop."""
        # Initialize state
        state = self._get_file_state()
        if state:
            self._last_mtime, self._last_size = state

        while self._running:
            await asyncio.sleep(self.interval)
            if not self._running:
                break

            state = self._get_file_state()
            if state is None:
                continue

            mtime, size = state
            if (mtime != self._last_mtime or size != self._last_size):
                self._last_mtime = mtime
                self._last_size = size
                logger.info(f"File changed: {self.path}")
                if self.on_change:
                    try:
                        await self.on_change(self.path)
                    except Exception as e:
                        logger.error(f"Change callback error: {e}")

    async def start(self):
        """Start watching."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())
        logger.info(f"Watching {self.path} (interval={self.interval}s)")

    async def stop(self):
        """Stop watching."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info(f"Stopped watching {self.path}")

    @property
    def is_running(self) -> bool:
        return self._running

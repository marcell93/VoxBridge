"""Process-local provider backoff; monotonic, bounded, thread-safe."""
from __future__ import annotations

import math
import threading
import time


class RateLimitCooldown:
    def __init__(self):
        self.until = 0.0
        self._lock = threading.Lock()

    def active(self):
        with self._lock:
            return time.monotonic() < self.until

    def trip(self, retry_after=None):
        try:
            duration = float(retry_after)
            if not math.isfinite(duration):
                raise ValueError()
            duration = max(30.0, min(300.0, duration))
        except (ValueError, TypeError):
            duration = 30.0
        with self._lock:
            self.until = max(self.until, time.monotonic() + duration)

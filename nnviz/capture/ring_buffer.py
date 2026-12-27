"""Thread-safe bounded ring buffer with drop-oldest backpressure."""

from __future__ import annotations

from collections import deque
import threading
from typing import Generic, Optional, TypeVar

T = TypeVar("T")


class RingBuffer(Generic[T]):
    """Bounded FIFO ring buffer that never blocks producers.

    When the buffer is full, ``put_nowait()`` evicts the oldest item and
    increments ``dropped_count`` atomically. The background consumer calls
    ``get(timeout=...)`` to drain items in order.
    """

    def __init__(self, maxlen: int = 32) -> None:
        if maxlen < 1:
            raise ValueError(f"RingBuffer maxlen must be >= 1, got {maxlen}")
        self._maxlen = maxlen
        self._buf: deque[T] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._dropped_count = 0
        self._total_enqueued = 0
        self._total_dequeued = 0
        self._closed = False

    @property
    def maxlen(self) -> int:
        return self._maxlen

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    @property
    def total_enqueued(self) -> int:
        with self._lock:
            return self._total_enqueued

    @property
    def total_dequeued(self) -> int:
        with self._lock:
            return self._total_dequeued

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def __len__(self) -> int:
        with self._lock:
            return len(self._buf)

    def put_nowait(self, item: T) -> bool:
        """Enqueue ``item`` without blocking.

        Returns ``True`` if an older item had to be dropped to make room,
        or ``False`` if space was available.
        """
        dropped = False
        with self._not_empty:
            if self._closed:
                self._dropped_count += 1
                return True
            if len(self._buf) >= self._maxlen:
                self._buf.popleft()
                self._dropped_count += 1
                dropped = True
            self._buf.append(item)
            self._total_enqueued += 1
            self._not_empty.notify()
        return dropped

    def get(self, timeout: Optional[float] = 0.05) -> Optional[T]:
        """Pop the oldest item, waiting up to ``timeout`` seconds.

        Returns ``None`` on timeout or when closed and drained.
        """
        with self._not_empty:
            if not self._buf and not self._closed:
                self._not_empty.wait(timeout=timeout)
            if not self._buf:
                return None
            item = self._buf.popleft()
            self._total_dequeued += 1
            return item

    def get_nowait(self) -> Optional[T]:
        """Pop the oldest item if immediately available, else return ``None``."""
        with self._lock:
            if not self._buf:
                return None
            item = self._buf.popleft()
            self._total_dequeued += 1
            return item

    def close(self) -> None:
        """Signal consumers that no more items will be enqueued."""
        with self._not_empty:
            self._closed = True
            self._not_empty.notify_all()

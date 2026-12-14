"""Small stdlib progress bars for long-running terminal work.

No third-party dependency: works in Kaggle notebooks and plain terminals.
Non-TTY output degrades to throttled plain lines. Thread-safe.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Sized


class ProgressBar:
    """Monotonic, clamped progress bar. ``finish()`` fires exactly once."""

    def __init__(
        self,
        total: int,
        label: str = "",
        *,
        stream=None,
        clock: Callable[[], float] = time.monotonic,
        min_interval_s: float = 0.25,
        width: int = 28,
    ) -> None:
        if total <= 0:
            raise ValueError("total must be positive")
        self.total = int(total)
        self.label = label
        self.done_count = 0
        self._stream = stream if stream is not None else sys.stderr
        self._clock = clock
        self._min_interval_s = float(min_interval_s)
        self._width = int(width)
        self._last_render = -1.0e18
        self._finished = False
        self.finish_count = 0
        self._lock = threading.Lock()

    @property
    def is_tty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def render(self) -> str:
        frac = min(1.0, self.done_count / self.total)
        filled = int(round(frac * self._width))
        bar = "█" * filled + "░" * (self._width - filled)
        pct = frac * 100.0
        label = f"{self.label} " if self.label else ""
        return f"\r{label}[{bar}] {self.done_count}/{self.total} ({pct:5.1f}%)"

    def _emit(self, force: bool = False) -> None:
        # caller holds the lock; _last_render updates only after a write succeeds
        now = self._clock()
        if not force and (now - self._last_render) < self._min_interval_s:
            return
        if self.is_tty:
            self._stream.write(self.render())
            self._stream.flush()
        else:
            if self.done_count == self.total or self.done_count % max(1, self.total // 10) == 0:
                self._stream.write(f"{self.label} {self.done_count}/{self.total}\n")
                self._stream.flush()
        self._last_render = now

    def update(self, done: int) -> None:
        with self._lock:
            self.done_count = max(self.done_count, min(int(done), self.total))
            if not self._finished:
                self._emit()

    def advance(self, n: int = 1) -> None:
        with self._lock:
            target = self.done_count + int(n)
        self.update(target)

    def finish(self) -> None:
        with self._lock:
            if self._finished:
                return
            self._finished = True
            self.finish_count += 1
            self.done_count = self.total
            self._emit(force=True)
            if self.is_tty:
                self._stream.write("\n")
                self._stream.flush()


def progress_iter(items, label: str = "", **kwargs):
    """Yield items, advancing AFTER the consumer received each item.

    Sized inputs get a real bar; unsized iterables are streamed lazily
    (never materialized) with a plain counter. ``finish()`` always runs,
    including on break/exception. Empty inputs yield nothing, no ghost bar.
    """
    if isinstance(items, Sized):
        seq = items
        n = len(seq)
        if n == 0:
            yield from seq
            return
        bar = ProgressBar(n, label, **kwargs)
        seen = 0
        try:
            for item in seq:
                yield item
                seen += 1
                bar.update(seen)
        finally:
            bar.finish()
    else:
        seen = 0
        for item in items:  # lazy: no list() materialization
            yield item
            seen += 1
        print(f"{label} {seen} item(s) done", file=sys.stderr)

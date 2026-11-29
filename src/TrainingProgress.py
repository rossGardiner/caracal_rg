"""Small, UI-independent clock for the current stage of training."""
from dataclasses import dataclass
import math
import time


@dataclass(frozen=True)
class StageTiming:
    elapsed: float
    remaining: float | None


class StageClock:
    def __init__(self):
        self.reset()

    def reset(self):
        self._stage = None
        self._started = None
        self._initial_count = 0
        self._last_count = 0

    def update(self, stage, completed=0, total=None, *, now=None):
        now = time.monotonic() if now is None else now
        if self._stage != stage or self._started is None or completed < self._last_count:
            self._stage = stage
            self._started = now
            self._initial_count = completed
        self._last_count = completed
        elapsed = max(0., now - self._started)
        advanced = completed - self._initial_count
        remaining = None
        if total is not None and completed >= total:
            remaining = 0.
        elif total is not None and advanced > 0 and elapsed > 0:
            remaining = elapsed * (total - completed) / advanced
        return StageTiming(elapsed, remaining)


def format_duration(seconds):
    seconds = max(0, math.ceil(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'

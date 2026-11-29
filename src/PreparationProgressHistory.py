"""Bounded, GUI-independent history of estimated embedding-cache coverage."""
from collections import deque
from math import isfinite


class PreparationProgressHistory:
    WINDOW_SECONDS = 60.0
    SAMPLE_INTERVAL = 1.0

    def __init__(self):
        self.clear()

    def clear(self):
        self.samples = deque(maxlen=int(self.WINDOW_SECONDS / self.SAMPLE_INTERVAL) + 2)
        self.started_at = None
        self.ended_at = None
        self.total = None

    def begin(self, now):
        self.clear()
        self.started_at = now

    def update(self, now, coverage, active):
        """Return True when the displayed history changes.

        Coverage is the same snapshot used for the progress bar. No disk access
        is performed here. An unavailable snapshot is not a zero reading.
        """
        restarted = active and (self.started_at is None or self.ended_at is not None)
        if restarted:
            self.begin(now)
        just_ended = not active and self.started_at is not None and self.ended_at is None
        if just_ended:
            self.ended_at = now
        if coverage is None or not isfinite(coverage.total) or coverage.total <= 0:
            return restarted
        if not isfinite(coverage.prepared):
            return restarted
        elapsed = (max(0.0, (now if self.ended_at is None else self.ended_at) - self.started_at)
                   if self.started_at is not None else 0.0)
        total = coverage.total
        prepared = min(total, max(0.0, coverage.prepared))
        if self.total != total:
            self.samples.clear()
            self.total = total
        sample = (elapsed, prepared / 3600.0, (total - prepared) / 3600.0)
        if self.samples:
            previous = self.samples[-1]
            if elapsed == previous[0]:
                if sample == previous:
                    return restarted
                self.samples[-1] = sample
                return True
            if active and elapsed - previous[0] < self.SAMPLE_INTERVAL:
                return restarted
            if not active and not just_ended and sample == previous:
                return restarted
        self.samples.append(sample)
        cutoff = elapsed - self.WINDOW_SECONDS
        while len(self.samples) > 1 and self.samples[0][0] < cutoff:
            self.samples.popleft()
        return True

    @property
    def x_range(self):
        end = max(self.WINDOW_SECONDS, self.samples[-1][0] if self.samples else 0.0)
        return max(0.0, end - self.WINDOW_SECONDS), end

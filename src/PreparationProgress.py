"""Bounded, worker-side progress notifications for preparation preflight."""
from dataclasses import dataclass
from time import monotonic

from src.TrainingProgress import StageClock, format_duration


@dataclass(frozen=True)
class PreparationProgress:
    stage: str
    completed: int = 0
    total: int | None = None
    elapsed: float = 0.
    remaining: float | None = None

    @property
    def status(self):
        if self.total is None:
            return f'{self.stage}…' + (f' {self.completed:,} processed' if self.completed else '')
        eta = (format_duration(self.remaining) if self.remaining is not None
               else 'calculating…')
        return (f'{self.stage}… {self.completed:,}/{self.total:,}'
                f'  ·  Estimated remaining: {eta}')


class PreparationReporter:
    """Emit stage transitions immediately; coalesce frequent count updates."""
    def __init__(self, callback=None, *, now=monotonic):
        self.callback = callback or (lambda _: None)
        self.now = now
        self.clock = StageClock()
        self.last = None
        self.last_at = None

    def update(self, stage, completed=0, total=None):
        now = self.now()
        timing = self.clock.update(stage, completed, total, now=now)
        state = PreparationProgress(stage, completed, total, timing.elapsed, timing.remaining)
        if (self.last is None or self.last.stage != stage or self.last.total != total
                or (total is not None and completed == total)
                or now - self.last_at >= .2):
            self.last, self.last_at = state, now
            self.callback(state)

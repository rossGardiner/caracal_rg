"""Runtime-only preparation telemetry, owned by the pipeline worker."""
from contextlib import contextmanager
from time import perf_counter


class PreparationTimings:
    """Report interval totals without per-chunk logging or retaining samples.

    Decode times are measured on the decoder thread but only recorded by
    the consumer; they overlap processing and are not additive with read time.
    """

    def __init__(self, interval_s=5.0, *, now=perf_counter):
        self.interval_s = interval_s
        self.now = now
        self.last_report = now()
        self.totals = {}
        self.counts = {}

    def record(self, stage, elapsed):
        self.totals[stage] = self.totals.get(stage, 0.) + elapsed
        self.counts[stage] = self.counts.get(stage, 0) + 1

    @contextmanager
    def measure(self, stage):
        start = self.now()
        try:
            yield
        finally:
            self.record(stage, self.now() - start)

    def report(self, *, force=False):
        now = self.now()
        if not self.totals or (not force and now - self.last_report < self.interval_s):
            return
        details = ' | '.join(f'{name}={seconds:.3f}s ({self.counts[name]} calls)'
                             for name, seconds in self.totals.items())
        print(f'Preparation timings ({now - self.last_report:.1f}s window; '
              f'decode and wait included/overlapping): {details}', flush=True)
        self.totals.clear()
        self.counts.clear()
        self.last_report = now

import threading
import time
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QObject, Signal


@dataclass(frozen=True)
class _JobRequest:
    request_id: int
    job: Callable[[], object]


class LatestJobRunner(QObject):
    """
    Run synchronous callables away from the Qt GUI thread.

    Each runner lazily starts one daemon thread and retains at most one pending job.
    If a newer request is submitted while work is already running, the
    pending request is replaced. Results from superseded work are discarded.
    Exclusive runners reject overlap instead of replacing a durable operation.

    The runner deliberately knows nothing about audio, embeddings, PCA, or
    spectrograms. Those operations remain ordinary synchronous functions or
    services; the caller chooses when they need background execution.
    """

    ready = Signal(int, object)
    failed = Signal(int, str)
    progress = Signal(int, object)

    def __init__(self, name="background-job", parent=None, *, exclusive=False):
        super().__init__(parent)

        self._condition = threading.Condition()
        self._pending_request = None
        self._stopping = False
        self._latest_request_id = None

        self._name = str(name)
        self._exclusive = bool(exclusive)
        self._running = False
        self._thread = None

    def submit(self, request_id: int, job: Callable[[], object]):
        if not callable(job):
            raise TypeError("job must be callable")

        request = _JobRequest(
            request_id=int(request_id),
            job=job,
        )

        with self._condition:
            if self._stopping:
                return False
            if self._latest_request_id is not None and request.request_id <= self._latest_request_id:
                raise ValueError("Job request IDs must increase")
            if self._exclusive and (self._running or self._pending_request is not None):
                raise RuntimeError("An exclusive background job is already active")
            self._latest_request_id = request.request_id
            self._pending_request = request
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread.start()
            self._condition.notify()
            return True

    @property
    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def report_progress(self, request_id: int, payload):
        """Emit progress for currently relevant work from the worker thread.

        Jobs can receive this method as a plain callback.  The runner keeps
        Qt signalling out of synchronous domain services and discards stale
        progress in the same way it discards stale results.  ``sleep(0)`` is
        a cooperative yield so long Python-heavy scans do not monopolise the
        interpreter between progress heartbeats.
        """

        request_id = int(request_id)
        if self._is_stopping() or self._has_newer_request(request_id):
            return

        self.progress.emit(request_id, payload)
        time.sleep(0)

    def shutdown(self):
        """Stop accepting work and discard any request not yet started."""

        with self._condition:
            self._stopping = True
            self._pending_request = None
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                while (
                    not self._stopping
                    and self._pending_request is None
                ):
                    self._condition.wait()

                if self._stopping:
                    return

                request = self._pending_request
                self._pending_request = None
                self._running = True

            try:
                result = request.job()
                signal = self.ready
            except Exception as exc:
                result = f"{type(exc).__name__}: {exc}"
                signal = self.failed
            finally:
                with self._condition:
                    self._running = False

            if self._is_stopping():
                return
            if self._exclusive or not self._has_newer_request(request.request_id):
                signal.emit(request.request_id, result)

    def _has_newer_request(self, request_id: int):
        with self._condition:
            return (
                self._latest_request_id is not None
                and self._latest_request_id > request_id
            )

    def _is_stopping(self):
        with self._condition:
            return self._stopping

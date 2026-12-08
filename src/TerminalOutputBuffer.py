"""Bounded, thread-safe backlog for the optional in-app terminal."""
from collections import deque
from threading import Lock


class TerminalOutputBuffer:
    def __init__(self, max_chars=65536):
        self._max_chars = max(1, int(max_chars))
        self._lock = Lock()
        self._parts = deque()
        self._size = 0
        self._dropped = 0

    def append(self, text):
        if not text:
            return
        with self._lock:
            # A single enormous write should not exceed the backlog limit.
            if len(text) > self._max_chars:
                self._dropped += len(text) - self._max_chars
                text = text[-self._max_chars:]
            self._parts.append(text)
            self._size += len(text)
            while self._size > self._max_chars:
                excess = self._size - self._max_chars
                first = self._parts.popleft()
                removed = min(excess, len(first))
                self._size -= removed
                self._dropped += removed
                if removed < len(first):
                    self._parts.appendleft(first[removed:])

    def drain(self):
        with self._lock:
            parts, dropped = self._parts, self._dropped
            self._parts = deque()
            self._size = self._dropped = 0
        notice = (f"\n[In-app terminal: {dropped:,} older characters omitted; "
                  "original terminal unchanged.]\n" if dropped else "")
        return notice + ''.join(parts)

    def clear(self):
        with self._lock:
            self._parts.clear()
            self._size = self._dropped = 0

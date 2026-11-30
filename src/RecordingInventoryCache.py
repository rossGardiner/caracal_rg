"""Small project-session cache of parsed CARACAL recording metadata.

Never shares mutable runtime links, packet objects or inference sessions.
The syslog files, not the embedding database, remain the source of truth.
"""
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from threading import Lock


class RecordingInventoryCache:
    def __init__(self, max_roots=2):
        self._max_roots = max_roots
        self._entries = OrderedDict()
        self._lock = Lock()

    @staticmethod
    def _fingerprint(syslogs):
        try:
            entries = []
            for filename in syslogs:
                path = Path(filename)
                stat = path.stat()
                entries.append((str(path.resolve()), str(path), stat.st_dev,
                                stat.st_ino, stat.st_size, stat.st_mtime_ns,
                                stat.st_ctime_ns))
            return tuple(entries)
        except OSError:
            # Offline/changed files must not reuse an earlier inventory.
            return None

    def get(self, root, syslogs, load, progress_callback=None):
        # Serialize discovery consumers of this small session cache. In
        # particular coverage and Explorer must not parse the same logs in
        # parallel. The lock is never acquired by the GUI navigation code.
        key = (str(Path(root).expanduser().resolve()), str(root))
        with self._lock:
            fingerprint = self._fingerprint(syslogs)
            entry = self._entries.get(key)
            if fingerprint is not None and entry is not None and entry[0] == fingerprint:
                self._entries.move_to_end(key)
                if progress_callback is not None:
                    progress_callback((len(syslogs), len(syslogs)))
                return deepcopy(entry[1])

            self._entries.pop(key, None)
            packets = load()
            # Do not publish a snapshot of logs changed during parsing, or a
            # cancelled/failed load (which raises before reaching this point).
            if fingerprint is not None and fingerprint == self._fingerprint(syslogs):
                try:
                    snapshot = deepcopy(packets)
                except Exception:
                    # Optional parser metadata may not support copying. Keep
                    # the original working path rather than fail the analysis.
                    return packets
                self._entries[key] = (fingerprint, snapshot)
                while len(self._entries) > self._max_roots:
                    self._entries.popitem(last=False)
            return packets

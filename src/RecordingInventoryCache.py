"""Persistent, per-log recording metadata. No vectors, audio or parser objects.

The catalogue is disposable: missing, changed or unreadable entries are rebuilt
from the source logs. Only successfully parsed, unchanged logs are published.
"""
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import sys
from threading import Lock
from dataclasses import fields

from src.ApplicationIdentity import STORAGE_DIRECTORY
from src.AudioPacket import AudioPacket

_LOG = logging.getLogger(__name__)
# Increment if the serialized packet format or parser semantics change.
_TABLE = "recording_inventory_v1"


def default_catalogue_path():
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / STORAGE_DIRECTORY / "recordings.sqlite3"


def _scalar(value):
    # Parser metadata may contain numpy scalars or missing GPS values (NaN).
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported recording metadata: {type(value).__name__}")


def _encode(packets):
    rows = []
    for packet in packets:
        row = {field.name: _scalar(getattr(packet, field.name))
               for field in fields(AudioPacket)
               if field.name not in ("audio_paths", "misc_metadata", "recording_event_id", "audio_content_id", "audio_manifest", "audio_file_stamps")}
        row["audio_paths"] = [str(Path(path).absolute()) for path in packet.audio_paths]
        row["misc_metadata"] = {key: _scalar(value) for key, value in packet.misc_metadata.items()}
        rows.append(row)
    return json.dumps(rows, allow_nan=False, separators=(",", ":"))


def _decode(payload):
    rows = json.loads(payload)
    if not isinstance(rows, list):
        raise ValueError("Invalid recording catalogue entry")
    return [AudioPacket(**row) for row in rows]


class RecordingInventoryCache:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else default_catalogue_path()
        # Serialize consumers within one pipeline factory; never called by GUI navigation.
        self._lock = Lock()

    @staticmethod
    def _fingerprint(filename):
        try:
            stat = Path(filename).stat()
            return json.dumps((stat.st_dev, stat.st_ino, stat.st_size,
                               stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError:
            return None

    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=3)
        try:
            conn.execute(f"CREATE TABLE IF NOT EXISTS {_TABLE} ("
                         "path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, packets TEXT NOT NULL)")
            conn.commit()
        except BaseException:
            conn.close()
            raise
        return conn

    def get(self, syslogs, load_one, progress_callback=None, *, refresh=False):
        """Resolve each discovered log independently; parse only cache misses.

        ``load_one`` receives the absolute log path. Progress is emitted on hits
        too, so existing worker cancellation checks remain effective.
        """
        packets = []
        syslogs = tuple(syslogs)
        with self._lock:
            conn = None
            try:
                try:
                    conn = self._connect()
                except (OSError, sqlite3.Error) as exc:
                    _LOG.warning("Recording catalogue unavailable: %s", exc)
                for index, filename in enumerate(syslogs, 1):
                    key = str(Path(filename).absolute())
                    fingerprint = self._fingerprint(key)
                    found = None
                    if conn is not None and fingerprint is not None and not refresh:
                        try:
                            row = conn.execute(
                                f"SELECT packets FROM {_TABLE} WHERE path=? AND fingerprint=?",
                                (key, fingerprint)).fetchone()
                            if row is not None:
                                found = _decode(row[0])
                                if fingerprint != self._fingerprint(key):
                                    found = None
                        except (sqlite3.Error, ValueError, TypeError) as exc:
                            _LOG.warning("Ignoring invalid recording catalogue entry: %s", exc)
                    if found is None:
                        fingerprint = self._fingerprint(key)
                        found = list(load_one(key))
                        if conn is not None and fingerprint is not None and fingerprint == self._fingerprint(key):
                            try:
                                payload = _encode(found)
                                with conn:
                                    conn.execute(f"INSERT OR REPLACE INTO {_TABLE} VALUES (?, ?, ?)",
                                                 (key, fingerprint, payload))
                                # Cold and warm reads have the same normalized metadata.
                                found = _decode(payload)
                            except (sqlite3.Error, ValueError, TypeError) as exc:
                                _LOG.warning("Could not cache recording metadata: %s", exc)
                    packets.extend(found)
                    if progress_callback is not None:
                        progress_callback((index, len(syslogs)))
            finally:
                if conn is not None:
                    conn.close()
        return packets

"""Local fingerprint catalogue; portable ordered audio manifests."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import os
import sqlite3
from time import perf_counter

from src.ProcessingIdentity import canonical_json, identity, file_stamp
from src.RecordingInventoryCache import default_catalogue_path


_SAMPLE_BYTES = 16 * 1024
_FINGERPRINT_VERSION = 2
_TABLE = 'audio_fingerprints_v2'


def _sample_digest(path, size, check):
    """Read at most 48 KiB: first, centred and last 16 KiB.

    Short files (up to 48 KiB) are read once in full. The offsets are derived
    solely from byte size, so the result is independent of path and timestamps.
    """
    h = sha256()
    if size <= 3 * _SAMPLE_BYTES:
        windows = ((0, size),)
    else:
        windows = ((0, _SAMPLE_BYTES),
                   ((size - _SAMPLE_BYTES) // 2, _SAMPLE_BYTES),
                   (size - _SAMPLE_BYTES, _SAMPLE_BYTES))
    with open(path, 'rb', buffering=0) as f:
        for offset, length in windows:
            check()
            f.seek(offset)
            block = f.read(length)
            if len(block) != length:
                raise OSError(f'Audio changed while sampling: {path}')
            h.update(block)
    return h.hexdigest()


def identify_recordings(packets, *, check=lambda: None, refresh=False, catalogue_path=None, progress=None):
    """Bind event revisions to content, without putting paths in the content key.

    Relative filenames are anchored at the common directory of the ordered
    audio files, not the selected project root. An unavailable recording is
    not assigned an identity. Sampling is a heuristic, not full content
    verification. A refresh resamples files, never hashes large files in full.
    """
    started = last_report = perf_counter()
    stat_time = lookup_time = sample_time = commit_time = 0.0
    files_seen = sampled = cached = completed = 0

    def report(final=False):
        elapsed = perf_counter() - started
        print(f"Audio fingerprints {'complete' if final else 'progress'}: {elapsed:.3f}s; "
              f"{completed} recordings, {files_seen} file references, "
              f"{sampled} sampled, {cached} cached; "
              f"stat={stat_time:.3f}s, lookup={lookup_time:.3f}s, "
              f"sample={sample_time:.3f}s, commit={commit_time:.3f}s, "
              f"other={max(0.0, elapsed-stat_time-lookup_time-sample_time-commit_time):.3f}s "
              f"(refresh={refresh})", flush=True)

    # Count references, not unique paths: every reference is checked.
    packets = list(packets)
    total = sum(len(packet.audio_paths) for packet in packets)
    handled = 0
    if progress is not None:
        progress(0, total)

    path = Path(catalogue_path or default_catalogue_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=15)) as db:
        db.execute(f'CREATE TABLE IF NOT EXISTS {_TABLE} '
                   '(path TEXT PRIMARY KEY, stamp TEXT NOT NULL, digest TEXT NOT NULL)')
        db.commit()
        memo = {}
        for packet in packets:
            check()
            if not packet.audio_paths:
                continue
            # Always derive from the original event id, not a prior revision.
            event = packet.recording_event_id or packet.recording_id
            files, stamps, updates = [], [], []
            packet_memo = {}
            paths = [Path(os.path.abspath(filename)) for filename in packet.audio_paths]
            root = Path(os.path.commonpath([str(p.parent) for p in paths]))
            try:
                for filename in paths:
                    check()
                    resolved = str(filename)
                    files_seen += 1
                    t = perf_counter()
                    stamp = file_stamp(resolved)
                    stat_time += perf_counter() - t
                    stamp_json = canonical_json(stamp)
                    key = (resolved, stamp)
                    row = None
                    digest = packet_memo.get(key, memo.get(key))
                    if digest is None and not refresh:
                        t = perf_counter()
                        row = db.execute(f'SELECT digest FROM {_TABLE} '
                                         'WHERE path=? AND stamp=?', (resolved, stamp_json)).fetchone()
                        lookup_time += perf_counter() - t
                        digest = row[0] if row else None
                    if digest is None:
                        t = perf_counter()
                        digest = _sample_digest(resolved, stamp[2], check)
                        sample_time += perf_counter() - t
                        sampled += 1
                        t = perf_counter()
                        current_stamp = file_stamp(resolved)
                        stat_time += perf_counter() - t
                        if current_stamp != stamp:
                            raise OSError(f'Audio changed while sampling: {resolved}')
                    else:
                        cached += 1
                    if key not in memo and key not in packet_memo and (refresh or row is None):
                        updates.append((resolved, stamp_json, digest))
                    packet_memo[key] = digest
                    files.append({'relative_name': filename.relative_to(root).as_posix(),
                                  'sample_sha256': digest, 'bytes': stamp[2]})
                    stamps.append((resolved, stamp))
                    handled += 1
                    if progress is not None and handled < total:
                        progress(handled, total)
                    if perf_counter() - last_report >= 5:
                        report()
                        last_report = perf_counter()
            except FileNotFoundError:
                # The rest of this unavailable recording is skipped.
                handled += len(paths) - len(files)
                if progress is not None and handled < total:
                    progress(handled, total)
                packet.audio_content_id = None
                packet.audio_manifest = None
                packet.audio_file_stamps = ()
                print(f'WARNING: Cannot identify missing audio for {packet.display_name or event}', flush=True)
                continue
            # Commit the local lookup updates together, not once per audio file.
            if updates:
                t = perf_counter()
                with db:
                    db.executemany(f'INSERT OR REPLACE INTO {_TABLE} VALUES (?,?,?)', updates)
                commit_time += perf_counter() - t
            memo.update(packet_memo)
            manifest = {'version': _FINGERPRINT_VERSION, 'files': files, 'offset_s': float(packet.offset),
                        'duration_s': None if packet.duration is None else float(packet.duration)}
            packet.audio_content_id = identity(manifest)
            packet.audio_manifest = manifest
            packet.audio_file_stamps = tuple(stamps)
            packet.recording_event_id = event
            packet.recording_id = identity({'event': event, 'audio': packet.audio_content_id})
            completed += 1
    if progress is not None and total:
        progress(total, total)
    report(final=True)
    return packets


def verify_audio_file(path, stamp):
    """Validate one physical source against the prepared recording snapshot."""
    if file_stamp(path) != stamp:
        raise OSError(f'Audio changed during preparation: {path}. Refresh recordings.')


def verify_recording(packet):
    if packet.audio_content_id is None or not packet.audio_file_stamps:
        raise ValueError('Audio content has not been identified')
    for path, stamp in packet.audio_file_stamps:
        verify_audio_file(path, stamp)

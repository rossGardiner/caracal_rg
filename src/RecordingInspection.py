"""Display-only inventory snapshots: no filesystem access or vector reads."""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import math


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _date(value):
    value = _number(value)
    if value is not None:
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        except (ValueError, OSError, OverflowError):
            pass
    return '—'


def duration_text(seconds):
    if seconds is None:
        return '—'
    if seconds >= 3600:
        return f'{seconds / 3600:,.2f} h'
    if seconds >= 60:
        return f'{seconds / 60:,.2f} min'
    return f'{seconds:,.2f} s'


@dataclass(frozen=True)
class RecordingInspection:
    event_id: str
    name: str
    paths: tuple[str, ...]
    duration: float | None
    date: str
    device: str
    card: str
    coordinates: str
    has_gps: bool
    sample_rate: str
    channels: str
    syslog: str
    preview_id: str | None
    availability: str


@dataclass(frozen=True)
class InventoryInspection:
    recordings: tuple[RecordingInspection, ...] = ()
    total_duration: float = 0.
    file_references: int = 0
    devices: int = 0
    with_gps: int = 0
    date_range: str = '—'


def inspect_packets(packets, *, identified=False, check=lambda: None):
    """Summarise exactly the packets used by preparation, not a second file scan."""
    rows = []
    devices, dates = set(), []
    for packet in packets:
        check()
        metadata = packet.misc_metadata
        duration = _number(packet.duration)
        lat, lon = _number(packet.lat), _number(packet.lon)
        gps = lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180
        device = str(metadata.get('device_id') or '—').strip() or '—'
        if device != '—':
            devices.add(device)
        date = _date(packet.capture_start_time)
        if date != '—':
            dates.append(date)
        paths = tuple(map(str, packet.audio_paths))
        syslog = str(metadata.get('syslog_file') or '')
        name = str(packet.display_name or (Path(paths[0]).name if paths else 'Recording')).strip()
        if syslog:
            name = f'{Path(syslog).parent.name} · {name}'
        rate = _number(metadata.get('sample_rate'))
        available = bool(packet.audio_content_id) if identified else None
        rows.append(RecordingInspection(
            str(packet.recording_event_id or packet.recording_id), name, paths, duration,
            date, device, str(metadata.get('card_id') or '—'),
            f'{lat:.5f}, {lon:.5f}' if gps else '—', gps,
            f'{rate / 1000:g} kHz' if rate is not None else '—',
            str(metadata.get('source_channels') or '—'), syslog,
            str(packet.recording_id) if available else None,
            'Available' if available else 'Missing audio' if identified else 'Not checked',
        ))
    return InventoryInspection(tuple(rows), sum(r.duration or 0 for r in rows),
                               sum(len(r.paths) for r in rows), len(devices),
                               sum(r.has_gps for r in rows),
                               f'{min(dates)} – {max(dates)}' if dates else '—')

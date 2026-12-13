"""Read customer interval labels and create Test partitions."""
from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, floor
from pathlib import Path
import re

from src.AudioContentIdentity import verify_recording
from src.AudioReader import AudioReader
from src.PartitionMembers import Block, Members
from src.Partitions import GroundTruth, Partition


@dataclass(frozen=True)
class LabelFile:
    path: str
    recording: str
    content: str
    offset: float
    chunk_seconds: float
    chunk_count: int
    events: tuple


def _label_files(source):
    def usable(path):
        return path.suffix.lower() == '.txt' and not any(
            part.startswith('.') or part == '__MACOSX' for part in path.parts)

    if not source.is_dir():
        raise ValueError('Choose a folder containing TXT labels.')
    for path in sorted(source.rglob('*')):
        if usable(path.relative_to(source)) and path.is_file():
            yield path.relative_to(source), path.read_bytes()


def _events(path, raw, duration):
    for line_number, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            start, end, label = line.split('\t')
            start, end = float(start), float(end)
            species = re.sub(r'_\d+$', '', label.strip()).strip()
            if not species or not 0 <= start < end <= duration:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f'{path}, line {line_number}: expected tab-separated start, end and species '
                             f'within 0–{duration:g} seconds.') from exc
        yield start, end, species, label.strip()


def read_labels(source, context):
    """Prefer matching recorder folders. Never guess between duplicate WAVs."""
    paths = defaultdict(list)
    for rid, packet in context.packets.items():
        for index, name in enumerate(packet.audio_paths):
            path = Path(name)
            if path.suffix.lower() == '.wav':
                paths[path.stem.casefold()].append((rid, index, path))
    reader = AudioReader()
    metadata, seen = {}, set()
    files, errors = [], []
    for path, raw in _label_files(Path(source)):
        candidates = paths[path.stem.casefold()]
        if len(candidates) > 1:
            candidates = [c for c in candidates if path.parent.name and
                          path.parent.name.casefold() in {s.casefold() for s in c[2].parent.parts}]
        if len(candidates) != 1:
            errors.append(f'{path} — missing or ambiguous WAV')
            continue
        rid, index, wav = candidates[0]
        packet = context.packets[rid]
        if not packet.audio_content_id or packet.duration is None or packet.offset:
            raise ValueError(f'{wav} needs a complete, identified recording.')
        identity = packet.audio_content_id, index
        if identity in seen:
            raise ValueError(f'{path} maps to audio already labelled in this import.')
        seen.add(identity)
        if rid not in metadata:
            if packet.audio_file_stamps:
                verify_recording(packet)
            metadata[rid] = reader.get_metadata(packet)
        info = metadata[rid]
        first = info.file_end_samples[index - 1] if index else 0
        offset = first / info.sample_rate
        duration = (info.file_end_samples[index] - first) / info.sample_rate
        events = tuple(_events(path, raw, duration))
        if any(offset + end > packet.duration + 1e-7 for _, end, _, _ in events):
            raise ValueError(f'{path} contains labels beyond the logical recording.')
        width = context.grid.samples_per_chunk(info.sample_rate)
        samples = min(info.total_samples, round(packet.duration * info.sample_rate))
        count = (samples + width - 1) // width
        if count > context.grid.chunk_count(packet.duration):
            raise ValueError(f'{wav}: audio buffers exceed the project grid. Choose a sample-aligned chunk duration.')
        files.append(LabelFile(str(path), rid, packet.audio_content_id, offset,
                               width / info.sample_rate, count, events))
    if errors:
        raise ValueError(f'{len(errors)} label files could not be matched. Check recorder folders.\n'
                         + '\n'.join(errors[:12]))
    if not any(f.events for f in files):
        raise ValueError('No labelled events found.')
    return tuple(files)


def _rank(seconds, size):
    # Avoid assigning an extra chunk at decimal boundaries such as 0.3 / 0.1.
    rank = seconds / size
    nearest = round(rank)
    return nearest if abs(rank - nearest) < 1e-9 else rank


def _species_partition(number, target, files):
    positives = defaultdict(set)
    events = []
    for f in files:
        size = f.chunk_seconds
        key = f.recording, f.content
        for start, end, species, original in f.events:
            if species != target:
                continue
            events.append((f.path, f.recording, f.offset, start, end, original))
            left, right = f.offset + start, f.offset + end
            indices = range(floor(_rank(left, size)), min(f.chunk_count, ceil(_rank(right, size))))
            if not indices:
                raise ValueError(f'{f.path}: {original} is outside the pipeline buffers.')
            positives[key].update(indices)
    if not events:
        raise ValueError(f'No events for {target}.')
    members = Members(tuple(Block.pack(*key, sorted(indices)) for key, indices in sorted(positives.items())))
    annotations = [GroundTruth(m.ref, target, 'present', exact=True) for m in members]
    return Partition(number, target, members, tuple(sorted(annotations)), target, tuple(events))


def prepare_import(catalog, context, files, targets):
    """Build every partition before allowing the UI to commit any of them."""
    catalog.validate_context(context)
    if not targets:
        raise ValueError('Select at least one species.')
    parts = []
    known = {p.species for p in catalog.partitions if p.species}
    for target in targets:
        if target in known:
            raise ValueError(f'{target} already has an imported partition. Remove it before reimporting.')
        known.add(target)
        parts.append(_species_partition(catalog.next_number + len(parts), target, files))
    return replace(catalog, partitions=catalog.partitions + tuple(parts),
                   next_number=catalog.next_number + len(parts), space=context.space,
                   chunk_duration=context.grid.chunk_duration_s)

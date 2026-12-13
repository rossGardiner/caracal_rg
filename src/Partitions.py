"""Project-owned, immutable held-out audio selections and ground truth.

Membership is fixed to the canonical chunk grid and recording content. The
shared embedding store deliberately knows nothing about project partitions.
"""
from bisect import bisect_right
from dataclasses import dataclass, replace
from decimal import Decimal
from math import ceil, isfinite
from os.path import commonpath
from pathlib import Path
from random import Random

from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey

MAX_PARTITION_CHUNKS = 10_000
GT_VALUES = ('present', 'absent', 'uncertain')


def partition_folders(context):
    """Folders containing whole discovered recordings, with recording counts.

    Use existing paths only: no directory scan or audio reads. Include nested
    folders up to the common dataset root, not unrelated ancestors.
    """
    parents = []
    for packet in context.packets.values():
        if not packet.audio_paths:
            continue
        try:
            parents.append(Path(commonpath([Path(path).absolute().parent
                                            for path in packet.audio_paths])))
        except ValueError:
            # A recording spanning different drives has no containing folder.
            continue
    if not parents:
        return ()
    try:
        root = Path(commonpath(parents))
    except ValueError:
        root = None
    counts = {}
    for parent in parents:
        for folder in (parent, *parent.parents):
            counts[folder] = counts.get(folder, 0) + 1
            if folder == root:
                break
    return tuple(sorted((str(folder), count) for folder, count in counts.items()))


class MainChunkIndex:
    """Index the whole dataset using one span per recording, not per chunk."""

    def __init__(self, context):
        self.recordings, self.ends = [], []
        self.duration = 0.0
        total = 0
        for rid, packet in sorted(context.packets.items()):
            if packet.duration is None:
                continue
            count = context.grid.chunk_count(packet.duration)
            if count:
                total += count
                self.recordings.append(rid)
                self.ends.append(total)
                self.duration += packet.duration
        self.count = total

    def page(self, offset, size):
        if not 0 <= offset <= self.count or size < 0:
            raise ValueError('Invalid chunk page.')
        row = bisect_right(self.ends, offset)
        refs = []
        stop = min(self.count, offset + size)
        while offset < stop:
            start = self.ends[row - 1] if row else 0
            end = min(stop, self.ends[row])
            refs.extend(EmbeddingRef(self.recordings[row], i - start) for i in range(offset, end))
            offset = end
            row += 1
        return tuple(refs)


@dataclass(frozen=True, order=True)
class PartitionMember:
    ref: EmbeddingRef
    content_id: str

    def __post_init__(self):
        if not isinstance(self.ref, EmbeddingRef) or not self.content_id:
            raise ValueError('Partition members require identified audio.')

    @property
    def content_key(self):
        return self.content_id, self.ref.chunk_index


@dataclass(frozen=True, order=True)
class GroundTruth:
    ref: EmbeddingRef
    target: str
    value: str

    def __post_init__(self):
        if not isinstance(self.ref, EmbeddingRef) or not self.target.strip() or self.value not in GT_VALUES:
            raise ValueError('Invalid ground-truth annotation.')


@dataclass(frozen=True)
class Partition:
    number: int
    name: str
    members: tuple[PartitionMember, ...]
    annotations: tuple[GroundTruth, ...] = ()

    def __post_init__(self):
        if self.number < 1 or not self.name.strip() or not 0 < len(self.members) <= MAX_PARTITION_CHUNKS:
            raise ValueError('Invalid partition ID, name or size.')
        refs = {m.ref for m in self.members}
        if len(refs) != len(self.members) or len({m.content_key for m in self.members}) != len(self.members):
            raise ValueError('Partition contains duplicate audio.')
        keys = {(a.ref, a.target.casefold()) for a in self.annotations}
        if len(keys) != len(self.annotations) or any(a.ref not in refs for a in self.annotations):
            raise ValueError('Invalid partition annotation membership.')

    @property
    def refs(self):
        return tuple(m.ref for m in self.members)

    def label(self, refs, target, value):
        target = target.strip().casefold()
        refs = frozenset(refs)
        if not refs or not refs <= set(self.refs) or not target or (value is not None and value not in GT_VALUES):
            raise ValueError('Choose partition chunks, a target and a valid annotation.')
        annotations = [a for a in self.annotations if not (a.target.casefold() == target and a.ref in refs)]
        if value is not None:
            annotations.extend(GroundTruth(ref, target, value) for ref in refs)
        return replace(self, annotations=tuple(sorted(annotations)))

    def labels_for(self, target):
        return {a.ref: a.value for a in self.annotations if a.target.casefold() == target.strip().casefold()}


@dataclass(frozen=True)
class ReleasedPartition:
    """Retained annotations, bound to the original audio grid and processing space."""
    space: EmbeddingSpaceKey
    chunk_duration: float
    partition: Partition

    def matches(self, context):
        return self.space == context.space and self.chunk_duration == context.grid.chunk_duration_s


@dataclass(frozen=True)
class PartitionCatalog:
    partitions: tuple[Partition, ...] = ()
    next_number: int = 1
    space: EmbeddingSpaceKey | None = None
    chunk_duration: float | None = None
    # A classifier may choose one fixed reference partition before its first run.
    stability: tuple[tuple[str, int], ...] = ()
    evaluation: tuple[tuple[str, int], ...] = ()
    # Retain ground truth from partitions released into Main, without holding them out.
    released: tuple[ReleasedPartition, ...] = ()

    def __post_init__(self):
        ids = {p.number for p in self.partitions}
        keys = [m.content_key for p in self.partitions for m in p.members]
        refs = [m.ref for p in self.partitions for m in p.members]
        if (len(ids) != len(self.partitions) or self.next_number <= max(ids, default=0)
                or len(keys) != len(set(keys)) or len(refs) != len(set(refs))):
            raise ValueError('Duplicate partition membership or invalid next ID.')
        if self.partitions and (self.space is None or self.chunk_duration is None
                                or not isfinite(self.chunk_duration) or self.chunk_duration <= 0):
            raise ValueError('Partitions require a fixed processing space and chunk grid.')
        for choices in (self.stability, self.evaluation):
            if len(dict(choices)) != len(choices) or any(n not in ids for _, n in choices):
                raise ValueError("Invalid classifier partition selection.")

    def get(self, number):
        return next(p for p in self.partitions if p.number == number)

    def validate_context(self, context):
        if not self.partitions:
            return
        if (context is None or context.space != self.space
                or context.grid.chunk_duration_s != self.chunk_duration):
            raise ValueError('Partitions require the original source and processing configuration.')
        for p in self.partitions:
            for m in p.members:
                packet = context.packets.get(m.ref.recording_id)
                if (packet is None or packet.audio_content_id != m.content_id or packet.duration is None
                        or m.ref.chunk_index >= context.grid.chunk_count(packet.duration)):
                    raise ValueError(f'Partition {p.number} contains missing or changed audio. Restore the source before learning.')

    def membership(self, context):
        """Resolve original members and identical-content aliases, without I/O."""
        self.validate_context(context)
        if not self.partitions:
            return {}
        by_content = {}
        for p in self.partitions:
            for m in p.members:
                by_content.setdefault(m.content_id, []).append((m.ref.chunk_index, p.number))
        return {EmbeddingRef(rid, index): number
                for rid, packet in context.packets.items()
                for index, number in by_content.get(packet.audio_content_id, ())
                if packet.duration is not None and index < context.grid.chunk_count(packet.duration)}

    def original_membership(self):
        return {m.ref: p.number for p in self.partitions for m in p.members}

    def create(self, context, name, *, recording_ids=None, folder=None, start=None, end=None,
               random_count=None, random_percentage=None, seed=0):
        """Sample exactly from eligible canonical chunks, without scanning vectors.

        The time window is recording-relative seconds; only chunks fully inside
        it are eligible (including a short final chunk). A folder restricts
        whole recordings, not individual files of a multi-file recording.
        Percentages apply to unique, unassigned chunks after all restrictions
        and round up to a whole chunk. Count and percentage are alternatives.
        """
        self.validate_context(context)
        if context is None or not name.strip():
            raise ValueError('Select a recording source and enter a partition name.')
        if (start is None) != (end is None) or (start is not None and
                (not isfinite(start) or not isfinite(end) or start < 0 or end <= start)):
            raise ValueError('Enter a valid time window in seconds.')
        if random_count is not None and random_percentage is not None:
            raise ValueError('Choose either a random chunk count or a percentage.')
        if random_percentage is not None and (not isfinite(random_percentage)
                                              or not 0 < random_percentage <= 100):
            raise ValueError('Enter a random percentage greater than 0 and at most 100.')
        if random_count is not None and not 1 <= random_count <= MAX_PARTITION_CHUNKS:
            raise ValueError(f'Select between 1 and {MAX_PARTITION_CHUNKS:,} random chunks.')
        selected = None if recording_ids is None else frozenset(recording_ids)
        directory = Path(folder).absolute() if folder else None
        occupied = {}
        for p in self.partitions:
            for m in p.members:
                occupied.setdefault(m.content_id, set()).add(m.ref.chunk_index)
        # Build compact contiguous ranges; sample integer ranks rather than
        # allocating an object for every chunk in a large recording corpus.
        spans, seen = [], set()
        size = context.grid.chunk_duration_s
        for rid, packet in sorted(context.packets.items()):
            cid = packet.audio_content_id
            if not cid or cid in seen or packet.duration is None or (selected is not None and rid not in selected):
                continue
            if directory and (not packet.audio_paths or not all(
                    Path(path).absolute().is_relative_to(directory) for path in packet.audio_paths)):
                continue
            seen.add(cid)
            count = context.grid.chunk_count(packet.duration)
            lo = 0 if start is None else min(count, ceil(start / size))
            hi = count if end is None or end >= packet.duration else min(count, int(end / size))
            if lo >= hi:
                continue
            for index in sorted(i for i in occupied.get(cid, ()) if lo <= i < hi):
                if lo < index:
                    spans.append((rid, cid, lo, index))
                lo = index + 1
            if lo < hi:
                spans.append((rid, cid, lo, hi))
        total = sum(hi - lo for _, _, lo, hi in spans)
        if random_percentage is not None:
            random_count = ceil(total * Decimal(str(random_percentage)) / 100)
        n = total if random_count is None else random_count
        if not 0 < n <= total:
            raise ValueError(f'Only {total:,} unassigned chunks are eligible.')
        if n > MAX_PARTITION_CHUNKS:
            raise ValueError(f'The selection contains {n:,} chunks. Limit partitions to '
                             f'{MAX_PARTITION_CHUNKS:,} chunks; reduce the sample size or selection area.')
        ranks = iter(range(total) if random_count is None else sorted(Random(seed).sample(range(total), n)))
        rank = next(ranks, None)
        members, offset = [], 0
        for rid, cid, lo, hi in spans:
            stop = offset + hi - lo
            while rank is not None and rank < stop:
                members.append(PartitionMember(EmbeddingRef(rid, lo + rank - offset), cid))
                rank = next(ranks, None)
            offset = stop
            if rank is None:
                break
        # Carry any retained ground truth into a newly held-out selection.
        selected_members = {m.content_key: m.ref for m in members}
        carried, released = {}, []
        for archived in self.released:
            if not archived.matches(context):
                released.append(archived)
                continue
            old = archived.partition
            keys = {m.ref: m.content_key for m in old.members}
            remaining = tuple(m for m in old.members if m.content_key not in selected_members)
            annotations = []
            for a in old.annotations:
                ref = selected_members.get(keys[a.ref])
                if ref is not None:
                    carried[(ref, a.target.casefold())] = replace(a, ref=ref)
                else:
                    annotations.append(a)
            if annotations:
                released.append(replace(archived, partition=replace(old, members=remaining, annotations=tuple(annotations))))
        p = Partition(self.next_number, name.strip(), tuple(members), tuple(sorted(carried.values())))
        return replace(self, partitions=self.partitions + (p,), next_number=p.number + 1,
                       space=context.space, chunk_duration=size, released=tuple(released))

    def remove(self, number):
        self.get(number)
        remaining = tuple(p for p in self.partitions if p.number != number)
        return replace(self, partitions=remaining, space=self.space if remaining else None,
                       chunk_duration=self.chunk_duration if remaining else None,
                       stability=tuple((key, n) for key, n in self.stability if n != number),
                       evaluation=tuple((key, n) for key, n in self.evaluation if n != number))

    def merge(self, number, destination=0):
        """Release into Main, or combine two held-out sets, retaining ground truth.

        A fixed reference cannot be changed. Releasing validation ends future
        validation, but previously committed learning history is untouched.
        """
        if number == 0:
            raise ValueError('Main cannot be merged or removed.')
        source = self.get(number)
        if number == destination:
            raise ValueError('Choose a different destination partition.')
        if number in dict(self.stability).values() or destination in dict(self.stability).values():
            raise ValueError('A fixed reference partition cannot be merged. Keep it held out to preserve stability metrics.')
        if destination == 0:
            archived = self.released
            if source.annotations:
                annotated = {a.ref for a in source.annotations}
                retained = replace(source, members=tuple(m for m in source.members if m.ref in annotated))
                archived += (ReleasedPartition(self.space, self.chunk_duration, retained),)
            return replace(self, released=archived).remove(number)
        if number in dict(self.evaluation).values() or destination in dict(self.evaluation).values():
            raise ValueError('A validation partition can only be merged into Main.')
        target = self.get(destination)
        combined = replace(target, members=target.members + source.members,
                           annotations=tuple(sorted(target.annotations + source.annotations)))
        return replace(self.remove(number), partitions=tuple(
            combined if p.number == destination else p for p in self.partitions if p.number != number))

    def main_labels(self, context, target):
        """Ground truth by content key, for the read-only full dataset view."""
        result = {}
        archived = tuple(a.partition for a in self.released if a.matches(context))
        active = self.partitions if context.space == self.space and context.grid.chunk_duration_s == self.chunk_duration else ()
        for part in archived + active:
            labels = part.labels_for(target)
            for member in part.members:
                if member.ref in labels:
                    result[member.content_key] = labels[member.ref]
                else:
                    result.pop(member.content_key, None)
        return result

    def validate_update(self, updated, classifiers):
        """After classifier creation, permit releases, never new held-out audio.

        Existing evaluation cohorts may be retired but not modified in place.
        """
        if classifiers:
            old = {m for p in self.partitions for m in p.members}
            new = {m for p in updated.partitions for m in p.members}
            if not new <= old:
                raise ValueError('New held-out membership is locked after creating classifiers.')
        for classifier in classifiers:
            cid = classifier.classifier_id
            reference = dict(self.stability).get(cid)
            if reference is not None and (dict(updated.stability).get(cid) != reference or
                    self.get(reference).members != updated.get(reference).members):
                raise ValueError('Fixed reference membership is locked.')
            number = dict(self.evaluation).get(cid)
            if number is None:
                continue
            if dict(updated.evaluation).get(cid) is None and all(p.number != number for p in updated.partitions):
                continue
            if (dict(updated.evaluation).get(cid) != number or
                    self.get(number).members != updated.get(number).members or
                    self.get(number).labels_for(classifier.name) != updated.get(number).labels_for(classifier.name)):
                raise ValueError('Validation ground truth and membership are locked while in use.')

    def replace_partition(self, partition):
        old = self.get(partition.number)
        if old.members != partition.members:
            raise ValueError('Partition membership is immutable.')
        return replace(self, partitions=tuple(partition if p.number == partition.number else p for p in self.partitions))

    def without_classifier(self, classifier_id):
        return replace(self, stability=tuple((key, n) for key, n in self.stability if key != classifier_id),
                       evaluation=tuple((key, n) for key, n in self.evaluation if key != classifier_id))

    def with_stability(self, classifier_id, number):
        choices = dict(self.stability)
        if number is None:
            choices.pop(classifier_id, None)
        else:
            from src.LearningMetrics import PROBE_SIZE
            if not 2 <= len(self.get(number).members) <= PROBE_SIZE:
                raise ValueError(f'Reference partitions must contain 2–{PROBE_SIZE:,} chunks.')
            choices[classifier_id] = number
        return replace(self, stability=tuple(sorted(choices.items())))

    def with_evaluation(self, classifier_id, number, target):
        choices = dict(self.evaluation)
        if number is None:
            choices.pop(classifier_id, None)
        else:
            labels = self.get(number).labels_for(target)
            if len(labels) != len(self.get(number).members) or not {"present", "absent"} <= set(labels.values()):
                raise ValueError("Annotate every chunk for this target, including at least one present and one absent example.")
            choices[classifier_id] = number
        return replace(self, evaluation=tuple(sorted(choices.items())))

    def to_dict(self):
        def ref(r):
            return {'recording_id': r.recording_id, 'chunk_index': r.chunk_index}
        def encode(p):
            return {'number': p.number, 'name': p.name,
                    'members': [{'ref': ref(m.ref), 'content_id': m.content_id} for m in p.members],
                    'annotations': [{'ref': ref(a.ref), 'target': a.target, 'value': a.value} for a in p.annotations]}
        return {'next_number': self.next_number, 'space': None if self.space is None else
                {'pipeline_hash': self.space.pipeline_hash, 'embedding_name': self.space.embedding_name},
                'chunk_duration': self.chunk_duration, 'stability': dict(self.stability), 'evaluation': dict(self.evaluation),
                'partitions': [encode(p) for p in self.partitions],
                'released': [{'space': {'pipeline_hash': a.space.pipeline_hash, 'embedding_name': a.space.embedding_name},
                              'chunk_duration': a.chunk_duration, 'partition': encode(a.partition)}
                             for a in self.released]}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError('Invalid project partitions.')
        def decode(p):
            return Partition(p['number'], p['name'],
                tuple(PartitionMember(EmbeddingRef(**m['ref']), m['content_id']) for m in p['members']),
                tuple(GroundTruth(EmbeddingRef(**a['ref']), a['target'], a['value']) for a in p.get('annotations', ())))
        parts = tuple(decode(p) for p in data.get('partitions', ()))
        return cls(parts, data.get('next_number', 1),
                   EmbeddingSpaceKey(**data['space']) if data.get('space') else None,
                   data.get('chunk_duration'), tuple(sorted(data.get('stability', {}).items())),
                   tuple(sorted(data.get('evaluation', {}).items())),
                   tuple(ReleasedPartition(EmbeddingSpaceKey(**a['space']), a['chunk_duration'], decode(a['partition']))
                         for a in data.get('released', ())))

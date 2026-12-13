"""Project-owned, immutable held-out audio selections and ground truth.

Membership is fixed to the canonical chunk grid and recording content. The
shared embedding store deliberately knows nothing about project partitions.
"""
from array import array
from bisect import bisect_right
from dataclasses import dataclass, replace
from math import ceil, isfinite
from os.path import commonpath
from pathlib import Path

from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
from src.PartitionMembers import Block, Members, Membership, PartitionMember, validate_disjoint
from src.PartitionSampling import available_spans, sample_members

GT_VALUES = ('present', 'absent', 'uncertain', 'assumed absent')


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
    """Index unassigned spans, including gaps between overlapping test sets."""

    def __init__(self, context, partitions=()):
        self.recordings = []
        self.starts, self.ends = array('Q'), array('Q')
        self.duration = 0.0
        total = 0
        occupied = {}
        for part in partitions:
            for block in part.members.blocks:
                occupied.setdefault(block.content, []).append(block)
        size = context.grid.chunk_duration_s
        for rid, packet in sorted(context.packets.items()):
            if packet.duration is None:
                continue
            count = context.grid.chunk_count(packet.duration)
            window = (rid, packet.audio_content_id, 0, count)
            for _, _, lo, hi in available_spans((window,), occupied):
                total += hi - lo
                self.recordings.append(rid)
                self.starts.append(lo)
                self.ends.append(total)
                self.duration += min(packet.duration, hi * size) - lo * size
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
            refs.extend(EmbeddingRef(self.recordings[row], self.starts[row] + i - start) for i in range(offset, end))
            offset = end
            row += 1
        return tuple(refs)


@dataclass(frozen=True, order=True)
class GroundTruth:
    ref: EmbeddingRef
    target: str
    value: str
    exact: bool = False

    @property
    def key(self):
        return self.target if self.exact else self.target.casefold()

    def matches(self, target):
        return self.target == target if self.exact else self.target.casefold() == target.casefold()

    def __post_init__(self):
        if not isinstance(self.ref, EmbeddingRef) or not self.target.strip() or self.value not in GT_VALUES:
            raise ValueError('Invalid ground-truth annotation.')


@dataclass(frozen=True)
class Partition:
    number: int
    name: str
    members: Members
    annotations: tuple[GroundTruth, ...] = ()
    species: str = ''
    # Original file, logical recording, file offset, local start/end and raw label.
    events: tuple = ()
    usage: str = 'Test'

    def __post_init__(self):
        if not isinstance(self.members, Members):
            object.__setattr__(self, 'members', Members.from_members(self.members))
        if self.number < 1 or not self.name.strip() or not self.members:
            raise ValueError('Invalid partition ID, name or size.')
        if self.usage not in ('Train', 'Test') or (self.species and self.usage != 'Test'):
            raise ValueError('Invalid partition usage.')
        if self.species and any(not a.matches(self.species) for a in self.annotations):
            raise ValueError('An imported partition can only contain its own species.')
        refs = Membership((self,))
        keys = {(a.ref, a.key) for a in self.annotations}
        if len(keys) != len(self.annotations) or any(a.ref not in refs for a in self.annotations):
            raise ValueError('Invalid partition annotation membership.')

    @property
    def refs(self):
        return tuple(m.ref for m in self.members)

    def label(self, refs, target, value):
        target = target.strip()
        refs = frozenset(refs)
        if not refs or not refs <= Membership((self,)).keys() or not target or (value is not None and value not in GT_VALUES):
            raise ValueError('Choose partition chunks, a target and a valid annotation.')
        annotations = [a for a in self.annotations if not (a.matches(target) and a.ref in refs)]
        if value is not None:
            annotations.extend(GroundTruth(ref, target, value, bool(self.species)) for ref in refs)
        return replace(self, annotations=tuple(sorted(annotations)))

    def merge_species(self, source):
        """Use the destination species for scoring and retain all original events."""
        # Keep existing compact blocks. Only examine individual indices in
        # source blocks that overlap a destination block of the same audio.
        members, aliases = self.members.union(source.members)
        values = self.labels_for(self.species)
        for annotation in source.annotations:
            ref = aliases.get(annotation.ref, annotation.ref)
            previous = values.get(ref)
            if previous is None or previous == 'assumed absent':
                values[ref] = annotation.value
            elif annotation.value != previous and annotation.value != 'assumed absent':
                raise ValueError(f'Conflicting labels at {ref.recording_id}, chunk {ref.chunk_index}. '
                                 'Review the labels before merging.')
        annotations = tuple(GroundTruth(ref, self.species, value, exact=True)
                            for ref, value in sorted(values.items()))
        return replace(self, members=members, annotations=annotations, events=self.events + source.events)

    def labels_for(self, target):
        return {a.ref: a.value for a in self.annotations if a.matches(target.strip())}


@dataclass(frozen=True)
class ReleasedPartition:
    """Retained annotations, bound to the original audio grid and processing space."""
    space: EmbeddingSpaceKey
    chunk_duration: float
    partition: Partition

    def matches(self, context):
        return self.space == context.space and self.chunk_duration == context.grid.chunk_duration_s


@dataclass(frozen=True)
class ChunkSelection:
    """A membership lookup or its complement within the prepared recordings."""
    membership: Membership
    invert: bool

    def __contains__(self, ref):
        return (ref in self.membership) != self.invert

    def includes_recording(self, recording_id):
        """A complement may include any recording. Check individual chunks later."""
        return self.invert or recording_id in self.membership.rows


@dataclass(frozen=True)
class PartitionCatalog:
    partitions: tuple[Partition, ...] = ()
    next_number: int = 1
    space: EmbeddingSpaceKey | None = None
    chunk_duration: float | None = None
    # A classifier may choose one fixed reference partition before its first run.
    stability: tuple[tuple[str, int], ...] = ()
    # Retain ground truth from partitions released into Main, without holding them out.
    released: tuple[ReleasedPartition, ...] = ()
    # Missing classifier entries use Main (0) and every Train partition.
    training: tuple[tuple[str, tuple[int, ...]], ...] = ()

    def __post_init__(self):
        ids = {p.number for p in self.partitions}
        if len(ids) != len(self.partitions) or self.next_number <= max(ids, default=0):
            raise ValueError('Duplicate partition membership or invalid next ID.')
        if len(self.partitions) > 1:
            ordinary = tuple(b for p in self.partitions if not p.species for b in p.members.blocks)
            validate_disjoint(ordinary)
            species = set()
            for p in self.partitions:
                if p.species:
                    if p.species in species:
                        raise ValueError('Duplicate species partition.')
                    species.add(p.species)
                    if ordinary:
                        validate_disjoint(ordinary + p.members.blocks)
        if self.partitions and (self.space is None or self.chunk_duration is None
                                or not isfinite(self.chunk_duration) or self.chunk_duration <= 0):
            raise ValueError('Partitions require a fixed processing space and chunk grid.')
        if len(dict(self.training)) != len(self.training):
            raise ValueError('Duplicate training selection.')
        for _, numbers in self.training:
            if not numbers or len(set(numbers)) != len(numbers) or not set(numbers) <= self.train_ids:
                raise ValueError('Select at least one valid Train partition.')
        test_ids = {p.number for p in self.tests}
        if len(dict(self.stability)) != len(self.stability) or any(n not in test_ids for _, n in self.stability):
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
            for block in p.members.blocks:
                packet = context.packets.get(block.recording)
                if (packet is None or packet.audio_content_id != block.content or packet.duration is None
                        or int(block.indices[-1]) >= context.grid.chunk_count(packet.duration)):
                    raise ValueError(f'Partition {p.number} contains missing or changed audio. Restore the source before learning.')

    def membership(self, context):
        """Resolve original members and identical-content aliases, without I/O."""
        self.validate_context(context)
        return Membership(self.partitions, context)

    @property
    def tests(self):
        return tuple(p for p in self.partitions if p.usage == 'Test')

    @property
    def train_ids(self):
        return {0} | {p.number for p in self.partitions if p.usage == 'Train'}

    def training_for(self, classifier_id):
        return set(dict(self.training).get(classifier_id, self.train_ids))

    def with_training(self, classifier_id, numbers):
        choices = dict(self.training)
        numbers = tuple(sorted(set(numbers)))
        if set(numbers) == self.train_ids:
            choices.pop(classifier_id, None)
        else:
            choices[classifier_id] = numbers
        return replace(self, training=tuple(sorted(choices.items())))

    def _selection(self, context, numbers, *, exclude=False):
        # Main is the complement of all named partitions. Resolving only
        # one side keeps selections compact even for very large datasets.
        main = 0 in numbers
        parts = tuple(p for p in self.partitions if (p.number in numbers) != main)
        return ChunkSelection(Membership(parts, context), main != exclude)

    def training_exclusions(self, classifier_id, context):
        self.validate_context(context)
        return self._selection(context, self.training_for(classifier_id), exclude=True)

    def scan_choices(self):
        return [('all', 'All data'), ('train', 'Training data'), ('test', 'Test data'),
                (0, 'Main')] + [(p.number, f'{p.number} — {p.name}') for p in self.partitions]

    def detection_selection(self, context, scope):
        # The cache lists every recording alias. A named test must count
        # only its original references, just as the labelled cohort does.
        for part in self.tests:
            if scope == part.number:
                self.validate_context(context)
                return Membership((part,))
        return self.scan_selection(context, scope)

    def scan_selection(self, context, scope):
        if scope == 'all':
            return None
        self.validate_context(context)
        if scope == 'train':
            numbers = self.train_ids
        elif scope == 'test':
            numbers = {p.number for p in self.tests}
        elif scope == 0 or any(p.number == scope for p in self.partitions):
            numbers = {scope}
        else:
            raise ValueError('The selected partition no longer exists.')
        return self._selection(context, numbers)

    def held_out(self, context):
        self.validate_context(context)
        return Membership(self.tests, context)

    def original_held_out(self):
        return Membership(self.tests)

    def original_membership(self):
        return Membership(self.partitions)

    def create(self, context, name, *, recording_ids=None, folder=None, start=None, end=None,
               random_count=None, random_percentage=None, seed=0, usage='Test'):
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
        if random_count is not None and random_count < 1:
            raise ValueError('Select at least one random chunk.')
        selected = None if recording_ids is None else frozenset(recording_ids)
        directory = Path(folder).absolute() if folder else None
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
            spans.append((rid, cid, lo, hi))
        members = sample_members(spans, self.partitions, random_count, random_percentage, seed)
        # Resolve only previously annotated chunks, including content aliases.
        selected_by_content = {b.content: b for b in members.blocks}
        carried, released = {}, []
        for archived in self.released:
            if not archived.matches(context):
                released.append(archived)
                continue
            old = archived.partition
            keys = {m.ref: m.content_key for m in old.members}
            selected_members = {}
            for cid, index in keys.values():
                block = selected_by_content.get(cid)
                if block and block.contains(index):
                    selected_members[cid, index] = EmbeddingRef(block.recording, index)
            remaining = tuple(m for m in old.members if m.content_key not in selected_members)
            annotations = []
            for a in old.annotations:
                ref = selected_members.get(keys[a.ref])
                if ref is not None:
                    carried[(ref, a.key)] = replace(a, ref=ref)
                else:
                    annotations.append(a)
            if annotations:
                released.append(replace(archived, partition=replace(old, members=remaining, annotations=tuple(annotations))))
        p = Partition(self.next_number, name.strip(), members, tuple(sorted(carried.values())), usage=usage)
        return replace(self, partitions=self.partitions + (p,), next_number=p.number + 1,
                       space=context.space, chunk_duration=size, released=tuple(released))

    def remove(self, number):
        if any(number in numbers for _, numbers in self.training):
            raise ValueError('This Train partition is selected by a classifier.')
        self.get(number)
        remaining = tuple(p for p in self.partitions if p.number != number)
        return replace(self, partitions=remaining, space=self.space if remaining else None,
                       chunk_duration=self.chunk_duration if remaining else None,
                       stability=tuple((key, n) for key, n in self.stability if n != number))

    def merge(self, number, destination=0):
        """Release into Main, or combine two held-out sets, retaining ground truth.

        A fixed reference cannot be changed. Past test counts stay in learning history.
        """
        if number == 0:
            raise ValueError('Main cannot be merged or removed.')
        source = self.get(number)
        if number == destination:
            raise ValueError('Choose a different destination partition.')
        if number in dict(self.stability).values() or destination in dict(self.stability).values():
            raise ValueError('A fixed reference partition cannot be merged. Keep it held out to preserve stability metrics.')
        if source.usage == 'Train' and any((number in numbers) != (destination in numbers)
                                            for _, numbers in self.training):
            raise ValueError('Merging these partitions would change a classifier’s training selection.')
        if destination == 0:
            archived = self.released
            if source.annotations:
                annotated = {a.ref for a in source.annotations}
                contents = {b.recording: b.content for b in source.members.blocks}
                retained = replace(source, members=Members.from_members(
                    PartitionMember(ref, contents[ref.recording_id]) for ref in sorted(annotated)))
                archived += (ReleasedPartition(self.space, self.chunk_duration, retained),)
            return replace(self, released=archived).remove(number)
        target = self.get(destination)
        if source.usage != target.usage:
            raise ValueError('Train and Test partitions cannot be combined.')
        if bool(source.species) != bool(target.species):
            raise ValueError('Imported species can only be combined with other imported species.')
        if target.species:
            combined = target.merge_species(source)
        else:
            combined = replace(target, members=target.members + source.members,
                               annotations=tuple(sorted(target.annotations + source.annotations)))
        # If both Train partitions were selected, the destination now covers both.
        updated = replace(self, training=tuple((cid, tuple(n for n in ids if n != number))
                                               for cid, ids in self.training))
        return replace(updated.remove(number), partitions=tuple(
            combined if p.number == destination else p for p in self.partitions if p.number != number))

    def main_labels(self, context, target):
        """Ground truth by content key, for the read-only full dataset view."""
        result = {}
        archived = tuple(a.partition for a in self.released if a.matches(context))
        active = self.partitions if context.space == self.space and context.grid.chunk_duration_s == self.chunk_duration else ()
        for part in archived:
            if part.species and not part.labels_for(target):
                continue
            labels = part.labels_for(target)
            for member in part.members:
                if member.ref in labels:
                    result[member.content_key] = labels[member.ref]
                else:
                    result.pop(member.content_key, None)
        # Creation transfers archived annotations out of Main. Active partitions
        # only need to contribute annotations matching the selected target.
        for part in active:
            content = {b.recording: b.content for b in part.members.blocks}
            for ref, value in part.labels_for(target).items():
                result[content[ref.recording_id], ref.chunk_index] = value
        return result

    def validate_update(self, updated, classifiers):
        """After classifier creation, permit releases, never new held-out audio.

        Test annotations can change independently of training.
        """
        if classifiers:
            # Label edits, releases and merges reuse immutable blocks. Only
            # unfamiliar blocks need a chunk-level subset check.
            known = {b for p in self.tests for b in p.members.blocks}
            for part in updated.tests:
                for block in part.members.blocks:
                    if block in known:
                        continue
                    candidates = [b for b in known if b.recording == block.recording and b.content == block.content]
                    if any(not any(b.contains(int(i)) for b in candidates) for i in block.indices):
                        raise ValueError('New held-out membership is locked after creating classifiers.')
        for classifier in classifiers:
            cid = classifier.classifier_id
            reference = dict(self.stability).get(cid)
            if reference is not None and (dict(updated.stability).get(cid) != reference or
                    self.get(reference).members != updated.get(reference).members):
                raise ValueError('Fixed reference membership is locked.')

    def replace_partition(self, partition):
        old = self.get(partition.number)
        if old.usage != partition.usage or old.members != partition.members or old.species != partition.species or old.events != partition.events:
            raise ValueError('Partition membership is immutable.')
        return replace(self, partitions=tuple(partition if p.number == partition.number else p for p in self.partitions))

    def without_classifier(self, classifier_id):
        return replace(self, training=tuple((key, ids) for key, ids in self.training if key != classifier_id),
                       stability=tuple((key, n) for key, n in self.stability if key != classifier_id))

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

    def to_dict(self):
        def ref(r):
            return {'recording_id': r.recording_id, 'chunk_index': r.chunk_index}
        def encode(p):
            return {'number': p.number, 'name': p.name,
                    'species': p.species, 'events': p.events, 'usage': p.usage,
                    'blocks': [b.encode() for b in p.members.blocks],
                    'annotations': [{'ref': ref(a.ref), 'target': a.target, 'value': a.value, 'exact': a.exact} for a in p.annotations]}
        return {'next_number': self.next_number, 'space': None if self.space is None else
                {'pipeline_hash': self.space.pipeline_hash, 'embedding_name': self.space.embedding_name},
                'training': dict(self.training),
                'chunk_duration': self.chunk_duration, 'stability': dict(self.stability),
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
                Members(tuple(Block.decode(row) for row in p['blocks'])) if 'blocks' in p else
                Members.from_members(PartitionMember(EmbeddingRef(**m['ref']), m['content_id']) for m in p['members']),
                tuple(GroundTruth(EmbeddingRef(**a['ref']), a['target'], a['value'],
                                  a.get('exact', False)) for a in p.get('annotations', ())),
                p.get('species', ''), tuple(tuple(row) for row in p.get('events', ())), p.get('usage', 'Test'))
        parts = tuple(decode(p) for p in data.get('partitions', ()))
        return cls(parts, data.get('next_number', 1),
                   EmbeddingSpaceKey(**data['space']) if data.get('space') else None,
                   data.get('chunk_duration'), tuple(sorted(data.get('stability', {}).items())),
                   tuple(ReleasedPartition(EmbeddingSpaceKey(**a['space']), a['chunk_duration'], decode(a['partition']))
                         for a in data.get('released', ())),
                   tuple(sorted((key, tuple(ids)) for key, ids in data.get('training', {}).items())))

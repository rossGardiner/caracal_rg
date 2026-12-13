"""Ordered immutable chunk selections. Only materialize references on demand."""
from base64 import b64decode, b64encode
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import accumulate, groupby
from heapq import merge

import numpy as np

from src.EmbeddingCorpus import EmbeddingRef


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


@dataclass(frozen=True)
class Block:
    recording: str
    content: str
    data: range | bytes

    def __post_init__(self):
        if not isinstance(self.recording, str) or not isinstance(self.content, str) or not self.content:
            raise ValueError('Invalid recording identity.')
        if isinstance(self.data, range):
            if self.data.step != 1 or self.data.start < 0 or not self.data:
                raise ValueError('Invalid chunk range.')
        else:
            values = self.indices
            if not len(values) or np.any(values[1:] <= values[:-1]):
                raise ValueError('Expected increasing chunk indices.')

    @property
    def indices(self):
        if isinstance(self.data, range):
            return self.data
        return np.frombuffer(self.data, dtype='<u8')

    @classmethod
    def pack(cls, recording, content, indices):
        values = np.fromiter(indices, dtype='<u8')
        if len(values) and np.all(values[1:] == values[:-1] + 1):
            return cls(recording, content, range(int(values[0]), int(values[-1]) + 1))
        return cls(recording, content, values.tobytes())

    def contains(self, index):
        if isinstance(self.data, range):
            return index in self.data
        values = self.indices
        pos = bisect_left(values, index)
        return pos < len(values) and int(values[pos]) == index

    def overlaps(self, other):
        a, b = self.indices, other.indices
        if a[-1] < b[0] or b[-1] < a[0]:
            return False
        if isinstance(a, range):
            return bisect_left(b, a.start) < bisect_left(b, a.stop)
        if isinstance(b, range):
            return other.overlaps(self)
        return bool(np.intersect1d(a, b, assume_unique=True).size)

    def encode(self):
        data = self.data
        selection = [data.start, data.stop] if isinstance(data, range) else b64encode(data).decode('ascii')
        return [self.recording, self.content, selection]

    @classmethod
    def decode(cls, row):
        recording, content, selection = row
        if isinstance(selection, list):
            start, stop = selection
            return cls(recording, content, range(start, stop))
        return cls(recording, content, b64decode(selection, validate=True))


def validate_disjoint(blocks):
    contents = {}
    for block in blocks:
        if contents.setdefault(block.recording, block.content) != block.content:
            raise ValueError('Inconsistent content identity for partition recording.')
    for attr in ('recording', 'content'):
        seen = {}
        for block in blocks:
            previous = seen.setdefault(getattr(block, attr), [])
            if any(block.overlaps(other) for other in previous):
                raise ValueError('Duplicate partition membership.')
            previous.append(block)


@dataclass(frozen=True)
class Members(Sequence):
    blocks: tuple[Block, ...]
    ends: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        validate_disjoint(self.blocks)
        ends = accumulate(len(b.indices) for b in self.blocks)
        object.__setattr__(self, 'ends', tuple(ends))

    @classmethod
    def from_members(cls, members):
        # Legacy files and merges can contain out-of-order runs.
        blocks = []
        for (rid, cid), group in groupby(members, lambda m: (m.ref.recording_id, m.content_id)):
            run = []
            for member in group:
                i = member.ref.chunk_index
                if run and i <= run[-1]:
                    blocks.append(Block.pack(rid, cid, run))
                    run = []
                run.append(i)
            blocks.append(Block.pack(rid, cid, run))
        return cls(tuple(blocks))

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = bisect_right(self.ends, index)
        block = self.blocks[row]
        offset = index - (self.ends[row - 1] if row else 0)
        return PartitionMember(EmbeddingRef(block.recording, int(block.indices[offset])), block.content)

    def __iter__(self):
        for block in self.blocks:
            for i in block.indices:
                yield PartitionMember(EmbeddingRef(block.recording, int(i)), block.content)

    def __add__(self, other):
        return Members(self.blocks + other.blocks)

    def union(self, other):
        """Keep the first reference for shared audio and map any recording aliases."""
        existing = {}
        for block in self.blocks:
            existing.setdefault(block.content, []).append(block)
        additions, aliases = [], {}
        for block in other.blocks:
            overlaps = [b for b in existing.get(block.content, ()) if b.overlaps(block)]
            if not overlaps:
                additions.append(block)
                continue
            remaining = []
            for index in block.indices:
                index = int(index)
                match = next((b for b in overlaps if b.contains(index)), None)
                if match is None:
                    remaining.append(index)
                elif match.recording != block.recording:
                    aliases[EmbeddingRef(block.recording, index)] = EmbeddingRef(match.recording, index)
            if remaining:
                additions.append(Block.pack(block.recording, block.content, remaining))
        return Members(self.blocks + tuple(additions)), aliases

    def duration(self, context):
        size = context.grid.chunk_duration_s
        total = len(self) * size
        for block in self.blocks:
            end = context.packets[block.recording].duration
            total -= max(0, (int(block.indices[-1]) + 1) * size - end)
        return total


class Membership(Mapping):
    """Read-only lookup by recording, optionally including identical audio."""
    def __init__(self, partitions, context=None):
        self.rows = {}
        by_content = {}
        for part in partitions:
            for block in part.members.blocks:
                if context is None:
                    self.rows.setdefault(block.recording, []).append((block, part.number, len(block.indices)))
                else:
                    by_content.setdefault(block.content, []).append((block, part.number))
        if by_content:
            for rid, packet in context.packets.items():
                if packet.duration is None or packet.audio_content_id not in by_content:
                    continue
                limit = context.grid.chunk_count(packet.duration)
                self.rows[rid] = [(b, number, bisect_left(b.indices, limit))
                                  for b, number in by_content[packet.audio_content_id]]

    def numbers(self, ref):
        return tuple(number for block, number, count in self.rows.get(ref.recording_id, ())
                     if count and ref.chunk_index <= block.indices[count - 1] and block.contains(ref.chunk_index))

    def __contains__(self, ref):
        return any(count and ref.chunk_index <= block.indices[count - 1] and block.contains(ref.chunk_index)
                   for block, _, count in self.rows.get(ref.recording_id, ()))

    def __getitem__(self, ref):
        numbers = self.numbers(ref)
        if not numbers:
            raise KeyError(ref)
        return numbers[0] if len(numbers) == 1 else numbers

    def __iter__(self):
        for rid, rows in self.rows.items():
            streams = (block.indices[:count] for block, _, count in rows)
            for i, _ in groupby(merge(*streams)):
                yield EmbeddingRef(rid, int(i))

    def __len__(self):
        if all(len(rows) <= 1 for rows in self.rows.values()):
            return sum(n for rows in self.rows.values() for _, _, n in rows)
        return sum(1 for _ in self)

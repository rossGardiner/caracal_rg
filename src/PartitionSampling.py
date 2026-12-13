"""Sample by rank from unassigned recording spans without expanding held-out ranges."""
from bisect import bisect_left
from decimal import Decimal
from heapq import merge
from itertools import groupby
from math import ceil
from random import Random

from src.PartitionMembers import Block, Members


def _occupied_ranges(block, lo, hi):
    indices = block.indices
    if isinstance(indices, range):
        if indices.start < hi and indices.stop > lo:
            yield max(lo, indices.start), min(hi, indices.stop)
    else:
        for i in indices[bisect_left(indices, lo):bisect_left(indices, hi)]:
            yield int(i), int(i) + 1


def available_spans(windows, occupied):
    for rid, cid, lo, hi in windows:
        runs = (_occupied_ranges(b, lo, hi) for b in occupied.get(cid, ()))
        for start, stop in merge(*runs):
            if lo < start:
                yield rid, cid, lo, start
            lo = max(lo, stop)
        if lo < hi:
            yield rid, cid, lo, hi


def _selected_indices(spans, ranks):
    iterator = iter(ranks)
    rank = next(iterator, None)
    offset = 0
    for rid, cid, lo, hi in spans:
        stop = offset + hi - lo
        while rank is not None and rank < stop:
            yield (rid, cid), lo + rank - offset
            rank = next(iterator, None)
        if rank is None:
            break
        offset = stop


def sample_members(windows, partitions, count, percentage, seed):
    occupied = {}
    for part in partitions:
        for block in part.members.blocks:
            occupied.setdefault(block.content, []).append(block)
    total = sum(hi - lo for _, _, lo, hi in available_spans(windows, occupied))
    if percentage is not None:
        count = ceil(total * Decimal(str(percentage)) / 100)
    if count is None:
        count = total
    if not 0 < count <= total:
        raise ValueError(f'Only {total:,} unassigned chunks are eligible.')
    if count == total and not occupied:
        return Members(tuple(Block(rid, cid, range(lo, hi)) for rid, cid, lo, hi in windows))

    # Preserve seeded Python sampling and dataset order across project versions.
    ranks = range(total) if count == total else sorted(Random(seed).sample(range(total), count))
    selected = _selected_indices(available_spans(windows, occupied), ranks)
    return Members(tuple(Block.pack(rid, cid, (i for _, i in group))
                         for (rid, cid), group in groupby(selected, lambda item: item[0])))

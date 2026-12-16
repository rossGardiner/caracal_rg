"""Temporary, seekable score pages for one confidence histogram."""
from random import Random
from struct import Struct, error as StructError
from tempfile import TemporaryFile

from src.EmbeddingCorpus import EmbeddingRef
from src.LearningMetrics import CONFIDENCE_BINS, confidence_bin


# One row per eligible chunk. Keep recording names once, never store vectors.
_ROW = Struct('<IId')


class ConfidenceIndex:
    def __init__(self, *, rebuilt=False):
        self.rebuilt = rebuilt
        self.counts = [0] * CONFIDENCE_BINS
        self._files = {}
        self._recordings = {}
        self._names = ()
        self.error = ''

    @classmethod
    def rebuild(cls, rows):
        scores = cls(rebuilt=True)
        try:
            for ref, score in rows:
                scores.add(ref, score)
                if scores.error:
                    break
            return scores.finish()
        except Exception:
            scores.close()
            raise

    def add(self, ref, score):
        if self.error:
            return
        index = confidence_bin(score)
        number = self._recordings.setdefault(ref.recording_id, len(self._recordings))
        try:
            if index not in self._files:
                self._files[index] = TemporaryFile()
            self._files[index].write(_ROW.pack(number, ref.chunk_index, score))
            self.counts[index] += 1
        except (OSError, StructError) as exc:
            self._unavailable(exc)

    def finish(self):
        try:
            for stream in self._files.values():
                stream.flush()
        except OSError as exc:
            self._unavailable(exc)
        self._names = tuple(self._recordings)
        self._recordings.clear()
        return self

    def _unavailable(self, exc):
        # A full temporary drive must not discard a successful training run.
        self.error = f'Cannot store temporary chunk scores: {exc}'
        self.close()

    def close(self):
        for stream in self._files.values():
            try:
                stream.close()
            except OSError:
                pass  # Temporary files, with no data to preserve.
        self._files.clear()
        self._names = ()
        self._recordings.clear()

    def page(self, bins, offset, limit):
        """Read only the requested rows, highest confidence bin first."""
        rows = []
        for index in reversed(bins):
            count = self.counts[index]
            if offset >= count:
                offset -= count
                continue
            if index not in self._files:
                raise OSError('Chunk scores have expired')
            stream = self._files[index]
            stream.seek(offset * _ROW.size)
            size = min(count - offset, limit - len(rows)) * _ROW.size
            data = stream.read(size)
            if len(data) != size:
                raise OSError('Incomplete temporary score file')
            rows.extend((EmbeddingRef(self._names[n], chunk), score)
                        for n, chunk, score in _ROW.iter_unpack(data))
            if len(rows) == limit:
                break
            offset = 0
        return rows


class ConfidenceRows:
    """A stable view of the selected bins, shared by the table and the player."""

    def __init__(self, scores, bins):
        self.scores = scores
        self.bins = tuple(sorted(set(bins)))
        self.total = sum(scores.counts[i] for i in self.bins)

    def __len__(self):
        return self.total

    def __getitem__(self, offset):
        if not 0 <= offset < self.total:
            raise IndexError(offset)
        return self.scores.page(self.bins, offset, 1)[0]

    def page(self, offset, limit):
        return self.scores.page(self.bins, offset, limit)

    def sample(self, count, label_for, *, rng=None):
        """Draw uniformly from unlabelled chunks across all selected bins."""
        if count <= 0 or not self.total:
            return ()
        rng = rng or Random()
        page_size = 4096
        # Usually few labels have changed since scoring. Try a small random
        # sample of offsets first, allowing spare draws for those labels.
        if count * 2 < min(self.total, page_size):
            selected = []
            for offset in rng.sample(range(self.total), 2 * count):
                row = self[offset]
                if label_for(row[0]) is None:
                    selected.append(row)
                    if len(selected) == count:
                        return tuple(selected)

        # For large requests or heavily reviewed selections, start over with
        # a uniform reservoir. This avoids a random disk seek per skipped row.
        selected = []
        seen = 0
        for start in range(0, self.total, page_size):
            for row in self.page(start, page_size):
                if label_for(row[0]) is not None:
                    continue
                seen += 1
                if len(selected) < count:
                    selected.append(row)
                else:
                    position = rng.randrange(seen)
                    if position < count:
                        selected[position] = row
        rng.shuffle(selected)
        return tuple(selected)

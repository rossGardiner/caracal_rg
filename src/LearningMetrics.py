"""Small, serialisable active-learning diagnostics; no GUI or model dependencies."""
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import heapq
import math
import random

import numpy as np

from src.EmbeddingCorpus import EmbeddingRef

REASONS = ('uncertain', 'likely_positive', 'random')
PROBE_SIZE = 256
HISTOGRAM_BINS = 10
# Limit input matrix size, including for high-dimensional audio embeddings.
MAX_DIAGNOSTIC_BATCH_BYTES = 8 * 1024 * 1024
MAX_SCORING_BATCH_BYTES = 32 * 1024 * 1024


def bounded_batch_size(requested, dimension, byte_limit):
    return max(1, min(requested, byte_limit // (4 * max(1, dimension))))


def finite_curve_data(values):
    """Return finite points and a connection mask that preserves missing-round gaps."""
    points = [(i, value) for i, value in enumerate(values, 1)
              if value is not None and math.isfinite(value)]
    x = [i for i, _ in points]
    y = [value for _, value in points]
    connect = [right == left + 1 for left, right in zip(x, x[1:])]
    if x:
        connect.append(False)
    return x, y, np.asarray(connect, dtype=bool)


@dataclass(frozen=True)
class ProbeRefs:
    global_refs: tuple[EmbeddingRef, ...] = ()
    target_refs: tuple[EmbeddingRef, ...] = ()

    def __post_init__(self):
        for refs in (self.global_refs, self.target_refs):
            if (len(refs) > PROBE_SIZE or len(set(refs)) != len(refs)
                    or not all(isinstance(ref, EmbeddingRef) for ref in refs)):
                raise ValueError('Invalid learning reference sample')

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(*(tuple(EmbeddingRef(**ref) for ref in data.get(key, ()))
                     for key in ('global_refs', 'target_refs')))


@dataclass(frozen=True)
class ReviewCounts:
    positive: int = 0
    negative: int = 0
    skipped: int = 0
    remaining: int = 0

    def __post_init__(self):
        if any(not isinstance(n, int) or n < 0 for n in asdict(self).values()):
            raise ValueError('Invalid review counts')

    @property
    def labelled(self):
        return self.positive + self.negative

    @property
    def total(self):
        return self.labelled + self.skipped + self.remaining

    @property
    def yield_percent(self):
        return 100 * self.positive / self.labelled if self.labelled else None


def review_counts(queue, label_for, skipped_refs=()):
    """Count current dispositions, not clicks; revising a label never double-counts."""
    counts = {reason: [0, 0, 0, 0] for reason in REASONS}
    for candidate in queue:
        label = label_for(candidate.ref)
        index = (0 if label is not None and label.name == 'POSITIVE' else
                 1 if label is not None else 2 if candidate.ref in skipped_refs else 3)
        counts[candidate.reason.value][index] += 1
    return tuple(ReviewCounts(*counts[reason]) for reason in REASONS)


def total_review(counts):
    return ReviewCounts(*(sum(getattr(row, key) for row in counts)
                          for key in ('positive', 'negative', 'skipped', 'remaining')))


@dataclass(frozen=True)
class LearningRound:
    timestamp: str
    positives: int
    negatives: int
    imported: int
    epochs: int
    bootstrap: int = 0
    innovation: float | None = None
    target_innovation: float | None = None
    histogram: tuple[int, ...] = ()
    review: tuple[ReviewCounts, ...] = field(default_factory=lambda: tuple(ReviewCounts() for _ in REASONS))

    label_edits: int = 0

    def __post_init__(self):
        if any(not isinstance(n, int) or n < 0 for n in
               (self.positives, self.negatives, self.imported, self.epochs, self.bootstrap, self.label_edits, *self.histogram)):
            raise ValueError('Invalid learning round counts')
        if len(self.histogram) not in (0, HISTOGRAM_BINS) or len(self.review) != len(REASONS):
            raise ValueError('Invalid learning round metrics')
        for value in (self.innovation, self.target_innovation):
            if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
                raise ValueError('Invalid innovation')

    @classmethod
    def from_result(cls, definition, result):
        return cls(datetime.now(timezone.utc).isoformat(),
                   sum(item.label.name == 'POSITIVE' for item in definition.labels),
                   sum(item.label.name == 'NEGATIVE' for item in definition.labels),
                   sum(item.count for item in definition.imported_examples),
                   definition.classifier_parameters.epochs if result.training is not None else 0,
                   len(result.bootstrap_negative_refs), result.innovation,
                   result.target_innovation, result.histogram,
                   review_counts(result.review_queue, lambda ref: None), definition.learning_label_edits)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        return cls(**{**data, 'histogram': tuple(data.get('histogram', ())),
                      'review': tuple(ReviewCounts(**row) for row in data['review'])})


def with_current_review(definition, model):
    """Update only the active batch's row; old batches remain historical snapshots."""
    if not definition.learning_history or not model.review_queue or model.learner is None or model.round_running:
        return definition
    last = definition.learning_history[-1]
    counts = review_counts(model.review_queue, model.learner.label_for, model.review_skipped_refs)
    if counts == last.review:
        return definition
    return replace(definition, learning_history=definition.learning_history[:-1] + (replace(last, review=counts),))


class CorpusMetrics:
    """Collect a bounded reference sample and histogram in the existing scan.

    The global sample uses reservoir sampling; the target sample keeps the
    highest-scoring chunks in the first scan. Later rounds reuse these refs.
    """
    def __init__(self, collect_probes):
        self.histogram = np.zeros(HISTOGRAM_BINS, dtype=np.int64)
        self.collect_probes = collect_probes
        self._random = random.Random(81271)
        self._seen = 0
        self._global = []
        self._target = []

    def add(self, refs, probabilities):
        self.histogram += np.histogram(probabilities, bins=HISTOGRAM_BINS, range=(0, 1))[0]
        if not self.collect_probes:
            return
        for ref, probability in zip(refs, probabilities):
            self._seen += 1
            if len(self._global) < PROBE_SIZE:
                self._global.append(ref)
            else:
                index = self._random.randrange(self._seen)
                if index < PROBE_SIZE:
                    self._global[index] = ref
            item = (float(probability), ref)
            if len(self._target) < PROBE_SIZE:
                heapq.heappush(self._target, item)
            elif item > self._target[0]:
                heapq.heapreplace(self._target, item)

    def probes(self):
        return ProbeRefs(tuple(sorted(self._global)), tuple(sorted(ref for _, ref in self._target)))


def prepare_probe(corpus, classifier, refs):
    """Keep the previous fitted head, not its reference embedding matrices.

    BinaryEmbeddingClassifier.fit trains a separate network and swaps it in
    only after successful training, so a shallow copy retains the old head.
    Both heads can then score exactly the same vectors in small batches.
    """
    if not refs or not classifier.is_fitted:
        return None
    return corpus, copy(classifier), tuple(refs)


def prediction_change(classifier, probe):
    if probe is None:
        return None
    corpus, previous_classifier, refs = probe
    size = bounded_batch_size(32, previous_classifier.embedding_dimension,
                              MAX_DIAGNOSTIC_BATCH_BYTES)
    total = 0.0
    try:
        for start in range(0, len(refs), size):
            vectors = corpus.load_refs(refs[start:start + size]).vectors
            previous = previous_classifier.predict_proba(vectors)
            current = classifier.predict_proba(vectors)
            total += float(np.sum(np.abs(current - previous), dtype=np.float64))
            del vectors, previous, current
        value = 100 * total / len(refs)
        return min(100., value) if math.isfinite(value) else None
    except (OSError, ValueError, RuntimeError):
        return None

"""Small, serialisable active-learning diagnostics; no GUI or model dependencies."""
from bisect import bisect_right
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import math
import random

import numpy as np

from src.EmbeddingCorpus import EmbeddingRef

REASONS = ('uncertain', 'likely_positive', 'random')
PROBE_SIZE = 1024
PROBE_SCHEME = "uniform-holdout-v1"
# Limit input matrix size, including for high-dimensional audio embeddings.
MAX_DIAGNOSTIC_BATCH_BYTES = 8 * 1024 * 1024
MAX_SCORING_BATCH_BYTES = 32 * 1024 * 1024
# Persisted bins are [0, .02), [.02, .04), ... [.98, 1].
CONFIDENCE_BINS = 50
CONFIDENCE_EDGES = tuple(i / CONFIDENCE_BINS for i in range(CONFIDENCE_BINS + 1))
# The classifier emits float32. Its representation of .52, for example,
# falls just below the Python float. Both must enter the bin starting at .52.
_BIN_STARTS = tuple(min(edge, float(np.float32(edge))) for edge in CONFIDENCE_EDGES[1:-1])


def confidence_bin(score):
    if not 0 <= score <= 1:
        raise ValueError("Invalid classifier score")
    return bisect_right(_BIN_STARTS, score)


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
    """Fixed reference cohort and the immediately preceding hard predictions."""
    global_refs: tuple[EmbeddingRef, ...] = ()
    predictions: tuple[int, ...] = ()

    def __post_init__(self):
        refs = self.global_refs
        if (len(refs) > PROBE_SIZE or len(set(refs)) != len(refs)
                or not all(isinstance(ref, EmbeddingRef) for ref in refs)):
            raise ValueError('Invalid learning reference sample')
        if (self.predictions and len(self.predictions) != len(refs)
                or any(value not in (0, 1) for value in self.predictions)):
            raise ValueError('Invalid reference predictions')

    def to_dict(self):
        return {**asdict(self), 'scheme': PROBE_SCHEME}

    @classmethod
    def from_dict(cls, data):
        # The old reference pools were not held out from learning. Start a
        # new baseline rather than silently mix incompatible diagnostics.
        if data.get('scheme') != PROBE_SCHEME:
            return cls()
        return cls(tuple(EmbeddingRef(**ref) for ref in data.get('global_refs', ())),
                   tuple(data.get('predictions', ())))


def select_probe_refs(corpus, labelled, progress_callback=None):
    """Uniform reservoir over unlabelled metadata; never read audio/vectors.

    Reserve at most 10% (and 1024 refs), leaving small datasets usable.
    A cohort smaller than two observations is not useful for agreement.
    """
    rng = random.Random(81271)
    reservoir = []
    seen = 0
    scanned = 0
    for ref in corpus.iter_refs():
        scanned += 1
        if ref not in labelled:
            seen += 1
            if len(reservoir) < PROBE_SIZE:
                reservoir.append(ref)
            else:
                index = rng.randrange(seen)
                if index < PROBE_SIZE:
                    reservoir[index] = ref
        if progress_callback and scanned % 128 == 0:
            progress_callback(scanned)
    if progress_callback:
        progress_callback(scanned)
    count = min(PROBE_SIZE, seen // 10)
    if count < 2:
        return ProbeRefs()
    return ProbeRefs(tuple(sorted(rng.sample(reservoir, count))))


def cohen_kappa(previous, current):
    """Chance-corrected agreement for binary predictions, or None if undefined."""
    if not len(previous) or len(previous) != len(current):
        return None
    previous, current = np.asarray(previous), np.asarray(current)
    a = int(np.count_nonzero(previous))
    b = int(np.count_nonzero(current))
    n = len(previous)
    # Integer arithmetic avoids cancellation near perfect chance agreement.
    expected = a * b + (n - a) * (n - b)
    denominator = n * n - expected
    if not denominator:
        return None
    observed = int(np.count_nonzero(previous == current)) * n
    return (observed - expected) / denominator


def mean_predictive_entropy(probabilities):
    """Mean binary entropy in [0, 1], with 0 log 0 = 0."""
    p = np.asarray(probabilities, dtype=np.float64)
    if not p.size:
        return None
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError('Invalid reference probabilities')
    entropy = np.zeros_like(p)
    interior = (p > 0) & (p < 1)
    q = p[interior]
    entropy[interior] = -(q * np.log2(q) + (1 - q) * np.log2(1 - q))
    return float(np.clip(np.mean(entropy), 0, 1))


def evaluate_probe(corpus, classifier, probe, progress_callback=None):
    """Score the exact same cohort in bounded batches; never shrink it."""
    refs = probe.global_refs
    if not refs:
        return probe, None, None
    size = bounded_batch_size(32, classifier.embedding_dimension,
                              MAX_DIAGNOSTIC_BATCH_BYTES)
    try:
        batches = []
        for start in range(0, len(refs), size):
            batch_refs = refs[start:start + size]
            scores = np.asarray(classifier.predict_proba(corpus.load_refs(batch_refs).vectors),
                                dtype=np.float64).reshape(-1)
            if len(scores) != len(batch_refs):
                raise ValueError('Invalid reference prediction count')
            batches.append(scores)
            if progress_callback:
                progress_callback(start + len(batch_refs))
        scores = np.concatenate(batches)
        if len(scores) != len(refs):
            raise ValueError('Invalid reference prediction count')
        entropy = mean_predictive_entropy(scores)
        hard = tuple(map(int, scores >= .5))
        return replace(probe, predictions=hard), cohen_kappa(probe.predictions, hard), entropy
    except (OSError, KeyError, ValueError, RuntimeError):
        # No comparison across a missing round; keep the original identities.
        return replace(probe, predictions=()), None, None


@dataclass(frozen=True)
class TestResult:
    """Counts at one cutoff. Keep the original positive fields for older projects."""
    key: str
    total: int  # confirmed positives
    hits: tuple[int | None, ...]  # older projects stored a value for every epoch
    threshold: float = 0.5
    negatives: int = 0
    false_positives: int | None = None
    negative_key: str = ''
    positive_counts: tuple[int, ...] = ()
    negative_counts: tuple[int, ...] = ()

    def at_cutoff(self, cutoff):
        if cutoff is None or cutoff == self.threshold:
            return self
        if not (self.positive_counts or self.negative_counts):
            return None
        index = round(cutoff * 100)
        return replace(self, threshold=cutoff,
                       hits=(self.positive_counts[index] if self.positive_counts else None,),
                       false_positives=self.negative_counts[index] if self.negative_counts else None)

    def __post_init__(self):
        for counts, total in ((self.positive_counts, self.total), (self.negative_counts, self.negatives)):
            if counts and (len(counts) != 101 or counts[0] != total or counts[-1] < 0
                           or any(a < b for a, b in zip(counts, counts[1:]))):
                raise ValueError('Invalid test cutoff counts')
        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid test threshold")
        if (self.total < 0 or self.negatives < 0 or self.total + self.negatives == 0
                or not self.hits or any(n is not None and not 0 <= n <= self.total for n in self.hits)
                or (self.false_positives is not None and not 0 <= self.false_positives <= self.negatives)):
            raise ValueError('Invalid test counts')

    @property
    def recall(self):
        tp = self.hits[-1]
        return tp / self.total if self.total and tp is not None else None

    @property
    def precision(self):
        tp, fp = self.hits[-1], self.false_positives
        if not self.total or not self.negatives or tp is None or fp is None or tp + fp == 0:
            return None
        return tp / (tp + fp)

    @property
    def specificity(self):
        if not self.negatives or self.false_positives is None:
            return None
        return (self.negatives - self.false_positives) / self.negatives


def _detections(refs, corpus, classifier, threshold):
    if not refs:
        return None, ()
    size = bounded_batch_size(512, classifier.embedding_dimension, MAX_DIAGNOSTIC_BATCH_BYTES)
    # One count per hundredth keeps the saved history independent of partition size.
    cutoffs = np.arange(101) / 100
    bins = np.zeros(101, dtype=np.int64)
    hits = 0
    try:
        for start in range(0, len(refs), size):
            selected = refs[start:start + size]
            batch = corpus.load_refs(selected)
            scores = np.asarray(classifier.predict_proba(batch.vectors)).reshape(-1)
            if len(scores) != len(selected) or not np.all((scores >= 0) & (scores <= 1)):
                return None, ()
            scores = scores.astype(np.float64, copy=False)
            hits += int(np.count_nonzero(scores >= threshold))
            # A score equal to a cutoff counts as a detection.
            indices = np.searchsorted(cutoffs, scores, side='right') - 1
            bins += np.bincount(indices, minlength=101)
    except (OSError, KeyError, ValueError, RuntimeError):
        return None, ()  # Never silently shrink a denominator.
    return hits, tuple(bins[::-1].cumsum()[::-1].tolist())


@dataclass(frozen=True)
class TestSample:
    key: str
    title: str
    positives: tuple[EmbeddingRef, ...]
    negatives: tuple[EmbeddingRef, ...]
    negative_key: str

    def evaluate(self, corpus, classifier, threshold):
        tp, positive_counts = _detections(self.positives, corpus, classifier, threshold)
        fp, negative_counts = _detections(self.negatives, corpus, classifier, threshold)
        return TestResult(self.key, len(self.positives), (tp,), threshold,
                          len(self.negatives), fp, self.negative_key,
                          positive_counts, negative_counts)

    def result_for(self, row):
        for result in row.tests:
            if result.key != self.key or result.total != len(self.positives):
                continue
            if result.negative_key != self.negative_key or result.negatives != len(self.negatives):
                # Recall is still comparable when only negative labels have changed.
                return replace(result, false_positives=None, negative_counts=()) if self.positives else None
            return result
        return None


def _fingerprint(refs):
    from hashlib import sha256
    digest = sha256()
    for ref in sorted(refs):
        digest.update(repr((ref.recording_id, ref.chunk_index)).encode())
    return digest.hexdigest()


def evaluation_sets(partitions):
    """Keep each target separate. Only explicit presence and absence are ground truth."""
    samples = []
    for part in partitions:
        groups = {}
        for a in part.annotations:
            if a.value in ('present', 'absent'):
                positive, negative = groups.setdefault(a.key, ([], []))
                (positive if a.value == 'present' else negative).append(a.ref)
        for target, (positive, negative) in groups.items():
            # Preserve historical positive-only keys and track negatives separately.
            key = f'{part.number}:{target}:{_fingerprint(positive)}'
            title = f'{part.number} — {part.name}'
            if not part.species and target != part.name.casefold():
                title += f' ({target})'
            samples.append(TestSample(key, title, tuple(positive), tuple(negative),
                                      _fingerprint(negative) if negative else ''))
    return tuple(samples)


@dataclass(frozen=True)
class PartitionEvaluation:
    number: int
    name: str
    target: str
    positives: int
    negatives: int
    true_positive: int | None = None
    true_negative: int | None = None
    assumed_negatives: int = 0

    def __post_init__(self):
        if self.number < 1 or self.positives < 1 or not 0 <= self.assumed_negatives <= self.negatives:
            raise ValueError('Invalid evaluation cohort')
        if (self.true_positive is None) != (self.true_negative is None):
            raise ValueError('Incomplete evaluation result')
        if self.true_positive is not None and not (0 <= self.true_positive <= self.positives and 0 <= self.true_negative <= self.negatives):
            raise ValueError('Invalid evaluation counts')

    @property
    def recall(self):
        return None if self.true_positive is None else self.true_positive / self.positives

    @property
    def f1(self):
        if self.true_positive is None or not self.negatives:
            return None
        fp = self.negatives - self.true_negative
        fn = self.positives - self.true_positive
        return 2 * self.true_positive / (2 * self.true_positive + fp + fn)


def evaluate_partition(corpus, classifier, partition, target, progress_callback=None):
    """Evaluate fixed human ground truth; uncertain labels are not negatives."""
    labels = partition.labels_for(target)
    refs = tuple(ref for ref, value in labels.items() if value in ('present', 'absent', 'assumed absent'))
    positives = sum(labels[r] == 'present' for r in refs)
    result = PartitionEvaluation(partition.number, partition.name, target, positives, len(refs)-positives,
                                 assumed_negatives=sum(v == 'assumed absent' for v in labels.values()))
    if not classifier.is_fitted:
        return result
    size = bounded_batch_size(32, classifier.embedding_dimension, MAX_DIAGNOSTIC_BATCH_BYTES)
    tp = tn = 0
    try:
        for start in range(0, len(refs), size):
            batch = refs[start:start+size]
            scores = np.asarray(classifier.predict_proba(corpus.load_refs(batch).vectors)).reshape(-1)
            if len(scores) != len(batch) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
                raise ValueError('Invalid evaluation predictions')
            for ref, score in zip(batch, scores):
                tp += int(labels[ref] == 'present' and score >= .5)
                tn += int(labels[ref] in ('absent', 'assumed absent') and score < .5)
            if progress_callback:
                progress_callback(start + len(batch), len(refs))
    except (OSError, KeyError, ValueError, RuntimeError):
        return result  # Missing audio/embeddings must not shrink the test cohort.
    return replace(result, true_positive=tp, true_negative=tn)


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
    kappa: float | None = None
    entropy: float | None = None
    review: tuple[ReviewCounts, ...] = field(default_factory=lambda: tuple(ReviewCounts() for _ in REASONS))
    label_edits: int = 0
    evaluation: PartitionEvaluation | None = None
    tests: tuple[TestResult, ...] = ()
    confidence_counts: tuple[int, ...] = ()
    # One-based index in the append-only history. Zero starts a path.
    # Projects saved before branching implicitly follow the preceding row.
    parent_run: int | None = None

    def __post_init__(self):
        if any(not isinstance(n, int) or n < 0 for n in
               (self.positives, self.negatives, self.imported, self.epochs, self.bootstrap, self.label_edits)):
            raise ValueError('Invalid learning round counts')
        if self.confidence_counts and (len(self.confidence_counts) != CONFIDENCE_BINS or
                any(type(n) is not int or n < 0 for n in self.confidence_counts)):
            raise ValueError('Invalid confidence distribution')
        # Older Train runs stored one entry per epoch. Keep those histories intact.
        if any(not test.hits or len(test.hits) not in (1, self.epochs) for test in self.tests):
            raise ValueError('Incomplete test history')
        if len(self.review) != len(REASONS):
            raise ValueError('Invalid learning round metrics')
        for value, low in ((self.kappa, -1), (self.entropy, 0)):
            if value is not None and (not math.isfinite(value) or not low <= value <= 1):
                raise ValueError('Invalid prediction metric')

    @classmethod
    def from_result(cls, definition, result):
        return cls(timestamp=datetime.now(timezone.utc).isoformat(),
                   parent_run=definition.current_run,
                   positives=definition.human_positive_count, negatives=definition.negative_count,
                   imported=definition.imported_count,
                   epochs=definition.classifier_parameters.epochs if result.training is not None else 0,
                   bootstrap=len(result.bootstrap_negative_refs), kappa=result.kappa,
                   entropy=result.entropy, confidence_counts=result.confidence_counts,
                   review=review_counts(result.review_queue, lambda ref: None),
                   label_edits=definition.learning_label_edits, evaluation=getattr(result, "evaluation", None))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        # Retain counts and review history from existing projects. The old
        # prediction-change/histogram metrics cannot become Kappa or entropy.
        fields = {key: value for key, value in data.items()
                  if key in cls.__dataclass_fields__ and key not in ('review', 'evaluation')}
        fields['confidence_counts'] = tuple(data.get('confidence_counts', ()))
        fields['tests'] = tuple(TestResult(**{**t, 'hits': tuple(t['hits']),
                                             'positive_counts': tuple(t.get('positive_counts', ())),
                                             'negative_counts': tuple(t.get('negative_counts', ()))})
                                for t in data.get('tests', ()))
        if 'review' in data:
            fields['review'] = tuple(ReviewCounts(**row) for row in data['review'])
        if data.get('evaluation') is not None:
            fields['evaluation'] = PartitionEvaluation(**data['evaluation'])
        return cls(**fields)

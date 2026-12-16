from dataclasses import dataclass
from enum import Enum
import heapq
import random
from time import perf_counter
from typing import Optional

import numpy as np

from src.BinaryEmbeddingClassifier import (
    BinaryClassifierTrainingResult,
    BinaryEmbeddingClassifier,
)
from src.EmbeddingCorpus import EmbeddingCorpus, EmbeddingRef, RefExclusions
from src.LearningMetrics import (CONFIDENCE_BINS, confidence_bin, ProbeRefs, select_probe_refs, evaluate_probe,
                                 bounded_batch_size, MAX_SCORING_BATCH_BYTES)


class BinaryLabel(Enum):
    """Human label assigned to one embedding."""

    POSITIVE = 1
    NEGATIVE = 0


class ReviewReason(Enum):
    """Reason an unlabeled embedding was selected for review."""

    UNCERTAIN = "uncertain"
    LIKELY_POSITIVE = "likely_positive"
    RANDOM = "random"


class ActiveLearningStage(Enum):
    """Coarse stages reported while one active-learning round is running."""

    COUNTING = "Checking existing embeddings…"
    LOADING_LABELS = "Prepare training data"
    SAMPLING_NEGATIVES = "Sampling bootstrap negatives"
    TRAINING = "Training classifier"
    SCORING = "Scoring corpus"
    RANDOM_REVIEW = "Selecting random review examples"
    REFERENCE_POOL = "Selecting reference samples"
    METRICS = "Measuring prediction stability"


@dataclass(frozen=True)
class ActiveLearningProgress:
    """Progress heartbeat for one synchronous active-learning round.

    ``total`` is an epoch count or a cheap filename-based corpus estimate.
    Unknown totals remain indeterminate; no extra vector reads are needed.
    """

    stage: ActiveLearningStage
    completed: int = 0
    total: Optional[int] = None

    def __post_init__(self):
        if not isinstance(self.stage, ActiveLearningStage):
            raise TypeError("stage must be an ActiveLearningStage")

        completed = int(self.completed)
        if completed < 0:
            raise ValueError("completed cannot be negative")
        object.__setattr__(self, "completed", completed)

        if self.total is not None:
            total = int(self.total)
            if total <= 0:
                raise ValueError("total must be greater than zero when set")
            if completed > total:
                raise ValueError("completed cannot exceed total")
            object.__setattr__(self, "total", total)


@dataclass(frozen=True)
class ActiveLearningParameters:
    """Configuration for corpus scoring and review selection."""

    review_queue_size: int = 100
    uncertainty_fraction: float = 0.6
    likely_positive_fraction: float = 0.2
    random_fraction: float = 0.2
    uncertainty_decision_boundary: float = 0.5
    scoring_batch_size: int = 8192
    random_seed: int = 0
    recall_threshold: float = 0.5

    def __post_init__(self):
        queue_size = int(self.review_queue_size)
        batch_size = int(self.scoring_batch_size)
        fractions = (
            float(self.uncertainty_fraction),
            float(self.likely_positive_fraction),
            float(self.random_fraction),
        )
        threshold = float(self.recall_threshold)
        if not 0 <= threshold <= 1:
            raise ValueError("Recall threshold must be between 0 and 1")
        object.__setattr__(self, "recall_threshold", threshold)
        boundary = float(self.uncertainty_decision_boundary)

        if queue_size <= 0:
            raise ValueError("review_queue_size must be greater than zero")
        if batch_size <= 0:
            raise ValueError("scoring_batch_size must be greater than zero")
        if any(value < 0.0 for value in fractions):
            raise ValueError("review fractions cannot be negative")
        if sum(fractions) <= 0.0:
            raise ValueError("at least one review fraction must be positive")
        if not 0.0 <= boundary <= 1.0:
            raise ValueError(
                "uncertainty_decision_boundary must be between 0 and 1"
            )

        object.__setattr__(self, "review_queue_size", queue_size)
        object.__setattr__(self, "scoring_batch_size", batch_size)
        object.__setattr__(self, "uncertainty_fraction", fractions[0])
        object.__setattr__(self, "likely_positive_fraction", fractions[1])
        object.__setattr__(self, "random_fraction", fractions[2])
        object.__setattr__(self, "uncertainty_decision_boundary", boundary)
        object.__setattr__(self, "random_seed", int(self.random_seed))


@dataclass(frozen=True)
class ReviewCandidate:
    """One unlabeled example selected for human review."""

    ref: EmbeddingRef
    probability: Optional[float]
    reason: ReviewReason

    def __post_init__(self):
        if not isinstance(self.ref, EmbeddingRef):
            raise TypeError("ref must be an EmbeddingRef")
        if not isinstance(self.reason, ReviewReason):
            raise TypeError("reason must be a ReviewReason")

        if self.probability is None:
            if self.reason is not ReviewReason.RANDOM:
                raise ValueError("Only unscored random examples may omit a probability")
            return
        probability = float(self.probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be between 0 and 1")
        object.__setattr__(self, "probability", probability)


@dataclass(frozen=True)
class ActiveLearningRoundResult:
    """Result of one round; training is None for a score-only round."""

    training: Optional[BinaryClassifierTrainingResult]
    bootstrap_negative_refs: tuple[EmbeddingRef, ...]
    review_queue: tuple[ReviewCandidate, ...]
    scored_unlabelled_count: int
    probe_refs: ProbeRefs = ProbeRefs()
    kappa: Optional[float] = None
    entropy: Optional[float] = None
    confidence_counts: tuple[int, ...] = ()


class ActiveLearner:
    """Run active learning for one binary detector in one embedding space.

    The learner owns human labels and the active-learning policy.  It uses an
    ``EmbeddingCorpus`` for bounded disk access and a
    ``BinaryEmbeddingClassifier`` for model training/prediction.

    Bootstrap negatives are temporary training assumptions, never human
    labels.  They remain eligible for review in later rounds.
    """

    def __init__(
        self,
        *,
        corpus: EmbeddingCorpus,
        classifier: BinaryEmbeddingClassifier,
        parameters: Optional[ActiveLearningParameters] = None,
        imported_examples=(),
    ):
        if not isinstance(corpus, EmbeddingCorpus):
            raise TypeError("corpus must be an EmbeddingCorpus")
        if not isinstance(classifier, BinaryEmbeddingClassifier):
            raise TypeError(
                "classifier must be a BinaryEmbeddingClassifier"
            )

        self.corpus = corpus
        self.classifier = classifier
        self.parameters = parameters or ActiveLearningParameters()
        if not isinstance(self.parameters, ActiveLearningParameters):
            raise TypeError(
                "parameters must be ActiveLearningParameters"
            )

        self.imported_examples = tuple(imported_examples)
        if any(item.space != corpus.space for item in self.imported_examples):
            raise ValueError("Imported examples do not match the corpus")
        self.excluded_refs = frozenset()
        self.reference_partition = ()
        self._labels = {}
        self._last_result = None

    @property
    def embedding_space(self):
        return self.corpus.space

    @property
    def positive_refs(self):
        return self._refs_with_label(BinaryLabel.POSITIVE)

    @property
    def positive_count(self):
        return len(self.positive_refs) + sum(item.count for item in self.imported_examples)

    @property
    def negative_refs(self):
        return self._refs_with_label(BinaryLabel.NEGATIVE)

    @property
    def labelled_refs(self):
        return frozenset(self._labels)

    @property
    def last_result(self):
        return self._last_result

    def label_for(self, ref: EmbeddingRef):
        """Return the human label for one ref, or ``None`` if unlabelled."""

        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be an EmbeddingRef")
        return self._labels.get(ref)

    def label(self, ref: EmbeddingRef, label: BinaryLabel):
        """Set or replace the human label for one embedding."""

        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be an EmbeddingRef")
        if not isinstance(label, BinaryLabel):
            raise TypeError("label must be a BinaryLabel")

        self._labels[ref] = label
        self._last_result = None

    def label_positive(self, ref: EmbeddingRef):
        self.label(ref, BinaryLabel.POSITIVE)

    def label_negative(self, ref: EmbeddingRef):
        self.label(ref, BinaryLabel.NEGATIVE)

    def remove_label(self, ref: EmbeddingRef):
        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be an EmbeddingRef")
        self._labels.pop(ref, None)
        self._last_result = None

    def fork_for_edit(self):
        """Share the read-only corpus/weights, but not the mutable label map."""
        from copy import copy
        learner = copy(self)
        learner._labels = dict(self._labels)
        return learner

    def run_round(self, progress_callback=None, *, find_examples=True, probe_refs=ProbeRefs(),
                  train=True, preferred_bins=None, score_callback=None):
        """Train from current labels and produce a fresh review queue.

        A fitted head can also produce a review queue without positive labels.
        Set find_examples=False to fit labels without rescoring the corpus.
        Set train=False to find examples with existing weights, or sample at random
        before the first positive label.
        preferred_bins is a one-batch range of confidence bins. Draw uniformly
        from it first, then use the configured policy for any remaining places.

        ``score_callback`` receives each (ref, probability) in the histogram,
        before sampling the review queue.

        ``progress_callback`` is optional and receives
        :class:`ActiveLearningProgress` values.  It is intentionally a plain
        callable rather than a Qt signal so this domain service remains usable
        outside the GUI.
        """

        random_start = not train and find_examples and not self.classifier.is_fitted and not self.positive_count
        if not train and (not find_examples or (not self.classifier.is_fitted and not random_start)):
            raise RuntimeError("Finding examples without training requires fitted weights or a random start")
        if any(ref in self.excluded_refs for ref in self.labelled_refs):
            raise ValueError("Existing labels overlap audio outside the selected Train partitions.")
        if self.reference_partition:
            if probe_refs.global_refs and probe_refs.global_refs != self.reference_partition:
                raise ValueError("Reference partition differs from the saved metric baseline.")
            if not probe_refs.global_refs:
                probe_refs = ProbeRefs(self.reference_partition)
        positive_refs = tuple(sorted(self.positive_refs))
        total = None
        if progress_callback is not None and (self.positive_count or self.classifier.is_fitted or random_start):
            self._emit_progress(progress_callback, ActiveLearningStage.COUNTING, completed=0)
            started = perf_counter()
            print("Checking existing embeddings: counting cached references", flush=True)
            try:
                total = self.corpus.estimate_count() or None
            except OSError:
                # Progress estimates must not make an otherwise valid round fail.
                pass
            finally:
                count = total if total is not None else "unknown or empty"
                print(f"Checking existing embeddings: {perf_counter() - started:.3f}s "
                      f"(count: {count})", flush=True)
        if not probe_refs.global_refs and (self.positive_count or self.classifier.is_fitted or random_start):
            self._emit_progress(progress_callback, ActiveLearningStage.REFERENCE_POOL, completed=0, total=total)
            probe_refs = select_probe_refs(
                self.corpus, RefExclusions(self.labelled_refs, self.excluded_refs),
                lambda scanned: self._emit_progress(progress_callback, ActiveLearningStage.REFERENCE_POOL,
                    completed=scanned, total=total if total and scanned <= total else None))
        reserved = RefExclusions(frozenset(probe_refs.global_refs), self.excluded_refs)
        if any(ref in reserved for ref in self.labelled_refs):
            raise ValueError("Reference samples must remain unlabelled")

        if random_start:
            # No fitted model yet: do not invent predictions or pseudo-labels.
            # Sample only references, leaving the fixed metric pool untouched.
            self._emit_progress(progress_callback, ActiveLearningStage.RANDOM_REVIEW, completed=0, total=total)
            refs = self.corpus.sample_refs(
                self.parameters.review_queue_size, exclude_refs=RefExclusions(self.labelled_refs, reserved),
                progress_callback=lambda scanned: self._emit_progress(
                    progress_callback, ActiveLearningStage.RANDOM_REVIEW,
                    completed=scanned, total=total if total and scanned <= total else None))
            self._last_result = ActiveLearningRoundResult(
                training=None, bootstrap_negative_refs=(),
                review_queue=tuple(ReviewCandidate(ref, None, ReviewReason.RANDOM) for ref in refs),
                scored_unlabelled_count=0, probe_refs=ProbeRefs(probe_refs.global_refs),
            )
            return self._last_result

        if (not train or not self.positive_count) and self.classifier.is_fitted and find_examples:
            # A pretrained head can propose examples before any positive labels
            # exist. No pseudo-labels, optimisation or weight writes are needed.
            review_queue, counts = self._score_corpus(
                progress_callback, total=total, reserved=reserved, preferred_bins=preferred_bins,
                score_callback=score_callback)
            probe_refs, kappa, entropy = self._evaluate_probe(probe_refs, progress_callback)
            self._last_result = ActiveLearningRoundResult(
                training=None,
                bootstrap_negative_refs=(),
                review_queue=review_queue,
                scored_unlabelled_count=sum(counts), confidence_counts=counts,
                probe_refs=probe_refs, kappa=kappa, entropy=entropy,
            )
            return self._last_result
        if not self.positive_count:
            raise RuntimeError(
                "At least one positive embedding is required before "
                "active learning can run"
            )

        negative_refs, bootstrap_batch = self._training_negatives(
            positive_count=self.positive_count,
            progress_callback=progress_callback,
            total=total, reserved=reserved,
        )
        self._emit_progress(progress_callback, ActiveLearningStage.LOADING_LABELS, completed=0)
        positive_batch = self.corpus.load_refs(positive_refs)
        matrices = [positive_batch.vectors] if positive_refs else []
        matrices.extend(item.vectors() for item in self.imported_examples)
        positive_vectors = np.concatenate(matrices, axis=0)
        human_negative_batch = self.corpus.load_refs(negative_refs)
        negative_vectors = self._join_negative_vectors(
            human_negative_batch.vectors,
            bootstrap_batch.vectors,
        )

        if negative_vectors.shape[0] == 0:
            raise RuntimeError(
                "No negative embeddings are available for classifier training"
            )

        self._emit_progress(
            progress_callback,
            ActiveLearningStage.TRAINING,
            completed=0,
            total=self.classifier.parameters.epochs,
        )
        training = self.classifier.fit(
            positive_vectors,
            negative_vectors,
            progress_callback=lambda completed, total: self._emit_progress(
                progress_callback,
                ActiveLearningStage.TRAINING,
                completed=completed,
                total=total,
            ),
        )
        bootstrap_refs = bootstrap_batch.refs
        # Training matrices are no longer needed during diagnostics/scoring.
        del positive_batch, human_negative_batch, bootstrap_batch, matrices
        del positive_vectors, negative_vectors
        probe_refs, kappa, entropy = self._evaluate_probe(probe_refs, progress_callback)
        review_queue, counts = (self._score_corpus(
            progress_callback, total=total, reserved=reserved, preferred_bins=preferred_bins,
            score_callback=score_callback,
        ) if find_examples else ((), ()))

        self._last_result = ActiveLearningRoundResult(
            training=training,
            bootstrap_negative_refs=bootstrap_refs,
            review_queue=review_queue,
            scored_unlabelled_count=sum(counts), confidence_counts=counts,
            probe_refs=probe_refs, kappa=kappa, entropy=entropy,
        )
        return self._last_result

    def _evaluate_probe(self, probe, progress_callback):
        if not probe.global_refs:
            return probe, None, None
        total = len(probe.global_refs)
        self._emit_progress(progress_callback, ActiveLearningStage.METRICS, completed=0, total=total)
        return evaluate_probe(self.corpus, self.classifier, probe,
                              lambda count: self._emit_progress(progress_callback, ActiveLearningStage.METRICS,
                                                                completed=count, total=total))

    def _training_negatives(self, positive_count, progress_callback=None, *, total=None, reserved=()):
        desired_count = (
            positive_count
            * self.classifier.parameters.negative_to_positive_ratio
        )
        human_refs = sorted(self.negative_refs)

        if len(human_refs) > desired_count:
            rng = random.Random(self.parameters.random_seed)
            human_refs = sorted(rng.sample(human_refs, desired_count))

        bootstrap_count = max(0, desired_count - len(human_refs))

        if bootstrap_count > 0:
            self._emit_progress(
                progress_callback,
                ActiveLearningStage.SAMPLING_NEGATIVES,
                completed=0, total=total,
            )

        bootstrap_batch = self.corpus.sample(
            bootstrap_count,
            seed=self.parameters.random_seed,
            exclude_refs=RefExclusions(self.labelled_refs, reserved),
            progress_callback=(
                None
                if bootstrap_count == 0
                else lambda scanned: self._emit_progress(
                    progress_callback,
                    ActiveLearningStage.SAMPLING_NEGATIVES,
                    completed=scanned, total=total if total and scanned <= total else None,
                )
            ),
        )
        return tuple(human_refs), bootstrap_batch

    def _score_corpus(self, progress_callback=None, *, total=None, reserved=(), preferred_bins=None,
                      score_callback=None):
        selector = _ReviewSelector(self.parameters, preferred_bins=preferred_bins)
        for ref, probability in self.eligible_scores(reserved, progress_callback, total=total):
            selector.add(ref, probability)
            if score_callback is not None:
                score_callback(ref, probability)
        return selector.build_queue(), tuple(selector.confidence_counts)

    def eligible_scores(self, reserved, progress_callback=None, *, total=None):
        """Stream the same bounded scoring pass for a round or a reopened plot."""
        labelled = RefExclusions(self.labelled_refs, reserved)

        self._emit_progress(
            progress_callback,
            ActiveLearningStage.SCORING,
            completed=0, total=total,
        )

        batch_size = bounded_batch_size(self.parameters.scoring_batch_size,
                                        self.classifier.embedding_dimension,
                                        MAX_SCORING_BATCH_BYTES)
        for batch in self.corpus.iter_batches(
            batch_size=batch_size,
            progress_callback=lambda scanned: self._emit_progress(
                progress_callback,
                ActiveLearningStage.SCORING,
                completed=scanned, total=total if total and scanned <= total else None,
            ),
        ):
            probabilities = self.classifier.predict_proba(batch.vectors)
            for ref, probability in zip(batch.refs, probabilities):
                if ref not in labelled:
                    yield ref, float(probability)

    @staticmethod
    def _emit_progress(callback, stage, *, completed, total=None):
        if callback is None:
            return
        callback(
            ActiveLearningProgress(
                stage=stage,
                completed=completed,
                total=total,
            )
        )

    def _refs_with_label(self, target):
        return frozenset(
            ref
            for ref, label in self._labels.items()
            if label is target
        )

    @staticmethod
    def _join_negative_vectors(human_vectors, bootstrap_vectors):
        if human_vectors.shape[0] == 0:
            return bootstrap_vectors
        if bootstrap_vectors.shape[0] == 0:
            return human_vectors
        if human_vectors.shape[1] != bootstrap_vectors.shape[1]:
            raise ValueError(
                "Human and bootstrap negative embeddings have different "
                "dimensions"
            )
        return np.concatenate(
            (human_vectors, bootstrap_vectors),
            axis=0,
        )


class _BoundedBest:
    """Keep only the best K scored candidates from a stream."""

    def __init__(self, size):
        self.size = int(size)
        self._heap = []

    def add(self, quality, ref, probability):
        entry = (float(quality), ref, float(probability))
        if len(self._heap) < self.size:
            heapq.heappush(self._heap, entry)
        elif entry > self._heap[0]:
            heapq.heapreplace(self._heap, entry)

    def best_first(self):
        return sorted(self._heap, reverse=True)


class _ReviewSelector:
    """Bounded-memory uncertainty/positive/random candidate selector."""

    def __init__(self, parameters: ActiveLearningParameters, *, preferred_bins=None):
        self.parameters = parameters
        self.confidence_counts = [0] * CONFIDENCE_BINS
        self._preferred_bins = preferred_bins
        if preferred_bins is not None:
            if (not isinstance(preferred_bins, range) or preferred_bins.step != 1
                    or not 0 <= preferred_bins.start < preferred_bins.stop <= CONFIDENCE_BINS):
                raise ValueError("Invalid confidence range")
            self._preferred = _BoundedBest(parameters.review_queue_size)
            self._preferred_rng = random.Random(parameters.random_seed)
        reserve_size = parameters.review_queue_size * 2
        self._uncertain = _BoundedBest(reserve_size)
        self._positive = _BoundedBest(reserve_size)
        self._random = []
        self._random_size = reserve_size
        self._rng = random.Random(parameters.random_seed)
        self.seen_count = 0

    def add(self, ref: EmbeddingRef, probability: float):
        index = confidence_bin(probability)
        self.confidence_counts[index] += 1
        if self._preferred_bins is not None and index in self._preferred_bins:
            # Independent random priorities give a uniform sample without
            # replacement, using at most one extra batch of references.
            self._preferred.add(self._preferred_rng.random(), ref, probability)
        self.seen_count += 1
        uncertainty = abs(
            probability - self.parameters.uncertainty_decision_boundary
        )
        self._uncertain.add(-uncertainty, ref, probability)
        self._positive.add(probability, ref, probability)
        self._add_random(ref, probability)

    def build_queue(self):
        target_size = min(
            self.parameters.review_queue_size,
            self.seen_count,
        )
        selected = set()
        queue = []
        if self._preferred_bins is not None:
            self._take(queue, selected, self._preferred.best_first(), target_size, ReviewReason.RANDOM)
            if len(queue) == target_size:
                return tuple(queue)
        counts = self._bucket_counts(target_size - len(queue))

        self._take(
            queue,
            selected,
            self._uncertain.best_first(),
            counts[ReviewReason.UNCERTAIN],
            ReviewReason.UNCERTAIN,
        )
        self._take(
            queue,
            selected,
            self._positive.best_first(),
            counts[ReviewReason.LIKELY_POSITIVE],
            ReviewReason.LIKELY_POSITIVE,
        )

        self._rng.shuffle(self._random)
        random_candidates = [
            (0.0, ref, probability)
            for ref, probability in self._random
        ]
        self._take(
            queue,
            selected,
            random_candidates,
            counts[ReviewReason.RANDOM],
            ReviewReason.RANDOM,
        )

        # Bucket overlap can cause a shortfall.  The uncertainty reserve keeps
        # extra candidates specifically so we can fill without rescanning disk.
        if len(queue) < target_size:
            self._take(
                queue,
                selected,
                self._uncertain.best_first(),
                target_size - len(queue),
                ReviewReason.UNCERTAIN,
            )

        return tuple(queue)

    def _add_random(self, ref, probability):
        item = (ref, probability)
        if len(self._random) < self._random_size:
            self._random.append(item)
            return

        replacement = self._rng.randrange(self.seen_count)
        if replacement < self._random_size:
            self._random[replacement] = item

    def _bucket_counts(self, total):
        fractions = {
            ReviewReason.UNCERTAIN: self.parameters.uncertainty_fraction,
            ReviewReason.LIKELY_POSITIVE: (
                self.parameters.likely_positive_fraction
            ),
            ReviewReason.RANDOM: self.parameters.random_fraction,
        }
        fraction_total = sum(fractions.values())
        raw = {
            reason: total * fraction / fraction_total
            for reason, fraction in fractions.items()
        }
        counts = {reason: int(value) for reason, value in raw.items()}
        remainder = total - sum(counts.values())
        order = sorted(
            raw,
            key=lambda reason: raw[reason] - counts[reason],
            reverse=True,
        )
        for reason in order[:remainder]:
            counts[reason] += 1
        return counts

    @staticmethod
    def _take(queue, selected, candidates, count, reason):
        if count <= 0:
            return

        added = 0
        for _, ref, probability in candidates:
            if ref in selected:
                continue
            queue.append(
                ReviewCandidate(
                    ref=ref,
                    probability=probability,
                    reason=reason,
                )
            )
            selected.add(ref)
            added += 1
            if added >= count:
                break

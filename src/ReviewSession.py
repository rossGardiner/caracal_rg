"""A project's current review batch for one classifier and learning round.

Only references and review navigation are persisted here. Human labels live
in the classifier definition; completed batches keep their aggregate history.
"""
from dataclasses import dataclass, replace

from src.ActiveLearner import ReviewCandidate, ReviewReason
from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
from src.LearningMetrics import review_counts


@dataclass(frozen=True)
class ReviewSession:
    classifier_id: str
    space: EmbeddingSpaceKey
    round_number: int
    round_timestamp: str
    queue: tuple[ReviewCandidate, ...]
    index: int = 0
    skipped: frozenset[EmbeddingRef] = frozenset()

    def __post_init__(self):
        refs = {item.ref for item in self.queue}
        if (not self.classifier_id or not isinstance(self.space, EmbeddingSpaceKey)
                or self.round_number < 1 or not self.round_timestamp
                or not self.queue or len(refs) != len(self.queue)
                or not 0 <= self.index <= len(self.queue)
                or not self.skipped <= refs):
            raise ValueError('Invalid review session')

    @property
    def identity(self):
        return self.classifier_id, self.space, self.round_number, self.round_timestamp

    @classmethod
    def for_round(cls, definition, queue):
        return cls(definition.classifier_id, definition.embedding_space,
                   len(definition.learning_history), definition.learning_history[-1].timestamp,
                   tuple(queue))

    def matches(self, definition):
        return (definition is not None and definition.classifier_id == self.classifier_id
                and definition.embedding_space == self.space
                and len(definition.learning_history) >= self.round_number
                and definition.learning_history[self.round_number - 1].timestamp == self.round_timestamp)

    def counts(self, definition):
        labels = {item.ref: item.label for item in definition.labels}
        return review_counts(self.queue, labels.get, self.skipped)

    def with_outcomes(self, definition):
        """Update exactly the originating history row, not whichever is latest."""
        if not self.matches(definition):
            raise ValueError('Review session does not match its classifier round')
        history = definition.learning_history
        index = self.round_number - 1
        counts = self.counts(definition)
        if history[index].review == counts:
            return definition
        return replace(definition, learning_history=history[:index] +
                       (replace(history[index], review=counts),) + history[index+1:])

    def to_dict(self):
        def ref_dict(ref):
            return {'recording_id': ref.recording_id, 'chunk_index': ref.chunk_index}
        return {'classifier_id': self.classifier_id,
                'space': {'pipeline_hash': self.space.pipeline_hash,
                          'embedding_name': self.space.embedding_name},
                'round_number': self.round_number, 'round_timestamp': self.round_timestamp,
                'queue': [{**ref_dict(item.ref), 'probability': item.probability,
                           'reason': item.reason.value} for item in self.queue],
                'index': self.index, 'skipped': [ref_dict(ref) for ref in sorted(self.skipped)]}

    @classmethod
    def from_dict(cls, data):
        return cls(data['classifier_id'], EmbeddingSpaceKey(**data['space']),
                   int(data['round_number']), data['round_timestamp'],
                   tuple(ReviewCandidate(EmbeddingRef(item['recording_id'], item['chunk_index']),
                                         item['probability'], ReviewReason(item['reason']))
                         for item in data['queue']), int(data['index']),
                   frozenset(EmbeddingRef(**item) for item in data['skipped']))


def decode_review_sessions(records, definitions=None, *, skip_missing=False):
    """Validate the complete snapshot before publishing any sessions."""
    if not isinstance(records, (tuple, list)):
        raise ValueError('Review sessions must be a list')
    by_id = None if definitions is None else {item.classifier_id: item for item in definitions}
    seen = set()
    sessions = {}
    for record in records:
        try:
            session = ReviewSession.from_dict(record)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('Invalid review session record') from exc
        if session.classifier_id in seen:
            raise ValueError('Duplicate review session')
        seen.add(session.classifier_id)
        if by_id is not None and not session.matches(by_id.get(session.classifier_id)):
            if skip_missing:
                print(f"Ignoring review batch for unavailable classifier/round: {session.classifier_id}", flush=True)
                continue
            raise ValueError('Missing classifier round')
        sessions[session.classifier_id] = session
    return sessions

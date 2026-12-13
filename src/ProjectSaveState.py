"""Compare durable project work, not transient workspace or cache state."""

from dataclasses import dataclass
import json

from src.ReviewSession import ReviewSession
from src.Partitions import PartitionCatalog


def _definitions(items, key):
    # Canonical JSON captures mutable stage parameters by value. Definition
    # ordering does not matter, but stage ordering within a pipeline does.
    return json.dumps([item.to_dict() for item in sorted(items, key=key)],
                      sort_keys=True, ensure_ascii=False)


@dataclass(frozen=True)
class ProjectSaveState:
    pipelines: str
    selected_classifier: str | None
    detection_runs: tuple
    review_sessions: tuple
    classifier_generation: int | None
    partitions: PartitionCatalog = PartitionCatalog()

    @classmethod
    def capture(cls, *, pipelines, detection_store, review_sessions=(), selected_classifier=None,
                classifier_generation=None, partitions=PartitionCatalog()):
        return cls(
            _definitions(pipelines, lambda item: item.name),
            selected_classifier,
            detection_store.cached_run_signature,
            tuple(sorted((item if isinstance(item, ReviewSession) else ReviewSession.from_dict(item)
                          for item in review_sessions), key=lambda item: item.classifier_id)),
            classifier_generation,
            partitions,
        )


def encode_session_snapshot(snapshot):
    """Convert detached immutable review sessions and selection to archive JSON.

    Called by the archive worker, never by a widget or dirty-state check.
    """
    session = dict(snapshot)
    if 'partitions' in session:
        session['partitions'] = session['partitions'].to_dict()
    session['review_sessions'] = [item.to_dict() for item in sorted(snapshot['review_sessions'], key=lambda item: item.classifier_id)]
    detections = dict(snapshot['detections'])
    detections['selected_refs'] = [
        {'recording_id': item.recording_id, 'chunk_index': item.chunk_index}
        for item in sorted(detections['selected_refs'])
    ]
    session['detections'] = detections
    return session

"""Compare durable project work, not transient workspace or cache state."""

from dataclasses import dataclass
import json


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
    review_sessions: str

    @classmethod
    def capture(cls, *, pipelines, detection_store, review_sessions=(), selected_classifier=None):
        return cls(
            _definitions(pipelines, lambda item: item.name),
            selected_classifier,
            detection_store.project_run_signature(),
            json.dumps(list(review_sessions), sort_keys=True),
        )

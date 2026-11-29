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
    classifiers: str
    weights: tuple
    detection_runs: tuple
    review_edits: int

    @classmethod
    def capture(cls, *, pipelines, classifiers, classifier_store,
                detection_store, review_edits=0):
        classifiers = tuple(classifiers)
        return cls(
            _definitions(pipelines, lambda item: item.name),
            _definitions(classifiers, lambda item: item.classifier_id),
            tuple((item.classifier_id,
                   classifier_store.model_state_signature(item.classifier_id))
                  for item in sorted(classifiers, key=lambda item: item.classifier_id)),
            detection_store.project_run_signature(),
            review_edits,
        )

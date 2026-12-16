"""Shared, lightweight enablement rules for the active-learning controls."""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LearningActions:
    next_round: Literal["train", "find", "random"] | None
    review: bool
    remaining: int
    round_reason: str
    label_changes: int = 0
    new_examples: int = 0

    @property
    def label_summary(self):
        if self.label_changes > self.new_examples:
            return f'{self.label_changes:,} label change' + ('' if self.label_changes == 1 else 's')
        return f'{self.new_examples:,} newly labelled example' + ('' if self.new_examples == 1 else 's')


def _pending_labels(item):
    if item is None:
        return 0, 0
    # Selecting an older model keeps today's labels. Compare with its training
    # counts, ignoring intervening score-only rounds. Corrections are edits.
    trained = item.current_training_run
    row = item.learning_history[trained - 1] if trained else None
    previous = row.positives + row.negatives + row.imported if row else 0
    delta = item.positive_count + item.negative_count - previous
    return max(abs(delta), item.learning_label_edits), max(0, delta)


def learning_actions(model, *, busy=False, can_prepare=False, saved=None,
                     review_available=True, compatible=True):
    definition = model.selected_classifier
    idle = (not busy and not model.library_operation_running and not model.round_running
            and model.status.name != 'PREPARING' and definition is not None)
    ready = model.is_ready
    runtime_fitted = ready and model.learner.classifier.is_fitted
    fitted = runtime_fitted if ready else saved
    needs_target = not model.positive_label_count
    changes, added = _pending_labels(definition)
    common_reason = ('Select a classifier.' if definition is None else
                     'Wait for the current operation or recording preparation.' if not idle else
                     'Prepare recordings with the classifier’s required pipeline.' if not compatible else
                     'The training pipeline is unavailable.' if not (ready or can_prepare) else '')
    # The same decision drives both the button and the submitted job.
    # Negative-only reviews remain useful even before the first target.
    next_round = None
    if not common_reason:
        if not needs_target:
            next_round = 'train'
        else:
            next_round = 'find' if fitted else 'random'
    remaining = model.review_unreviewed_count if model.review_queue else 0
    return LearningActions(
        next_round=next_round,
        review=bool(idle and compatible and model.review_queue and review_available),
        remaining=remaining,
        round_reason=common_reason,
        label_changes=changes, new_examples=added,
    )


def review_start_index(model):
    """Resume the current position; recover unfinished items after reaching the end."""
    if not model.review_queue:
        return 0
    if model.current_candidate is not None:
        return model.review_index
    for index, candidate in enumerate(model.review_queue):
        if (model.selected_classifier.label_for(candidate.ref) is None
                and candidate.ref not in model.review_skipped_refs):
            return index
    return 0  # A completed batch can be reopened to correct earlier decisions.

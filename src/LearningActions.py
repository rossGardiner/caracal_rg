"""Shared, lightweight enablement rules for the active-learning controls."""
from dataclasses import dataclass


@dataclass(frozen=True)
class LearningActions:
    train: bool
    find: bool
    review: bool
    scan: bool
    remaining: int
    scan_reason: str


def learning_actions(model, *, busy=False, can_prepare=False, saved=False,
                     scan_blocker=None, review_available=True, compatible=True, inference_compatible=None):
    inference_compatible = compatible if inference_compatible is None else inference_compatible
    definition = model.selected_classifier
    idle = (not busy and not model.library_operation_running and not model.round_running
            and model.status.name != 'PREPARING' and definition is not None)
    ready = model.is_ready
    fitted = (model.learner.classifier.is_fitted if ready else saved)
    positive = model.positive_label_count
    # A stale pretrained head with no positive labels can still propose
    # examples so the user can acquire the first positive training label.
    can_find = fitted and (not getattr(definition, 'weights_stale', False) or not positive)
    remaining = model.review_unreviewed_count if model.review_queue else 0
    return LearningActions(
        train=bool(idle and compatible and (ready or can_prepare) and positive),
        find=bool(idle and compatible and (ready or can_prepare) and can_find),
        review=bool(idle and compatible and model.review_queue and review_available),
        scan=bool(idle and inference_compatible and scan_blocker is None and fitted
                  and not getattr(definition, 'weights_stale', False)),
        remaining=remaining,
        scan_reason=('Classifier does not match the prepared recordings.' if not inference_compatible else scan_blocker) or ('Wait for the current operation.' if not idle else
                                    'Scan saved embeddings and open detection results.'),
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


def recommended_action(state, *, stale, fitted, can_navigate):
    """Suggest the next valid action without launching it or claiming accuracy."""
    if state.review and state.remaining:
        return 'review'
    if state.train and (stale or not fitted):
        return 'train'
    if state.scan and can_navigate:
        return 'scan'
    if state.find:
        return 'find'
    if state.train:
        return 'train'
    return None

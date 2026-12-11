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
    train_reason: str
    find_reason: str
    needs_target: bool


def learning_actions(model, *, busy=False, can_prepare=False, saved=None,
                     scan_blocker=None, review_available=True, compatible=True, inference_compatible=None):
    inference_compatible = compatible if inference_compatible is None else inference_compatible
    definition = model.selected_classifier
    idle = (not busy and not model.library_operation_running and not model.round_running
            and model.status.name != 'PREPARING' and definition is not None)
    ready = model.is_ready
    runtime_fitted = ready and model.learner.classifier.is_fitted
    # Scans use committed weights, never the current in-memory learner. Callers
    # with a store snapshot explicitly supply saved, including False.
    if saved is None:
        saved = runtime_fitted
    fitted = runtime_fitted if ready else saved
    needs_target = not model.positive_label_count
    stale = getattr(definition, 'weights_stale', False)
    can_learn = compatible and (ready or can_prepare)
    common_reason = ('Select a classifier.' if definition is None else
                     'Wait for the current operation or recording preparation.' if not idle else
                     'Prepare recordings with the classifier’s required pipeline.' if not compatible else
                     'The training pipeline is unavailable.' if not (ready or can_prepare) else '')
    train_reason = common_reason or ('Confirm at least one target sound or import target audio before training.'
                                     if needs_target else '')
    # Before the first target, use fitted predictions when available and
    # uniform random review otherwise. Never fabricate training labels.
    find_reason = common_reason or ('Train using your target examples first.' if not fitted and not needs_target else
                                    'Retrain on the latest labels before finding more examples.'
                                    if stale and not needs_target else '')
    scan_reason = (scan_blocker or ('Select a classifier.' if definition is None else
                   'Wait for the current operation or recording preparation.' if not idle else
                   'Prepare recordings with the classifier’s required pipeline.' if not inference_compatible else
                   'Retrain on the latest labels before scanning.' if stale else
                   'Train this classifier before scanning.' if not saved else ''))
    remaining = model.review_unreviewed_count if model.review_queue else 0
    return LearningActions(
        train=bool(idle and can_learn and not needs_target),
        find=bool(idle and can_learn and (needs_target or (fitted and not stale))),
        review=bool(idle and compatible and model.review_queue and review_available),
        scan=bool(idle and inference_compatible and scan_blocker is None and saved and not stale),
        remaining=remaining,
        scan_reason=scan_reason,
        train_reason=train_reason,
        find_reason=find_reason,
        needs_target=needs_target,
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
    if state.find and state.needs_target:
        return 'find'
    if state.scan and can_navigate:
        return 'scan'
    if state.find:
        return 'find'
    if state.train:
        return 'train'
    return None

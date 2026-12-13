"""Persist human training labels before publishing changes to the runtime.

Review, the examples browser and detection-to-training actions use one edit
operation. Qt notification and user-facing dialogs belong to the controller.
"""
from dataclasses import replace

from src.ActiveLearner import BinaryLabel
from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey


def commit_definition(model, store, updated):
    previous = model.classifier_definitions
    replacements = tuple(updated if item.classifier_id == updated.classifier_id else item
                         for item in previous)
    if replacements != previous:
        store.save(replacements)
        model.replace_classifier(updated)


def set_labels(model, store, classifier_id, refs, embedding_space, label, *, advance_review=False, context=None):
    """One durable label-editing path for review, training examples and detections.

    Do not publish labels, review statistics or navigation until the save
    succeeds. Existing model weights remain available for warm-starting.
    """
    if not isinstance(embedding_space, EmbeddingSpaceKey):
        return False, False, 'Invalid embedding space.'
    if label is not None and not isinstance(label, BinaryLabel):
        return False, False, 'Invalid human label.'
    refs = tuple(refs)
    if not refs or any(not isinstance(ref, EmbeddingRef) for ref in refs):
        return False, False, 'Select valid training examples.'
    definition = next((item for item in model.classifier_definitions
                       if item.classifier_id == classifier_id), None)
    if definition is None or definition.embedding_space != embedding_space:
        return False, False, 'Classifier is missing or uses a different embedding space.'
    if (model.library_operation_running or model.round_running or model.status.name == "PREPARING"):
        return False, False, 'Wait for the current learning operation to finish.'
    session = model.review_sessions.get(classifier_id)
    if session is not None and not session.matches(definition):
        session = None
    selected = set(refs)
    if advance_review and (session is None or model.review_session != session
                           or model.current_candidate is None
                           or selected != {model.current_candidate.ref}):
        return False, False, 'The review selection has changed.'
    if label is not None and selected.intersection(definition.learning_probes.global_refs):
        return False, False, 'Selection contains reserved reference samples. They must remain unlabelled for comparable learning metrics.'
    if label is not None:
        excluded = model.partitions.training_exclusions(classifier_id, context)
        if any(ref in excluded for ref in selected):
            return False, False, "Choose chunks from the classifier’s selected Train partitions."
    previous = {item.ref: item.label for item in definition.labels}
    changed = tuple(ref for ref in selected if previous.get(ref) is not label)
    updated = definition.with_labels_bulk(changed, label)
    if changed:
        updated = replace(updated, weights_stale=store.has_model_state(classifier_id))
    if session is not None:
        session = replace(session, skipped=session.skipped - (selected if label is not None else set(changed)),
                          index=session.index + int(advance_review))
        updated = session.with_outcomes(updated)
    try:
        commit_definition(model, store, updated)
    except (OSError, TypeError, ValueError) as exc:
        return False, False, f'Could not save training labels: {exc}'
    if session is not None:
        model.set_review_session(session)
    if model.selected_classifier_id == classifier_id and model.is_ready:
        for ref in changed:
            if label is None:
                model.learner.remove_label(ref)
            else:
                model.learner.label(ref, label)
    if model.selected_classifier_id == classifier_id:
        model.round_error = None
    description = label.name.title() if label is not None else 'Removed'
    return True, bool(changed), (f'{definition.name}: {description} for {len(changed):,} training examples.'
                  if changed else f'{definition.name}: no label changes needed.')


def skip_candidate(model, store):
    if model.library_operation_running or model.round_running or model.status.name == "PREPARING":
        return False, "Wait for the current learning operation to finish."
    session = model.review_session
    candidate = model.current_candidate
    if session is None or candidate is None:
        return True, ''
    skipped = session.skipped
    if model.current_candidate_label is None:
        skipped = skipped | {candidate.ref}
    updated = replace(session, skipped=skipped, index=session.index + 1)
    definition = model.selected_classifier
    try:
        commit_definition(model, store, updated.with_outcomes(definition))
    except (OSError, TypeError, ValueError) as exc:
        return False, f'Could not save review decision: {exc}'
    model.set_review_session(updated)
    return True, ''

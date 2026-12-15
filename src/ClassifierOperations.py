"""Synchronous domain operations submitted by the controller, never Qt callbacks.

Inputs are snapshots; no widget or live application model is mutated here.
"""
from dataclasses import replace

from src.ActiveLearner import ActiveLearningRoundResult
from src.LearningEdits import set_labels, skip_candidate
from src.LearningMetrics import LearningRound, EpochRecall, evaluate_probe, positive_sets
from src.ReviewSession import ReviewSession
from src.ModelLibrary import ModelLibrary, refinement_definition, validate_state


def run_and_commit_round(store, definitions, definition, learner, *, find_examples, train,
                         progress_callback, test_partitions=(), preferred_bins=None):
    store.assert_current()
    probe = definition.learning_probes
    if (definition.active_run and not probe.predictions and learner.classifier.is_fitted
            and definition.learning_history[definition.active_run - 1].entropy is not None):
        # Only the last hard predictions are stored. After switching branches,
        # recover the parent's baseline before fit replaces the selected weights.
        probe, _, _ = evaluate_probe(learner.corpus, learner.classifier, probe)
    result = learner.run_round(find_examples=find_examples, train=train, preferred_bins=preferred_bins,
                               probe_refs=probe, progress_callback=progress_callback)
    if not isinstance(result, ActiveLearningRoundResult):
        raise TypeError("Invalid learning round result")
    row = LearningRound.from_result(definition, result)
    trained = result.training is not None
    if test_partitions and learner.classifier.is_fitted:
        threshold = definition.active_learning_parameters.recall_threshold
        metrics = []
        for sample in positive_sets(test_partitions):
            hits = sample.detected(learner.corpus, learner.classifier, threshold)
            metrics.append(EpochRecall(sample.key, len(sample.refs), (hits,), threshold))
        row = replace(row, tests=tuple(metrics))
    updated = replace(definition,
                      learning_history=definition.learning_history + (row,),
                      active_run=None,
                      learning_probes=result.probe_refs,
                      learning_label_edits=0 if trained else definition.learning_label_edits,
                      weights_stale=False if trained else definition.weights_stale)
    if result.review_queue:
        ReviewSession.for_round(updated, result.review_queue)
    replacements = tuple(updated if item.classifier_id == definition.classifier_id else item for item in definitions)
    if trained:
        store.commit_model(replacements, definition.classifier_id, learner.classifier.export_state())
    else:
        store.save(replacements)
    return result, updated


def save_new(store, definitions, item):
    store.save(definitions + (item,))
    return item, True


def refine(store, definitions, source, space, pipeline_name):
    store.assert_current()
    state = store.load_model_state(source.classifier_id)
    if state is None:
        raise ValueError('Classifier has no fitted weights')
    item = refinement_definition(source, definitions, space, pipeline_name,
                                 revision=store.model_state_signature(source.classifier_id))
    store.commit_model(definitions + (item,), item.classifier_id,
                       validate_state(state, item.classifier_parameters.hidden_dimension))
    return item, True


def export(store, item, filename, *, overwrite=True):
    store.assert_current()
    revision = store.model_state_signature(item.classifier_id)
    if not revision or item.weights_stale or not item.pipeline_signature:
        raise ValueError('Train the classifier on its latest labels before publishing')
    state = store.load_model_state(item.classifier_id)
    return ModelLibrary.export(filename, item, state, revision, overwrite=overwrite)


def edit_snapshot(snapshot, store, args=None, *, advance_review=False, context=None):
    """Only the detached state is edited. Publish it after the durable save."""
    if snapshot.learner is not None:
        snapshot.learner = snapshot.learner.fork_for_edit()
    if args is None:
        success, message = skip_candidate(snapshot, store)
        changed = False
    else:
        success, changed, message = set_labels(snapshot, store, *args, advance_review=advance_review, context=context)
    if not success:
        raise ValueError(message)
    return snapshot, changed, message


def save_settings(store, definitions, definition, parameters, pipeline_name):
    updated = definition.with_parameters(classifier_parameters=parameters[0],
                                         active_learning_parameters=parameters[1])
    imports = parameters[2]
    if imports and updated.embedding_space is None:
        updated = updated.with_binding(pipeline_name=pipeline_name, embedding_space=imports[0].space)
    updated = replace(updated, imported_examples=imports)
    if updated == definition:
        return definition
    training_changed = (updated.classifier_parameters != definition.classifier_parameters
                        or updated.imported_examples != definition.imported_examples)
    architecture_changed = (updated.classifier_parameters.hidden_dimension !=
                            definition.classifier_parameters.hidden_dimension)
    if training_changed:
        updated = replace(updated, weights_stale=not architecture_changed and
                          store.has_model_state(definition.classifier_id))
    if architecture_changed:
        updated = replace(updated, active_run=0,
                          learning_probes=replace(updated.learning_probes, predictions=()))
    replacements = tuple(updated if item.classifier_id == updated.classifier_id else item for item in definitions)
    store.save(replacements, clear_model_id=definition.classifier_id if architecture_changed else None)
    return updated


def publish_model(store, item, name, root):
    """Publish a named fitted snapshot without changing project-owned work."""
    from pathlib import Path
    from src.ModelLibrary import EXTENSION
    name = name.strip()
    if (not name or name.startswith('.') or name.endswith('.')
            or len(name.encode('utf-8')) > 180
            or any(ch in name for ch in '/\\:*?"<>|')
            or any(ord(ch) < 32 for ch in name)
            or name.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL',
                *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}):
        raise ValueError('Choose a simple model name without path separators or special filename characters.')
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / (name + EXTENSION)
    # Do not overwrite a mature published model accidentally.
    if any(path.name.casefold() == destination.name.casefold() for path in root.iterdir()):
        raise ValueError(f'A model named {name!r} already exists. Choose a different name.')
    try:
        return export(store, replace(item, name=name), destination, overwrite=False)
    except FileExistsError:
        raise ValueError(f'A model named {name!r} already exists. Choose a different name.') from None

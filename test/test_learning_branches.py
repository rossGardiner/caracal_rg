"""Saved model revisions and the learning history must follow the same path."""
from dataclasses import replace
import json
import sqlite3

import numpy as np
import pytest

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
from src.ActiveLearner import ActiveLearner, BinaryLabel
from src.BinaryEmbeddingClassifier import BinaryClassifierParameters, BinaryEmbeddingClassifier
from src.ClassifierOperations import run_and_commit_round
from src.EmbeddingCorpus import EmbeddingBatch, EmbeddingCorpus, EmbeddingRef, EmbeddingSpaceKey
from src.LearningMetrics import LearningRound, ProbeRefs


class _Source:
    refs = tuple(EmbeddingRef('a', i) for i in range(8))

    def iter_refs(self, space):
        yield from self.refs

    def load_refs(self, space, refs):
        refs = tuple(refs)
        vectors = np.array([[(-1.) ** r.chunk_index] for r in refs], dtype=np.float32)
        return EmbeddingBatch(refs, vectors.reshape(-1, 1))

    def iter_batches(self, space, batch_size, progress_callback=None):
        yield self.load_refs(space, self.refs)


def _two_runs(tmp_path):
    torch = pytest.importorskip('torch')
    store = ActiveLearningClassifierStore(tmp_path / 'models.sqlite')
    item = ActiveLearningClassifierDefinition('id', 'Lion', pipeline_name='P',
        embedding_space=EmbeddingSpaceKey('p', 'm'), classifier_parameters=BinaryClassifierParameters(epochs=1))
    item = item.with_label(_Source.refs[0], BinaryLabel.POSITIVE)
    item = item.with_label(_Source.refs[1], BinaryLabel.NEGATIVE)
    for n, sign in enumerate((1, -1), 1):
        row = LearningRound(str(n), 1, 1, 0, 1, entropy=.01)
        item = replace(item, learning_history=item.learning_history + (row,),
                       learning_probes=ProbeRefs(_Source.refs[2:4], (int(sign > 0), int(sign < 0))))
        state = {'embedding_dimension': 1, 'model_state': {
            'network.weight': torch.tensor([[10. * sign]]), 'network.bias': torch.zeros(1)}}
        store.commit_model((item,), 'id', state, revision=f'v{n}')
    return store, item


def _run(store, item, train):
    classifier = BinaryEmbeddingClassifier(item.classifier_parameters)
    classifier.restore_state(store.load_model_state('id'))
    learner = ActiveLearner(corpus=EmbeddingCorpus(space=item.embedding_space, source=_Source()),
                            classifier=classifier)
    for label in item.labels:
        learner.label(label.ref, label.label)
    _, updated = run_and_commit_round(store, (item,), item, learner, train=train,
                                      find_examples=True, progress_callback=None)
    return updated


def test_train_and_find_branch_from_selected_weights(tmp_path):
    store, item = _two_runs(tmp_path)
    original = item.learning_history
    selected = store.select_revision(item, 'v1')
    branch = _run(store, selected, train=True)
    assert branch.run_path == (1, 3)
    assert branch.learning_history[:2] == original
    assert branch.learning_history[-1].kappa == 1.0
    assert store.load_model_state('id')['model_state']['network.weight'].item() > 9
    third = store.cached_model_revision('id')
    assert third not in ('v1', 'v2')

    selected = store.select_revision(branch, 'v1')
    found = _run(store, selected, train=False)
    assert found.run_path == (1, 4)
    assert store.run_revisions(found)[4] == 'v1'
    assert len(store.revision_ids('id')) == 3
    assert found.learning_history[-1].kappa == 1.0

    store = ActiveLearningClassifierStore(store.path)
    saved, = store.load()
    assert saved == found
    with pytest.raises(ValueError, match='match'):
        store.select_revision(saved, third, run_number=4)
    other = store.select_revision(saved, 'v2')
    assert other.run_path == (1, 2)
    assert store.load_model_state('id')['model_state']['network.weight'].item() < 0
    restored = store.select_revision(other, 'v1', run_number=4)
    final = _run(store, restored, train=True)
    assert final.run_path == (1, 4, 5)
    assert final.labels == item.labels
    assert store.load() == (final,)
    assert store.select_revision(final, third).run_path == (1, 3)


def test_old_project_uses_selected_revision_and_rejects_invalid_links(tmp_path):
    store, item = _two_runs(tmp_path)
    payload = item.to_dict()
    payload.pop('active_run')
    for row in payload['learning_history']:
        row.pop('parent_run')
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE classifiers SET revision='v1', definition=?", (json.dumps(payload),))
    saved, = store.load()
    assert saved.run_path == (1,)
    assert saved.learning_probes.predictions == ()
    assert saved.run_parents == (0, 1)
    with pytest.raises(ValueError):
        replace(saved, active_run=3)
    for parent in (-1, 2, 3, True):
        with pytest.raises(ValueError):
            replace(saved, learning_history=(item.learning_history[0],
                    replace(item.learning_history[1], parent_run=parent)))


def test_negative_only_batches_keep_weights_until_first_positive(tmp_path):
    torch = pytest.importorskip('torch')
    from src.ActiveLearner import ActiveLearningParameters
    from src.ActiveLearningModel import ActiveLearningModel
    from src.LearningActions import learning_actions
    from src.LearningEdits import set_labels

    store = ActiveLearningClassifierStore(tmp_path / 'negative.sqlite')
    space = EmbeddingSpaceKey('p', 'm')
    item = ActiveLearningClassifierDefinition('id', 'Lion', pipeline_name='P', embedding_space=space,
        classifier_parameters=BinaryClassifierParameters(epochs=1),
        active_learning_parameters=ActiveLearningParameters(review_queue_size=2))
    weights = {'embedding_dimension': 1, 'model_state': {
        'network.weight': torch.tensor([[10.]]), 'network.bias': torch.zeros(1)}}
    store.commit_model((item,), 'id', weights, revision='original')
    model = ActiveLearningModel(available_pipelines=('P',))
    model.add_classifier(item)
    classifier = BinaryEmbeddingClassifier(item.classifier_parameters)
    classifier.restore_state(weights)
    corpus = EmbeddingCorpus(space=space, source=_Source())
    learner = ActiveLearner(corpus=corpus, classifier=classifier, parameters=item.active_learning_parameters)
    model.set_prepared_context(embedding_space=space, cache_root=tmp_path, corpus=corpus, learner=learner)

    def advance(bins=None):
        mode = learning_actions(model).next_round
        result, updated = run_and_commit_round(store, model.classifier_definitions,
            model.selected_classifier, learner, train=mode == 'train', find_examples=True,
            preferred_bins=bins, progress_callback=None)
        model.replace_classifier(updated)
        model.set_round_result(result)
        return result

    negatives = set()
    for bins, high in ((range(49, 50), True), (range(0, 1), False)):
        assert learning_actions(model).next_round == 'find'
        batch = advance(bins)
        assert batch.training is None
        assert all((c.probability > .5) == high for c in batch.review_queue)
        refs = {c.ref for c in batch.review_queue}
        assert len(refs) == 2 and not refs.intersection(negatives)
        assert set_labels(model, store, 'id', refs, space, BinaryLabel.NEGATIVE)[0]
        negatives.update(refs)
    assert store.revision_ids('id') == ('original',)
    assert model.selected_classifier.training_parents == {}
    assert learning_actions(model).next_round == 'find'
    candidate = advance().review_queue[0]
    assert candidate.ref not in negatives
    assert set_labels(model, store, 'id', (candidate.ref,), space, BinaryLabel.POSITIVE)[0]
    assert learning_actions(model).next_round == 'train'
    assert advance().training.available_negative_count >= 4
    assert learning_actions(model).next_round == 'train'
    assert learning_actions(model).label_changes == 0
    saved, = store.load()
    assert saved.negative_count == 4
    assert saved.training_parents == {4: 0}
    assert len(store.revision_ids('id')) == 2

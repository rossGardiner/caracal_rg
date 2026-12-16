"""Headless tests for the guided workflow and atomic audio creation."""
import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
from src.ActiveLearningModel import ActiveLearningModel, ActiveLearningStatus
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.LearningSession import LearningSession
from src.ClassifierOperations import save_new
from embedding_fixtures import make_store
from src.ImportedPositiveExamples import ImportedPositiveExamples


def workspace():
    return SimpleNamespace(selected_classifier_id='id', round_error=None, error=None,
        round_running=False, status=ActiveLearningStatus.READY, is_ready=True,
        can_run_round=True, positive_label_count=1, last_round_result=object(),
        review_queue=(object(),), current_candidate=object(),
        selected_classifier=SimpleNamespace(labels=(), weights_stale=False))


def test_explicit_train_prepares_runs_and_finishes_without_auto_retraining():
    model = workspace()
    session = LearningSession('id')
    model.status = ActiveLearningStatus.PREPARING
    model.is_ready = False
    assert session.advance(model) is None
    model.status = ActiveLearningStatus.READY
    model.is_ready = True
    assert session.advance(model) == 'train'
    model.round_running = True
    assert session.advance(model) is None
    model.round_running = False
    assert session.advance(model) == 'finish'
    assert session.message == 'Review batch ready.'
    model.selected_classifier.weights_stale = True
    assert session.advance(model) is None


@pytest.mark.parametrize("fitted", [True, False])
def test_find_examples_before_first_positive_with_or_without_fitted_weights(fitted):
    model = workspace()
    model.positive_label_count = 0
    model.learner = SimpleNamespace(classifier=SimpleNamespace(is_fitted=fitted))
    session = LearningSession('id', train=False)
    assert session.advance(model) == 'find'
    assert session.advance(model) == 'finish'


def test_training_requires_confirmed_target():
    model = workspace()
    model.positive_label_count = 0
    session = LearningSession('id')
    assert session.advance(model) == 'finish'
    assert 'positive examples' in session.message


@pytest.mark.parametrize('failure', ['selection', 'preparation', 'round', 'activation', 'not-ready'])
def test_errors_stop_without_launching_more_work(failure):
    model = workspace()
    session = LearningSession('id')
    if failure == 'selection':
        model.selected_classifier_id = 'other'
    elif failure == 'preparation':
        model.error = 'Cannot prepare'
    elif failure == 'round':
        assert session.advance(model) == 'train'
        model.round_error = 'Cannot fit'
    elif failure == 'not-ready':
        model.is_ready = False
    else:
        assert session.abort('Cannot activate audio') == 'finish'
        assert session.advance(model) is None
        return
    assert session.advance(model) == 'finish'
    assert session.advance(model) is None


@pytest.mark.parametrize("result,queue,message", [
    (None, (), "Learning round did not complete."),
    (object(), (), "No review candidates found."),
    (object(), (object(),), "Review batch ready."),
])
def test_round_completion_reports_result(result, queue, message):
    model = workspace()
    session = LearningSession('id')
    assert session.advance(model) == 'train'
    model.last_round_result = result
    model.review_queue = queue
    assert session.advance(model) == 'finish'
    assert session.message == message


def test_imported_audio_is_persisted_in_project_store(tmp_path):
    space = EmbeddingSpaceKey('pipeline-hash', 'perch')
    example = ImportedPositiveExamples.from_vectors('lion.wav', 'a' * 64, space, np.ones((2, 3)))
    store = ActiveLearningClassifierStore(tmp_path / 'classifiers.sqlite3')
    assert store.load() == ()
    item = ActiveLearningClassifierDefinition('id', 'Lion', pipeline_name='Guided',
                                               embedding_space=space, imported_examples=(example,))
    assert save_new(store, (), item) == (item, True)
    assert item.positive_count == 2
    assert ActiveLearningClassifierStore(store.path).load() == (item,)
    other = ActiveLearningClassifierDefinition('id2', 'Lion', embedding_space=space)
    with pytest.raises(ValueError):
        save_new(store, (item,), other)
    assert store.load() == (item,)


def test_final_fit_uses_real_weights_without_rescoring(tmp_path, monkeypatch):
    from src.ActiveLearner import ActiveLearner, ActiveLearningStage
    from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
    from src.CachedEmbeddingSource import CachedEmbeddingSource
    from src.EmbeddingCorpus import EmbeddingCorpus, EmbeddingRef
    cache, space = make_store(tmp_path, name='perch')
    for i in range(4):
        cache.save('recording', i, space.pipeline_hash, space.embedding_name,
                   np.array([i, 1], dtype=np.float32))
    example = ImportedPositiveExamples.from_vectors('bird.wav', 'a' * 64, space, [[3, 1]])
    learner = ActiveLearner(corpus=EmbeddingCorpus(space=space, source=CachedEmbeddingSource(cache)),
        classifier=BinaryEmbeddingClassifier(BinaryClassifierParameters(epochs=1, negative_to_positive_ratio=1)),
        imported_examples=(example,))
    learner.label_negative(EmbeddingRef('recording', 0))
    first = learner.run_round()
    assert first.review_queue
    learner.label_positive(first.review_queue[0].ref)
    monkeypatch.setattr(learner, '_score_corpus', Mock(side_effect=AssertionError('Unnecessary rescore')))
    progress = []
    last = learner.run_round(progress_callback=progress.append, find_examples=False)
    assert last.training is not None
    assert last.review_queue == () and last.scored_unlabelled_count == 0
    assert learner.classifier.is_fitted
    assert any(p.stage is ActiveLearningStage.TRAINING for p in progress)
    assert not any(p.stage is ActiveLearningStage.SCORING for p in progress)


@pytest.mark.parametrize('positive, fitted, stale, expected', [
    (False, False, False, 'random'),
    (False, True, False, 'find'),
    (False, True, True, 'find'),  # Negative labels only, pre-trained model.
    (True, False, False, 'train'),
    (True, True, True, 'train'),
    (True, True, False, 'train'),
])
@pytest.mark.parametrize('ready', [False, True])
def test_next_round_choice(positive, fitted, stale, expected, ready):
    from src.LearningActions import learning_actions

    model = workspace()
    model.is_ready = ready
    model.learner = SimpleNamespace(classifier=SimpleNamespace(is_fitted=fitted)) if ready else None
    model.selected_classifier = replace(ActiveLearningClassifierDefinition.create('Lion'), weights_stale=stale)
    model.positive_label_count = int(positive)
    model.review_queue = ()
    model.library_operation_running = False
    options = dict(can_prepare=True, saved=fitted)
    assert learning_actions(model, **options).next_round == expected
    assert learning_actions(model, busy=True, **options).next_round is None
    assert learning_actions(model, compatible=False, **options).next_round is None

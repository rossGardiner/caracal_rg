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
from src.GuidedLearningSession import GuidedLearningSession
from src.ImportedPositiveExamples import ImportedPositiveExamples


def workspace():
    return SimpleNamespace(selected_classifier_id='id', round_error=None, error=None,
        round_running=False, status=ActiveLearningStatus.READY, is_ready=True,
        can_run_round=True, positive_label_count=1, last_round_result=object(),
        review_queue=(object(),), current_candidate=object(),
        selected_classifier=SimpleNamespace(labels=(), weights_stale=False))


def test_one_click_prepare_train_review_and_repeat():
    model = workspace()
    session = GuidedLearningSession('id')
    model.status = ActiveLearningStatus.PREPARING
    model.is_ready = False
    assert session.advance(model) is None
    model.status = ActiveLearningStatus.READY
    model.is_ready = True
    assert session.advance(model) == 'train'
    model.round_running = True
    assert session.advance(model) is None
    model.round_running = False
    assert session.advance(model) == 'review'
    assert session.advance(model) is None
    model.selected_classifier.labels = ('new positive',)
    model.selected_classifier.weights_stale = True
    model.current_candidate = None
    assert session.advance(model) == 'train'
    model.selected_classifier.weights_stale = False
    model.current_candidate = object()
    assert session.advance(model) == 'review'
    session.finish()
    assert session.advance(model) == 'finish'
    assert 'ready to scan' in session.message
    assert session.advance(model) is None


def test_finish_halfway_through_review_fits_new_labels_once():
    model = workspace()
    session = GuidedLearningSession('id')
    assert session.advance(model) == 'train'
    assert session.advance(model) == 'review'
    model.selected_classifier.labels = ('new positive',)
    model.selected_classifier.weights_stale = True
    session.finish()
    assert session.advance(model) == 'train'
    assert session.phase == 'final'
    model.round_running = True
    assert session.advance(model) is None
    model.round_running = False
    model.selected_classifier.weights_stale = False
    assert session.advance(model) == 'finish'
    assert 'ready to scan' in session.message


def test_all_skipped_does_not_loop_forever():
    model = workspace()
    session = GuidedLearningSession('id')
    assert session.advance(model) == 'train'
    assert session.advance(model) == 'review'
    model.current_candidate = None
    assert session.advance(model) == 'finish'


def test_pretrained_negative_only_reviews_can_continue_but_not_claim_fitted():
    model = workspace()
    model.positive_label_count = 0
    session = GuidedLearningSession('id')
    assert session.advance(model) == 'train'  # score-only for a fitted head
    assert session.advance(model) == 'review'
    model.selected_classifier.labels = ('negative',)
    model.selected_classifier.weights_stale = True
    model.current_candidate = None
    assert session.advance(model) == 'train'  # more candidates, no invented positive
    model.current_candidate = object()
    assert session.advance(model) == 'review'
    session.finish()
    assert session.advance(model) == 'finish'
    assert 'label a positive' in session.message


@pytest.mark.parametrize('failure', ['selection', 'preparation', 'round', 'activation'])
def test_errors_stop_without_launching_more_work(failure):
    model = workspace()
    session = GuidedLearningSession('id')
    if failure == 'selection':
        model.selected_classifier_id = 'other'
    elif failure == 'preparation':
        model.error = 'Cannot prepare'
    elif failure == 'round':
        assert session.advance(model) == 'train'
        model.round_error = 'Cannot fit'
    else:
        assert session.abort('Cannot activate audio') == 'finish'
        assert session.advance(model) is None
        return
    assert session.advance(model) == 'finish'
    assert 'ready to scan' not in session.message


def test_finish_while_worker_running_does_not_start_another_round():
    model = workspace()
    session = GuidedLearningSession('id')
    assert session.advance(model) == 'train'
    model.round_running = True
    session.finish()
    assert session.advance(model) is None
    model.round_running = False
    assert session.advance(model) == 'finish'


def test_empty_review_queue_finishes():
    model = workspace()
    session = GuidedLearningSession('id')
    assert session.advance(model) == 'train'
    model.review_queue = ()
    assert session.advance(model) == 'finish'


def test_imported_audio_is_persisted_and_bound_before_selection(tmp_path):
    source = Path(__file__).resolve().parents[1] / 'src' / 'ActiveLearningController.py'
    tree = ast.parse(source.read_text())
    controller = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ActiveLearningController')
    method = next(n for n in controller.body if isinstance(n, ast.FunctionDef) and n.name == 'create_classifier_from_audio')
    namespace = dict(globals())
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    create = namespace[method.name]
    space = EmbeddingSpaceKey('pipeline-hash', 'perch')
    example = ImportedPositiveExamples.from_vectors('lion.wav', 'a' * 64, space, np.ones((2, 3)))
    store = ActiveLearningClassifierStore(tmp_path / 'classifiers.json')
    owner = SimpleNamespace(model=ActiveLearningModel(('Guided',)), classifier_store=store,
        _definitions={'Guided': object()}, _shared_pipeline_space=lambda _: space,
        _invalidate_pending_prepare=Mock(), _invalidate_pending_round=Mock(), refresh_view=Mock())
    with pytest.raises(ValueError, match='Import positive audio'):
        create(owner, 'Empty', 'Guided', ())
    assert owner.model.classifier_definitions == ()
    with pytest.raises(ValueError):
        create(owner, 'Wrong pipeline', 'Guided', (replace(example, space=EmbeddingSpaceKey('different', 'perch')),))
    assert not store.path.exists()
    with pytest.raises(OSError):
        original = owner.classifier_store
        owner.classifier_store = SimpleNamespace(save=Mock(side_effect=OSError('disk full')))
        try:
            create(owner, 'Lion', 'Guided', (example,))
        finally:
            owner.classifier_store = original
    assert owner.model.classifier_definitions == ()
    item = create(owner, 'Lion', 'Guided', (example,))
    assert item.positive_count == 2
    assert item.embedding_space == space
    assert owner.model.selected_classifier == item
    assert store.load() == (item,)
    with pytest.raises(ValueError, match='already exists'):
        create(owner, 'Lion', 'Guided', (example,))


def test_final_fit_uses_real_weights_without_rescoring(tmp_path, monkeypatch):
    from src.ActiveLearner import ActiveLearner, ActiveLearningStage
    from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
    from src.CachedEmbeddingSource import CachedEmbeddingSource
    from src.EmbeddingCache import EmbeddingCache
    from src.EmbeddingCorpus import EmbeddingCorpus, EmbeddingRef
    space = EmbeddingSpaceKey('pipeline', 'perch')
    cache = EmbeddingCache(tmp_path)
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

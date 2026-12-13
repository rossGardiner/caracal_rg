"""Exercise actual scan orchestration without requiring Qt."""
import ast
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ActiveLearningModel import ActiveLearningStatus
from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
from src.DetectionScanner import DetectionScanner, DetectionScanProgress
from src.DetectionStore import DetectionStore
from src.DetectionsModel import DetectionsModel
from src.Partitions import PartitionCatalog
from embedding_fixtures import make_store
from src.EmbeddingStore import EmbeddingStore
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.CachedEmbeddingSource import open_embedding_corpus


@pytest.fixture
def controller():
    source = Path(__file__).resolve().parents[1] / 'src' / 'DetectionsController.py'
    tree = ast.parse(source.read_text(encoding="utf-8"))
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DetectionsController')
    methods = [n for n in original.body if isinstance(n, ast.FunctionDef) and n.name in (
        '_scan_definition', '_scan_blocker', 'scan_blocker_for', 'generate',
        '_scan_progress', '_scan_ready', '_scan_failed', 'cancel_scan')]
    for method in methods:
        method.decorator_list = []
    klass = ast.ClassDef(name='Controller', bases=[], keywords=[], body=methods, decorator_list=[])
    ns = dict(globals())
    exec(compile(ast.fix_missing_locations(ast.Module(body=[klass], type_ignores=[])), str(source), 'exec'), ns)
    return ns['Controller']()


def configure(controller, tmp_path, *, stale=False):
    cache, space = make_store(tmp_path / 'cache')
    for i in range(5):
        cache.save('recording', i, space.pipeline_hash, space.embedding_name, np.array([i, 1], dtype=np.float32))
    corpus = open_embedding_corpus(cache, space)
    params = BinaryClassifierParameters(epochs=1)
    classifier = BinaryEmbeddingClassifier(params)
    classifier.fit(np.array([[1, 1]], dtype=np.float32), np.array([[0, 1]], dtype=np.float32))
    definition = ActiveLearningClassifierDefinition('chosen', 'Lion', pipeline_name='Pipeline',
        embedding_space=space, classifier_parameters=params, weights_stale=stale)
    controller.model = DetectionsModel(classifier_id='chosen')
    controller._available_classifiers = (definition,)
    controller.active_learning_model = SimpleNamespace(classifier_definitions=(definition,), library_operation_running=False,
        round_running=False, status=ActiveLearningStatus.SELECTED,
        is_ready=False, selected_classifier_id='different', available_pipelines=('Pipeline',))
    controller.active_learning_model.partitions = PartitionCatalog()
    controller.recording_context = None
    controller.classifier_store = SimpleNamespace(cached_model_revision=lambda _: "revision", load_model_state=lambda _: classifier.export_state())
    controller.scan_compatible = lambda _: True
    controller.scan_corpus_job = Mock(return_value=lambda: corpus)
    controller.store = DetectionStore(tmp_path / 'detections.sqlite3')
    controller.scan_jobs = SimpleNamespace(submit=Mock(), report_progress=Mock())
    controller._scan_request_id = 0
    controller._exporting = False
    controller._verifying = False
    controller._historical_classifier_ids = ()
    controller._update_scan_enabled = Mock()
    controller._update_export_enabled = Mock()
    controller.view = SimpleNamespace(show_status=Mock(), start_scan_progress=Mock(),
        update_scan_progress=Mock(), finish_scan_progress=Mock())
    controller.view.scan_scope = SimpleNamespace(currentData=lambda: 'all', currentText=lambda: 'All data')
    controller.refresh_runs = Mock()
    return definition, corpus


def test_scan_another_classifier_without_preparing_training_view(controller, tmp_path):
    definition, corpus = configure(controller, tmp_path)
    assert controller._scan_blocker() is None
    controller.generate(0.0)
    controller.scan_corpus_job.assert_called_once_with(definition)
    assert controller.model.scanning
    assert controller.active_learning_model.selected_classifier_id == 'different'
    _, job = controller.scan_jobs.submit.call_args.args
    run = job()
    assert run.classifier_id == definition.classifier_id
    assert run.embedding_space == corpus.space
    assert run.detection_count == 5
    assert controller.store.count_detections(run.run_id) == 5


def test_stale_weights_and_training_are_blocked(controller, tmp_path):
    configure(controller, tmp_path, stale=True)
    controller.generate(0.0)
    controller.scan_jobs.submit.assert_not_called()
    assert 'train' in controller._scan_blocker().lower()
    controller.active_learning_model.round_running = True
    assert 'Wait' in controller._scan_blocker()


def test_mismatched_corpus_rejected_before_scan(controller, tmp_path):
    _, corpus = configure(controller, tmp_path)
    controller.scan_compatible = lambda _: False
    controller.generate(0.0)
    controller.scan_jobs.submit.assert_not_called()
    assert "required embedding pipeline" in controller._scan_blocker()
    assert controller.store.list_runs() == ()



def test_scan_progress_lifecycle(controller, tmp_path):
    configure(controller, tmp_path)
    controller.generate(0.0)
    controller.view.start_scan_progress.assert_called_once()
    request_id, job = controller.scan_jobs.submit.call_args.args
    progress = DetectionScanProgress(0, 0, 5, 2)
    controller._scan_progress(request_id - 1, progress)
    controller.view.update_scan_progress.assert_not_called()
    controller._scan_progress(request_id, progress)
    controller.view.update_scan_progress.assert_called_once_with(progress)
    run = job()
    controller._scan_ready(request_id, run)
    controller.view.finish_scan_progress.assert_called_once()
    controller._scan_progress(request_id, progress)
    assert controller.view.update_scan_progress.call_count == 1


def test_scan_progress_hides_on_failure_and_ignores_cancelled_updates(controller, tmp_path):
    configure(controller, tmp_path)
    controller.generate(0.0)
    request_id, _ = controller.scan_jobs.submit.call_args.args
    controller.cancel_scan()
    controller._scan_progress(request_id, DetectionScanProgress(0, 0, 5, 2))
    controller.view.update_scan_progress.assert_not_called()
    controller._scan_failed(request_id, 'DetectionScanCancelled: cancelled')
    controller.view.finish_scan_progress.assert_called_once()
    assert not controller.model.scanning


@pytest.mark.parametrize('scope, expected', [
    ('all', {0, 1, 2, 3, 4}), ('train', {0, 1, 4}), ('test', {2, 3}),
    (0, {4}), (1, {0, 1}), (2, {2, 3}),
])
def test_scan_partitions_created_after_caching(controller, tmp_path, scope, expected):
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    _, corpus = configure(controller, tmp_path)
    ctx = SimpleNamespace(space=corpus.space, grid=CanonicalChunkGrid(5), packets={
        'recording': SimpleNamespace(duration=25, audio_content_id='audio', audio_paths=['/a.wav'])})
    catalog = PartitionCatalog().create(ctx, 'Block', start=0, end=10, usage='Train')
    catalog = catalog.create(ctx, 'Lion', start=10, end=20).with_training('chosen', [1])
    controller.recording_context = ctx
    controller.active_learning_model.partitions = catalog
    title = dict(catalog.scan_choices())[scope]
    controller.view.scan_scope = SimpleNamespace(currentData=lambda: scope, currentText=lambda: title)
    controller.generate(0.0)
    _, job = controller.scan_jobs.submit.call_args.args
    run = job()
    store = DetectionStore(tmp_path / 'detections.sqlite3')
    assert store.get_run(run.run_id).scope == title
    assert {d.ref.chunk_index for d in store.iter_detections(run.run_id)} == expected

"""Project workspace and pipeline ownership smoke tests."""
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QWidget

from src.MainWindow import MainWindow
from src.PipelineController import PipelineController
from src.PipelineDefinitions import get_pipeline_definitions
from src.PipelineFactory import PipelineFactory
from src.PipelineRunModel import PipelineRunModel, PipelineRunStatus
from src.PipelineRunner import PipelineRunner
from src.PreparationProgress import PreparationProgress


def _pipeline():
    definitions = get_pipeline_definitions()
    return PipelineController(
        model=PipelineRunModel(available_pipelines=tuple(d.name for d in definitions)),
        runner=PipelineRunner(), pipeline_factory=PipelineFactory(),
        builtin_pipeline_definitions=definitions, user_pipeline_definitions=(),
    )


def test_project_configuration_is_in_memory_and_uses_builtin_stages(qapp, tmp_path):
    controller = _pipeline()
    try:
        name = controller.configure_guided_pipeline(str(tmp_path), "assets/perch_v2.onnx")
        definition = controller.pipeline_definitions[name]
        template = get_pipeline_definitions()[0]
        assert tuple(stage.stage_type for stage in definition.stages) == tuple(
            stage.stage_type for stage in template.stages
        )
        assert definition.stages[0].parameters["rootpath"] == str(tmp_path)
        assert controller.model.selected_pipeline == name
        assert controller.user_pipeline_snapshot() == (definition,)
        controller.configure_guided_pipeline(str(tmp_path / "changed"), "second.onnx")
        snapshot = controller.user_pipeline_snapshot()
        assert len(snapshot) == 1
        assert snapshot[0].stages[0].parameters["rootpath"] == str(tmp_path / "changed")
        # The earlier accepted snapshot must not be modified.
        assert definition.stages[0].parameters["rootpath"] == str(tmp_path)
    finally:
        controller.shutdown()


def test_single_workspace_ownership(qapp):
    class WorkspaceStub(QWidget):
        def __init__(self):
            super().__init__()
            self.active = False

        def set_active(self, active):
            self.active = active

    window = MainWindow()
    first, second = WorkspaceStub(), WorkspaceStub()
    try:
        assert window.centralWidget() is window.welcome_page
        assert not window.save_project_action.isEnabled()
        assert not hasattr(window, "advanced_mode_action")
        window.install_project_view(first)
        assert window.centralWidget() is first and first.active
        assert window.save_project_action.isEnabled()
        with pytest.raises(RuntimeError, match="already installed"):
            window.install_project_view(second)
        assert window.clear_project_views() == (first,)
        assert not first.active
        assert window.centralWidget() is window.welcome_page
        assert not window.pipeline_editor_action.isEnabled()
        window.install_project_view(second)
        assert window.centralWidget() is second and second.active
        window.clear_project_views()
    finally:
        window.close()
        first.deleteLater()
        second.deleteLater()


@pytest.fixture
def session(qapp, tmp_path, monkeypatch):
    """Construct the real project widgets using empty project-owned stores."""
    pytest.importorskip("pyqtgraph")
    pytest.importorskip("onnxruntime")
    from src.ProjectSession import ProjectSession
    from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
    from src.DetectionStore import DetectionStore

    # Keep Qt settings and the global catalogue away from user directories.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    window = MainWindow()
    project = ProjectSession(window)
    store = ActiveLearningClassifierStore(tmp_path / "classifiers.sqlite3")
    detections = DetectionStore(tmp_path / "detections.sqlite3")
    try:
        project.open((None, store, store.load(), detections, (), {}, frozenset()))
        yield project
    finally:
        project.shutdown()
        deadline = time.monotonic() + 10
        while not project.drained and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert project.drained, "Project workers did not stop"
        project.dispose()
        window.close()
        qapp.processEvents()


def test_navigation_and_live_session_sharing(session, monkeypatch):
    workspace = session.workspace
    assert workspace.pages.count() == 4
    assert workspace.active_learning is session.learning
    assert workspace.detections is session.detections
    assert session.review.view is session.review_view
    # Navigation after preparation should not replace the recording context.
    monkeypatch.setattr(workspace, "_setup_committed", lambda: True)
    monkeypatch.setattr(workspace, "_coverage_now", lambda: SimpleNamespace(chunks=1))
    monkeypatch.setattr(workspace, "refresh", lambda: None)
    for page in (3, 1, 2, 0):
        workspace.go_to(page)
        assert workspace.pages.currentIndex() == page


def test_preparation_progress_reports_current_operation(session, monkeypatch):
    from src.EmbeddingWorkPlanner import Coverage
    workspace, pipeline = session.workspace, session.pipeline
    # A committed setup always has a completed inventory check.
    from src.RecordingSetup import SetupCheck
    workspace._setup_result = SetupCheck('root', 'model', True, 1, 0, True)
    # Render deterministic progress, without scheduling inventory I/O.
    monkeypatch.setattr(workspace, "_setup_committed", lambda: True)
    monkeypatch.setattr(workspace, "_request_coverage", lambda *a, **kw: None)
    monkeypatch.setattr(workspace, "_coverage_now", lambda: Coverage(100, 25, 5, 3))
    workspace._coverage_pending = True
    workspace._coverage_progress = PreparationProgress("Checking fingerprints", 25, 100)
    workspace.refresh()
    assert workspace.embedding_progress.maximum() == 1000
    assert workspace.embedding_progress.value() == 250
    assert "Checking fingerprints" in workspace.embedding_status.text()
    workspace._coverage_pending = False
    workspace.refresh()
    assert workspace.embedding_progress.value() == 250
    assert workspace.embedding_total.text() == f"{100 / 3600:.2f} h"


@pytest.mark.parametrize("action", ["next", "preview", "partitions"])
def test_inspector_refresh_defers_coverage_until_requested(session, tmp_path, monkeypatch, action):
    from unittest.mock import Mock
    from src.AudioPacket import AudioPacket
    from src.RecordingInspection import inspect_packets
    from src.RecordingSetup import SetupCheck

    workspace = session.workspace
    model = tmp_path / "model.onnx"
    model.write_bytes(b"test")
    session.pipeline.configure_guided_pipeline(str(tmp_path), str(model))
    workspace._load_configuration()
    workspace._setup_timer.stop()
    workspace._setup_pending = False
    # Exercise the UI state machine without starting real I/O workers.
    monkeypatch.setattr(workspace, "_start_coverage_worker", lambda: None)
    request = Mock(wraps=workspace._request_coverage)
    monkeypatch.setattr(workspace, "_request_coverage", request)
    packet = AudioPacket(recording_id="event", audio_paths=[str(tmp_path / "one.wav")], duration=10)
    result = SetupCheck(str(tmp_path), str(model), True, 1, 0, True,
                        packets=(packet,), inspection=inspect_packets([packet]))
    workspace._setup_result = result
    workspace._coverage_definition = session.pipeline.pipeline_definitions[PipelineController.GUIDED_PIPELINE_NAME].copy()
    workspace._refresh_setup()
    workspace._setup_timer.stop()
    workspace._setup_pending = False
    workspace._finish_setup_check(workspace._setup_generation, result)
    workspace.refresh()
    workspace.refresh()
    request.assert_not_called()
    assert workspace.recording_context is None
    assert workspace._inventory_packets == (packet,)
    assert not workspace._coverage_pending
    assert workspace.recording_inspector.model.snapshot.recordings[0].preview_id is None
    if action == "next":
        workspace.go_to(1)
    elif action == "preview":
        workspace.recording_inspector.tree.setCurrentIndex(workspace.recording_inspector.model.index(0, 0))
        assert workspace.recording_inspector.listen.isEnabled()
        workspace.recording_inspector.listen.click()
        assert workspace._after_coverage is not None
    else:
        assert [workspace.recording_tabs.tabText(i) for i in range(workspace.recording_tabs.count())] == [
            'Recording inventory', 'Partitions']
        assert not hasattr(workspace, 'partitions_button')
        workspace.recording_inspector.tree.setCurrentIndex(workspace.recording_inspector.model.index(0, 0))
        workspace.recording_tabs.setCurrentIndex(1)
        assert workspace.partition_status.text() == 'Checking recording identities…'
        assert workspace._partition_panel is None
    request.assert_called_once()
    assert workspace._coverage_pending
    assert not workspace._refresh_inventory_requested
    assert not workspace._defer_coverage
    if action == "partitions":
        from dataclasses import replace
        from src.CanonicalChunkGrid import CanonicalChunkGrid
        from src.EmbeddingCorpus import EmbeddingSpaceKey
        from src.EmbeddingWorkPlanner import Coverage
        from src.RecordingContext import RecordingContext

        identified = replace(packet, recording_id="identified", recording_event_id="event",
                             audio_content_id="content")
        context = RecordingContext(EmbeddingSpaceKey("pipeline", "model"), [identified],
                                   CanonicalChunkGrid(5), is_caracal=True)
        workspace._coverage_finished(workspace._coverage_generation,
            (Coverage(10, 0, 0, 1), context, inspect_packets([identified], identified=True)))
        panel = workspace._partition_panel
        assert panel is not None and not panel.isWindow()
        assert panel.selected == frozenset({"identified"})
        workspace.refresh()
        assert workspace._partition_panel is panel
        workspace.recording_tabs.setCurrentIndex(0)
        workspace.recording_tabs.setCurrentIndex(1)
        assert workspace._partition_panel.context is context
        request.assert_called_once()
        workspace._refresh_setup()
        workspace._setup_timer.stop()
        assert workspace.recording_tabs.currentIndex() == 0
        assert workspace._partition_panel is None
        assert workspace._defer_coverage
        request.assert_called_once()


def test_partition_controls_in_project_pages(qapp, monkeypatch):
    from src.ProjectSession import ProjectSession
    window = MainWindow()
    session = ProjectSession(window)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(session.save_jobs, 'submit', lambda _, job: session.open(job()))
            session.prepare_open()
        window.show()
        pages = session.workspace.pages
        # Inspect the pages directly without requiring a computed project.
        pages.setCurrentIndex(2)
        qapp.processEvents()
        assert session.workspace.data_button.isVisible()
        assert session.workspace.data_button.parent() is session.workspace.classifier_settings_button.parent()
        assert not any("Reference partition" in action.text() for action in session.workspace.classifier_settings_button.menu().actions())
        assert not session.workspace.data_button.isEnabled()
        pages.setCurrentIndex(3)
        qapp.processEvents()
        assert session.detections_view.scan_scope.isVisible()
    finally:
        session.shutdown()
        if session.drained:
            session.dispose()
        window.close()


def test_embeddings_page_selects_named_partition(qapp, monkeypatch):
    from src.ProjectSession import ProjectSession
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    from src.EmbeddingCorpus import EmbeddingSpaceKey, EmbeddingRef
    from src.Partitions import PartitionCatalog
    from unittest.mock import Mock

    window = MainWindow()
    session = ProjectSession(window)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(session.save_jobs, 'submit', lambda _, job: session.open(job()))
            session.prepare_open()
        window.show()
        workspace = session.workspace
        workspace.pages.setCurrentIndex(1)
        qapp.processEvents()
        ctx = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5),
                              packets={'a': SimpleNamespace(audio_content_id='audio', duration=25)})
        workspace.active_learning.model.partitions = PartitionCatalog().create(ctx, 'Lion', start=5, end=10)
        workspace._refresh_embedding_scope(False)
        combo = workspace.embedding_scope
        assert combo.isVisible() and combo.currentData() == 'all'
        combo.setCurrentIndex(combo.findData(1))
        assert 'Lion' in combo.currentText()
        monkeypatch.setattr(workspace, '_setup_committed', lambda: True)
        monkeypatch.setattr(workspace, 'refresh', Mock())
        monkeypatch.setattr(workspace.pipeline, 'select_pipeline', Mock())
        monkeypatch.setattr(workspace.pipeline, 'start', Mock())
        workspace._start_embeddings()
        selection = workspace.pipeline.start.call_args.kwargs['selection_factory'](ctx)
        assert EmbeddingRef('a', 1) in selection and EmbeddingRef('a', 0) not in selection
    finally:
        session.shutdown()
        if session.drained:
            session.dispose()
        window.close()


def test_select_saved_training_run(session, qapp, monkeypatch):
    from dataclasses import replace
    from PySide6.QtWidgets import QMessageBox
    from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
    from src.LearningMetrics import LearningRound
    torch = pytest.importorskip("torch")

    store = session.classifier_store
    item = ActiveLearningClassifierDefinition.create("Lion")
    cid = item.classifier_id
    for number in range(4):
        if number:
            row = LearningRound(str(number), 1, 1, 0, 0 if number == 2 else 5)
            item = replace(item, learning_history=item.learning_history + (row,))
        if number == 2:  # Find creates a history entry without new weights.
            store.save((item,))
            continue
        state = {"embedding_dimension": 2, "model_state": {
            "network.weight": torch.ones(1, 2), "network.bias": torch.tensor([float(number)])}}
        store.commit_model((item,), cid, state)
    session.learning.model.add_classifier(item)
    workspace = session.workspace
    workspace._restore_step = None
    workspace._setup_timer.stop()
    workspace.pages.setCurrentIndex(2)
    workspace.refresh()
    dashboard = workspace.learning_dashboard
    dashboard.tabs.setCurrentWidget(dashboard.runs)
    graph = dashboard.runs.scroll.widget()
    assert "Run 3" in dashboard.title()
    assert graph.group.button(2) is None  # Find uses Run 1's weights.
    assert graph.parents == {1: 0, 3: 1}
    assert not dashboard.runs.use.isEnabled()
    graph.group.button(1).click()
    assert dashboard.runs.use.isEnabled()
    prompts = []
    answers = iter((QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Yes))

    def confirm(parent, title, message, *args):
        prompts.append(message)
        return next(answers)

    monkeypatch.setattr(QMessageBox, "question", confirm)
    dashboard.runs.use.click()
    assert 'new branch' in prompts[0] and 'Run 1' in prompts[0]
    assert store.cached_model_revision(cid) == dict(store.training_runs(item))[3]
    assert dashboard.history.rowCount() == 3
    dashboard.runs.use.click()
    deadline = time.monotonic() + 5
    while "Run 1" not in workspace.learning_dashboard.title() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    qapp.processEvents()
    assert store.cached_model_revision(cid) == dict(store.training_runs(item))[1]
    assert dashboard.history.rowCount() == 1
    assert not dashboard.runs.use.isEnabled()
    assert "Run 1" in workspace.learning_dashboard.title()
    assert session.learning.model.learner is None
    reopened = type(store)(store.path)
    saved, = reopened.load()
    assert saved.learning_history == item.learning_history
    assert saved.run_path == (1,)
    assert reopened.load_model_state(cid)["model_state"]["network.bias"].item() == 1
    runs = dict(reopened.training_runs(saved))
    with pytest.raises(ValueError):
        reopened.select_revision(saved, "unknown")
    saved = reopened.select_revision(saved, runs[3])
    assert saved.run_path == (1, 2, 3)
    assert reopened.load_model_state(cid)["model_state"]["network.bias"].item() == 3
    assert len(reopened.revision_ids(cid)) == 3
    saved = reopened.select_revision(saved, runs[0])
    assert saved.run_path == ()
    assert reopened.load_model_state(cid)["model_state"]["network.bias"].item() == 0


def test_learning_actions_fit_laptop_window(session, qapp):
    """Leave room for the Test chart and all five classifier actions."""
    from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
    from src.ResourcePaths import resource_path

    window, workspace = session.window, session.workspace
    # Keep this test's styling local to its window, outside the shared QApplication.
    window.setStyleSheet(resource_path("src/styles/application.qss").read_text(encoding="utf-8"))
    session.learning.model.add_classifier(ActiveLearningClassifierDefinition.create("Lion"))
    workspace._restore_step = None
    workspace._setup_timer.stop()
    workspace.pages.setCurrentIndex(2)
    workspace.refresh()
    workspace.learning_dashboard.tabs.setCurrentWidget(workspace.learning_dashboard.test_page)
    window.resize(1228, 650)
    window.show()
    qapp.processEvents()

    buttons = (workspace.new_classifier_button, workspace.resume_classifier_button,
               workspace.publish_classifier_button, workspace.data_button,
               workspace.classifier_settings_button)
    assert window.width() <= 1228 and window.height() <= 650
    assert len({button.y() for button in buttons}) == 1
    assert all(button.isVisible() and button.text() and not button.icon().isNull()
               for button in buttons)
    assert workspace.learning_dashboard.recall_plot.isVisible()


@pytest.fixture
def scored_project(session, qapp, monkeypatch):
    from unittest.mock import Mock
    import numpy as np
    from src.ActiveLearner import ActiveLearner, ActiveLearningParameters, BinaryLabel
    from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
    from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
    from src.QuickReviewAudio import ReviewChunk
    from src.SpectrogramData import calculate_spectrogram
    pytest.importorskip('torch')
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    from src.EmbeddingCorpus import EmbeddingBatch, EmbeddingCorpus, EmbeddingRef, EmbeddingSpaceKey
    from src.LearningMetrics import ProbeRefs

    space = EmbeddingSpaceKey('pipeline', 'model')
    refs = tuple(EmbeddingRef('a', n) for n in range(115))
    packet = SimpleNamespace(display_name='AB05', duration=575, misc_metadata={}, lat=None, lon=None, capture_start_time=None,
                            audio_content_id='audio', audio_paths=['/a.wav'])
    ctx = SimpleNamespace(space=space, packets={'a': packet}, grid=CanonicalChunkGrid(5))
    spectrogram = calculate_spectrogram(np.zeros(8000), 8000)
    ctx.load_chunk = lambda ref: ReviewChunk(ref, SimpleNamespace(sample_rate=8000),
                                            spectrogram, 0, 1, bytes(16000), False, None)
    session.review.set_recording_context(ctx)
    name = PipelineController.GUIDED_PIPELINE_NAME
    settings = ActiveLearningParameters(review_queue_size=3)
    item = ActiveLearningClassifierDefinition('id', 'Lion', pipeline_name=name, embedding_space=space,
        classifier_parameters=BinaryClassifierParameters(epochs=1),
        active_learning_parameters=settings, learning_probes=ProbeRefs(refs[1:3]))
    item = item.with_label(refs[0], BinaryLabel.POSITIVE)
    session.classifier_store.save((item,))
    controller, w = session.learning, session.workspace
    model = controller.model
    model.add_classifier(item)
    model.partitions = model.partitions.create(ctx, 'Test', start=15, end=25)
    controller.recording_context = w.recording_context = ctx
    w.detections.metadata.set_context(ctx)

    def load(space, refs):
        return EmbeddingBatch(refs, np.array([[.1 if ref.chunk_index < 10 else .7] for ref in refs]).reshape(-1, 1))

    batches = Mock(return_value=(load(space, refs),))
    source = SimpleNamespace(load_refs=load, iter_batches=batches, iter_refs=lambda space: iter(refs))
    corpus = EmbeddingCorpus(space=space, source=source)
    classifier = BinaryEmbeddingClassifier(item.classifier_parameters)
    classifier.predict_proba = lambda vectors: vectors[:, 0]
    learner = ActiveLearner(corpus=corpus, classifier=classifier, parameters=settings)
    learner.label_positive(refs[0])
    model.set_prepared_context(embedding_space=space, cache_root='.', corpus=corpus, learner=learner)
    monkeypatch.setattr(controller, 'can_train_here', lambda item: True)
    monkeypatch.setattr(w, 'refresh', Mock())
    monkeypatch.setattr(w, '_setup_committed', lambda: True)
    monkeypatch.setattr(w, '_coverage_now', lambda: SimpleNamespace(chunks=len(refs)))
    monkeypatch.setitem(w.pipeline.pipeline_definitions, name, {})
    w._setup_timer.stop()
    w._restore_step = None
    w.pages.setCurrentIndex(2)
    controls, dashboard = w.learning_controls, w.learning_dashboard
    controls.render(w._learning_action_state()[0], epochs=item.classifier_parameters.epochs)
    controls.next_round_button.click()
    assert w._learning.train
    w._advance_learning()
    deadline = time.monotonic() + 5
    while model.round_running and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    w._advance_learning()
    assert w._learning is None and not model.round_error
    assert len(model.review_queue) == 3
    dashboard.render(model)
    w._sync_confidence()
    session.window.show()
    qapp.processEvents()
    return session, refs, batches


def _wait_for_audio(session, ref, qapp):
    deadline = time.monotonic() + 5
    while session.review_view.loaded_ref != ref and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    assert session.review_view.loaded_ref == ref


def test_browse_confidence_without_changing_review(scored_project, qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from src.ActiveLearner import BinaryLabel

    session, refs, batches = scored_project
    w = session.workspace
    plot = w.learning_dashboard.confidence
    panel = plot.chunks
    assert panel.isVisible() and w.learning_controls.review_button.isEnabled()
    assert not w.learning_controls.review_button.property('primary')
    assert panel.position.text() == '1–100 of 110'
    plot._select(35, 35)
    qapp.processEvents()
    assert panel.table.rowCount() == 100 and panel.position.text() == '1–100 of 105'
    assert w.learning_controls.review_button.isEnabled()
    panel.next.click()
    assert panel.table.rowCount() == 5
    assert panel.table.item(0, 1).text() == 'AB05'
    cell = panel.table.visualItemRect(panel.table.item(0, 1)).center()
    QTest.mouseClick(panel.table.viewport(), Qt.MouseButton.LeftButton, pos=cell)
    QTest.mouseDClick(panel.table.viewport(), Qt.MouseButton.LeftButton, pos=cell)
    _wait_for_audio(session, refs[110], qapp)
    view = session.review_view
    assert view.positive_button.isVisible()
    view.back_button.click()
    _wait_for_audio(session, refs[109], qapp)
    view.skip_button.click()
    _wait_for_audio(session, refs[110], qapp)
    view.negative_button.click()
    _wait_for_audio(session, refs[111], qapp)
    assert session.classifier_store.load()[0].label_for(refs[110]) is BinaryLabel.NEGATIVE
    assert session.learning.model.review_index == 0 and w.pages.currentIndex() == 2
    state = w._learning_action_state()[0]
    assert state.new_examples == state.label_changes == 1
    view.close()
    plot._select(5, 5)
    assert panel.table.rowCount() == 5  # label, probes and Test chunks are excluded
    assert panel.table.item(0, 2).text() == '25.00'
    plot._select(15, 20)
    assert panel.table.rowCount() == 0 and 'No chunks' in panel.status.text()
    assert not w.learning_controls.review_button.isEnabled()
    plot.clear_button.click()
    assert panel.position.text() == '1–100 of 110'
    assert batches.call_count == 1


def test_random_sample_reviews_only_selected_bins_and_preserves_queue(scored_project, qapp):
    from src.ActiveLearner import BinaryLabel
    session, refs, batches = scored_project
    w = session.workspace
    model = session.learning.model
    original = model.review_queue
    plot = w.learning_dashboard.confidence
    plot._select(5, 5)
    plot._select(8, 8, additive=True)
    w.learning_controls.review_button.click()
    view = session.review_view
    rows = session.review._browse.rows
    assert len(rows) == 3 and len({ref for ref, _ in rows}) == 3
    assert all(ref in refs[5:10] for ref, _ in rows)
    _wait_for_audio(session, rows[0][0], qapp)
    view.positive_button.click()
    _wait_for_audio(session, rows[1][0], qapp)
    assert model.selected_classifier.label_for(rows[0][0]) is BinaryLabel.POSITIVE
    assert batches.call_count == 1 and len(model.selected_classifier.learning_history) == 1
    assert model.review_queue == original and model.review_index == 0
    view.close()
    w.learning_controls.review_button.click()
    assert rows[0][0] not in {ref for ref, _ in session.review._browse.rows}
    view.close()
    controls = w.learning_controls
    assert controls.review_status.text() == 'Range selected'
    assert controls.review_button.property('primary')
    plot.clear_button.click()
    assert controls.review_status.text() == 'Random sample'
    assert not controls.review_button.property('primary')
    controls.review_button.click()
    assert len(session.review._browse.rows) == 3
    assert model.review_queue == original


def test_reopen_confidence_without_creating_another_run(scored_project, qapp, monkeypatch):
    session, _, batches = scored_project
    controller = session.learning
    model = controller.model
    name = model.bound_pipeline_name
    w = session.workspace
    plot = w.learning_dashboard.confidence
    panel = plot.chunks
    controller._discard_scores()
    w._confidence_key = None
    monkeypatch.setitem(controller._definitions, name, {})
    monkeypatch.setattr(controller, '_prepare_definition', lambda *_: SimpleNamespace(learner=model.learner))
    plot._select(5, 5)
    w._sync_confidence()
    deadline = time.monotonic() + 5
    while 'Loading' in panel.status.text() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    assert 'Rescored' in panel.status.text()
    assert panel.table.rowCount() == 5 and batches.call_count == 2
    assert len(model.selected_classifier.learning_history) == 1
    w._sync_confidence()
    assert batches.call_count == 2


def test_training_again_uses_current_labels_without_unused_batch_prompt(scored_project, monkeypatch, qapp):
    from PySide6.QtWidgets import QMessageBox
    session, _, _ = scored_project
    w = session.workspace
    controls = w.learning_controls
    plot = w.learning_dashboard.confidence
    plot._select(5, 5)
    model = session.learning.model
    before = model.selected_classifier
    controls.render(w._learning_action_state()[0], epochs=1)
    assert controls.label_status.text() == '0 newly labelled examples'
    monkeypatch.setattr(QMessageBox, 'question', lambda *_: QMessageBox.StandardButton.No)
    controls.next_round_button.click()
    assert w._learning.train and not plot.selected_bins
    w._advance_learning()
    deadline = time.monotonic() + 5
    while model.round_running and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(.005)
    w._advance_learning()
    assert model.selected_classifier.labels == before.labels
    assert model.selected_classifier.training_parents == {1: 0, 2: 1}
    assert w._learning_action_state()[0].label_changes == 0

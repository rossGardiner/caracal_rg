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

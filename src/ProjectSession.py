"""Own one project's stores, widgets, background work and archive snapshots.

The application shell only opens, retires and saves sessions. No worker or
project-local signal is allowed to outlive its owning session's resources.
"""
import base64
from functools import partial
from pathlib import Path
import sys
import tempfile

from PySide6.QtCore import QByteArray, QObject, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import QFileDialog, QMessageBox, QProgressDialog

from src.ApplicationIdentity import APP_NAME
from src.ErrorDialogs import show_error
from src.LatestJobRunner import LatestJobRunner
from src.ProjectFile import ProjectFile
from src.ProjectSaveState import ProjectSaveState
from src.ActiveLearner import ReviewCandidate, ReviewReason
from src.EmbeddingCorpus import EmbeddingRef


class ProjectSession(QObject):
    archive_ready = Signal(object)
    archive_failed = Signal(str)

    def __init__(self, window, project_path=None):
        super().__init__(window)
        self.window = window
        self.project_path = Path(project_path).expanduser().resolve() if project_path is not None else None
        self.directory = tempfile.TemporaryDirectory(prefix="audio-project-")
        self.alive = True
        self.save_number = 0
        self.save_progress = None
        self.pending_after_save = None
        self.pending_save_failure = None
        self.pending_save_state = None
        self._owned_views = []
        self._controllers = []
        self._workers = []
        self._connections = []
        self._constructed = False
        self.save_jobs = LatestJobRunner(name="project-archive", parent=self, exclusive=True)
        self._workers.append(self.save_jobs)
        self.save_jobs.ready.connect(self._archive_ready)
        self.save_jobs.failed.connect(self._archive_failed)

    def own_view(self, view):
        self._owned_views.append(view)
        return view

    def own_controller(self, controller):
        self._controllers.append(controller)
        self._workers.extend(controller.background_jobs)
        return controller

    def connect_external(self, signal, slot):
        signal.connect(slot)
        self._connections.append((signal, slot))

    def prepare_open(self):
        """Validate and extract into isolated storage before replacing the current project."""
        if self.project_path is None:
            raise ValueError("No project archive selected")
        self.save_jobs.submit(0, partial(ProjectFile.open_into, self.project_path, self.directory.name))

    @Slot(int, object)
    def _archive_ready(self, number, result):
        if not self.alive:
            return
        if number == 0:
            self.archive_ready.emit(result)
        else:
            self.project_saved(number, result)

    @Slot(int, str)
    def _archive_failed(self, number, message):
        if not self.alive:
            return
        if number == 0:
            self.archive_failed.emit(message)
        else:
            self.project_failed(number, message)

    def open(self, project_payload=None):
        """Construct the session; the shell retires it even if construction fails."""
        from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
        from src.ActiveLearningController import ActiveLearningController
        from src.ActiveLearningModel import ActiveLearningModel
        from src.QuickReviewController import QuickReviewController
        from src.QuickReviewView import QuickReviewView
        from src.DetectionStore import DetectionStore
        from src.DetectionsModel import DetectionsModel
        from src.DetectionsView import DetectionsView
        from src.DetectionsController import DetectionsController
        from src.PipelineController import PipelineController
        from src.PipelineDefinitions import get_pipeline_definitions
        from src.PipelineDefinitionStore import PipelineDefinitionStore
        from src.PipelineFactory import PipelineFactory
        from src.PipelineRunner import PipelineRunner
        from src.PipelineRunModel import PipelineRunModel
        from src.TerminalView import TerminalView

        if self.project_path is not None and project_payload is None:
            raise ValueError("Project archive must be prepared before opening")

        self.snapshot = project_payload["session"] if project_payload is not None else {}

        self.terminal_view = self.own_view(TerminalView())
        self.terminal_view.setWindowTitle("Application log")
        self.terminal_view.resize(850, 450)
        self.terminal_view.setWindowFlag(Qt.WindowType.Dialog, True)
        self.terminal_view.start_capture()

        builtin_pipeline_definitions = get_pipeline_definitions()
        pipeline_factory = PipelineFactory()
        definition_store = PipelineDefinitionStore(
            Path(self.directory.name) / "pipelines.json"
        )
        saved_pipeline_definitions = definition_store.load()
        builtin_names = {definition.name for definition in builtin_pipeline_definitions}
        for definition in saved_pipeline_definitions:
            if definition.name in builtin_names:
                raise ValueError(f"Project pipeline {definition.name!r} conflicts with a built-in pipeline")
            pipeline_factory.validate_definition(definition)
        user_pipeline_definitions = tuple(saved_pipeline_definitions)
        pipeline_definitions = (
            tuple(builtin_pipeline_definitions)
            + user_pipeline_definitions
        )
        self.classifier_store = ActiveLearningClassifierStore(
            Path(self.directory.name) / "classifiers.json"
        )
        classifier_definitions = self.classifier_store.load()

        pipeline_run_model = PipelineRunModel(
            available_pipelines=tuple(
                definition.name
                for definition in pipeline_definitions
            ),
        )
        self.pipeline_runner = PipelineRunner(parent=self)
        self._workers.append(self.pipeline_runner)
        self.pipeline = PipelineController(
            model=pipeline_run_model,
            runner=self.pipeline_runner,
            pipeline_factory=pipeline_factory,
            builtin_pipeline_definitions=builtin_pipeline_definitions,
            user_pipeline_definitions=user_pipeline_definitions,
            definition_store=definition_store, parent=self,
        )
        self._controllers.append(self.pipeline)

        self.learning_model = ActiveLearningModel(
            available_pipelines=tuple(
                definition.name
                for definition in self.pipeline.pipeline_definition_snapshot()
            ),
            classifier_definitions=classifier_definitions,
        )
        self.learning = ActiveLearningController(
            model=self.learning_model,
            dialog_parent=self.window,
            pipeline_factory=pipeline_factory,
            pipeline_definitions=self.pipeline.pipeline_definition_snapshot(),
            classifier_store=self.classifier_store,
            parent=self,
        )
        self.own_controller(self.learning)
        self.pipeline.pipeline_definitions_changed.connect(
            self.learning.set_pipeline_definitions
        )

        self.detections_model = DetectionsModel()
        self.detections_view = self.own_view(DetectionsView())
        self.detections_store = DetectionStore(
            Path(self.directory.name) / ProjectFile.DETECTIONS
        )
        self.detections = DetectionsController(
            model=self.detections_model,
            view=self.detections_view,
            store=self.detections_store,
            active_learning_model=self.learning_model,
            classifier_store=self.classifier_store,
            parent=self.detections_view,
            grouping_preference=self.snapshot.get("grouping_enabled", True),
            grouping_gap=self.snapshot.get("grouping_gap_s"),
            scan_corpus_job=self.learning.scan_corpus_job,
        )
        self.own_controller(self.detections)
        self.connect_external(self.learning.workspace_state_changed,
                              self.detections.refresh_from_active_learning)

        # Review and detection audio share a recording inventory snapshot.
        self.review_view = self.own_view(QuickReviewView(parent=self.window))
        self.review = QuickReviewController(
            view=self.review_view,
            active_learning_controller=self.learning,
            parent=self.review_view,
        )
        self.own_controller(self.review)
        from src.ProjectWorkspace import ProjectWorkspace
        self.workspace = ProjectWorkspace(
            pipeline=self.pipeline,
            active_learning=self.learning,
            detections=self.detections,
            detections_view=self.detections_view,
            quick_review=self.review.show,
            review_view=self.review_view,
            preview_audio=self.review.show_training_example,
            parent=self.window,
        )

        self.own_view(self.workspace)
        self._workers.append(self.workspace)
        self.learning.setParent(self.workspace)
        self.pipeline.setParent(self.workspace)

        self.terminal_view.setParent(self.workspace, Qt.WindowType.Dialog)
        self.connect_external(self.window.log_action.triggered, self.show_log)
        self.connect_external(self.window.pipeline_editor_action.triggered, self.open_pipeline_editor)
        self.connect_external(self.workspace.recording_context_changed, self.apply_recording_context)
        self.detections.open_detection_requested.connect(self.open_detection)
        self.detections.label_detection_requested.connect(self.label_detection)
        self.detections.label_detections_requested.connect(self.label_detections)
        self.saved_state = self.capture_save_state()
        self.window.install_project_view(self.workspace)
        self._constructed = True
        self.window.setWindowTitle(f"{self.project_path.stem if self.project_path else 'Untitled Project'} — {APP_NAME}")
        if project_payload is not None:
            QTimer.singleShot(0, self.restore_safely)

    def show_log(self):
        if not self.alive:
            return
        self.terminal_view.show()
        self.terminal_view.raise_()

    def apply_recording_context(self, context):
        if not self.alive:
            return
        self.review.set_recording_context(context)
        self.detections.set_recording_context(context)

    def open_detection(self, space, ref, reveal):
        if not self.alive:
            return
        if reveal:
            self.review.show_detection(space, ref)

    def label_detection(self, classifier_id, ref, embedding_space, label):
        if not self.alive:
            return
        _success, message = self.learning.apply_detection_label(
            classifier_id, ref, embedding_space, label,
        )
        # Active Learning emits workspace_state_changed after a successful
        # save, so the Detections human-label column is refreshed immediately.
        self.detections_view.show_status(message)

    def label_detections(self, classifier_id, refs, embedding_space, label):
        if not self.alive:
            return
        _success, message = self.learning.apply_detection_labels(
            classifier_id, refs, embedding_space, label,
        )
        self.detections_view.show_status(message)

    def collect_snapshot(self):
        active = self.learning_model
        detections = self.detections_model
        return {
            "guided_step": self.workspace.pages.currentIndex(),
            "classifier_selected": active.selected_classifier_id,
            "classifier_pipeline": active.selected_pipeline_name,
            "classifier_prepared": active.is_ready,
            "review_queue": [
                {"recording_id": item.ref.recording_id,
                 "chunk_index": item.ref.chunk_index,
                 "probability": item.probability,
                 "reason": item.reason.value}
                for item in active.review_queue
            ],
            "review_index": active.review_index,
            "review_skipped_refs": [
                {"recording_id": item.recording_id, "chunk_index": item.chunk_index}
                for item in sorted(active.review_skipped_refs)
            ],
            "detections": {
                "classifier_id": detections.classifier_id,
                "run_id": detections.run.run_id if detections.run is not None else None,
                "min_score": detections.min_score,
                "recording_id": detections.recording_id,
                "sort_by": detections.sort_by,
                "descending": detections.descending,
                "page": detections.page,
                "selected_refs": [
                    {"recording_id": item.recording_id, "chunk_index": item.chunk_index}
                    for item in sorted(detections.selected_refs)
                ],
            },
            "grouping_enabled": self.detections.grouping_preferred,
            "grouping_gap_s": self.detections_model.grouping_gap_s,
            "window_geometry": base64.b64encode(bytes(self.window.saveGeometry())).decode("ascii"),
        }

    def open_pipeline_editor(self):
        if not self.alive:
            return
        if self.busy():
            QMessageBox.information(self.window, "Pipeline editor", "Finish the current operation first.")
            return
        if not self.workspace.commit_setup():
            return
        self.pipeline.open_editor(self.window)
        self.workspace.refresh()

    def user_pipelines(self):
        return self.pipeline.user_pipeline_snapshot()

    def capture_save_state(self, pipelines=None, classifiers=None):
        return ProjectSaveState.capture(
            pipelines=self.user_pipelines() if pipelines is None else pipelines,
            classifiers=(self.learning_model.classifier_definitions
                         if classifiers is None else classifiers),
            classifier_store=self.classifier_store,
            detection_store=self.detections_store,
            review_edits=self.learning_model.review_edit_revision,
        )

    def needs_save(self):
        try:
            return (self.workspace.has_pending_setup()
                    or self.capture_save_state() != self.saved_state)
        except Exception as exc:
            # Never silently discard work if the checker itself fails.
            print(f"Could not check project changes: {exc}", file=sys.stderr)
            return True

    def save(self, *, save_as=False):
        if not self.alive or self.save_progress is not None:
            return False
        if self.busy():
            QMessageBox.warning(self.window, "Project busy",
                "Finish the current preparation, scan, training, export or benchmark before saving.")
            return False
        destination = self.project_path
        # Save projects using the current extension.
        if destination is not None and destination.suffix.lower() != ProjectFile.EXTENSION:
            save_as = True
        if save_as or destination is None:
            suggestion = (destination.with_suffix(ProjectFile.EXTENSION)
                          if destination is not None else
                          Path.home() / f"Untitled Project{ProjectFile.EXTENSION}")
            filename, _ = QFileDialog.getSaveFileName(
                self.window, "Save Project", str(suggestion), ProjectFile.SAVE_FILTER)
            if not filename:
                return False
            destination = Path(filename)
            if destination.suffix.lower() != ProjectFile.EXTENSION:
                destination = Path(str(destination) + ProjectFile.EXTENSION)
        try:
            # Snapshot all mutable UI state on the Qt thread. The worker must
            # never read a live Qt widget or controller.
            if not self.workspace.commit_setup():
                return False
            snapshot = self.collect_snapshot()
            pipelines = self.user_pipelines()
            classifiers = tuple(self.learning_model.classifier_definitions)
            self.pending_save_state = self.capture_save_state(pipelines, classifiers)
        except Exception as exc:
            show_error(self.window, "Save failed", str(exc))
            return False
        self.save_number += 1
        number = self.save_number
        self.save_progress = QProgressDialog("Saving project…", "", 0, 0, self.window)
        self.save_progress.setCancelButton(None)
        self.save_progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.save_progress.setMinimumDuration(0)
        self.save_progress.show()
        self.window.save_project_action.setEnabled(False)
        self.window.save_as_project_action.setEnabled(False)
        self.window.open_project_action.setEnabled(False)
        self.window.new_project_action.setEnabled(False)
        self.window.close_project_action.setEnabled(False)
        self.save_jobs.submit(number, partial(
            ProjectFile.save, destination, pipelines=pipelines,
            classifiers=classifiers, classifier_store=self.classifier_store,
            detection_store=self.detections_store, session=snapshot,
        ))
        return True

    def finish_save(self):
        if self.save_progress is not None:
            self.save_progress.close()
            self.save_progress.deleteLater()
            self.save_progress = None
        self.window.save_project_action.setEnabled(True)
        self.window.save_as_project_action.setEnabled(True)
        self.window.open_project_action.setEnabled(True)
        self.window.new_project_action.setEnabled(True)
        self.window.close_project_action.setEnabled(True)

    def project_saved(self, number, path):
        if not self.alive or number != self.save_number:
            return
        # Advance only on successful archive creation; use the snapshot
        # submitted for saving, not possibly newer live state.
        self.saved_state = self.pending_save_state
        self.pending_save_state = None
        self.finish_save()
        self.project_path = Path(path)
        self.window.setWindowTitle(f"{self.project_path.stem} — {APP_NAME}")
        self.window.statusBar().showMessage(f"Saved {self.project_path.name}", 5000)
        if self.pending_after_save is not None:
            callback = self.pending_after_save
            self.pending_after_save = None
            self.pending_save_failure = None
            QTimer.singleShot(0, lambda: callback() if self.alive else None)

    def project_failed(self, number, message):
        if not self.alive or number != self.save_number:
            return
        self.pending_save_state = None
        self.pending_after_save = None
        failure, self.pending_save_failure = self.pending_save_failure, None
        self.finish_save()
        if failure is not None:
            failure()
        show_error(self.window, "Save failed", message)

    def restore_safely(self):
        if not self.alive:
            return
        try:
            self.restore()
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            show_error(self.window, "Could not restore workspace state", str(exc))

    def restore(self):
        if not self.alive:
            return
        saved_step = self.snapshot.get("guided_step", 0)
        if type(saved_step) is int and 0 <= saved_step < self.workspace.pages.count():
            self.workspace.restore_step(saved_step)
        # GUI settings and selected objects are restored by IDs, never by
        # display indices that might have changed between versions.
        if self.pipeline.GUIDED_PIPELINE_NAME in self.pipeline.pipeline_definitions:
            self.pipeline.select_pipeline(self.pipeline.GUIDED_PIPELINE_NAME)
        chosen_classifier = self.snapshot.get("classifier_selected")
        if any(item.classifier_id == chosen_classifier for item in self.learning_model.classifier_definitions):
            self.learning.select_classifier(chosen_classifier)
            chosen_training_pipeline = self.snapshot.get("classifier_pipeline")
            if not self.learning_model.pipeline_locked and chosen_training_pipeline in self.learning_model.available_pipelines:
                self.learning.select_pipeline(chosen_training_pipeline)

        detection_state = self.snapshot.get("detections", {})
        if isinstance(detection_state, dict):
            cls_id = detection_state.get("classifier_id")
            if any(item.classifier_id == cls_id for item in self.learning_model.classifier_definitions):
                self.detections.select_classifier(cls_id)
                run_id = detection_state.get("run_id")
                if run_id and self.detections_store.get_run(run_id) is not None:
                    self.detections.select_run(run_id)
                if self.detections_model.run is not None:
                    threshold = detection_state.get("min_score")
                    if threshold is not None:
                        recording = detection_state.get("recording_id") or ""
                        self.detections_view.min_score.setValue(float(threshold))
                        self.detections_view.recording_filter.setText(recording)
                        self.detections.apply_filters(float(threshold), recording)
                    sort_by = detection_state.get("sort_by")
                    if sort_by in self.detections_view.table_model.FIELDS:
                        self.detections.set_sort(sort_by, bool(detection_state.get("descending", True)))
                    refs = {
                        EmbeddingRef(item["recording_id"], item["chunk_index"])
                        for item in detection_state.get("selected_refs", [])
                    }
                    page = max(0, int(detection_state.get("page", 0)))
                    self.detections.restore_selection(refs, page)

        encoded = self.snapshot.get("window_geometry")
        if isinstance(encoded, str) and len(encoded) < 200000:
            try:
                self.window.restoreGeometry(QByteArray.fromBase64(encoded.encode("ascii")))
            except (ValueError, TypeError):
                pass

        # Only restore the review queue after its matching embedding space
        # has been prepared. Cached vectors and media stay external.
        review_state = self.snapshot.get("review_queue", [])
        review_pending = bool(review_state) and bool(self.snapshot.get("classifier_prepared"))

        def restore_review():
            nonlocal review_pending
            if not self.alive or not review_pending:
                return
            if (self.learning_model.selected_classifier_id != self.snapshot.get("classifier_selected")
                    or self.learning_model.selected_pipeline_name != self.snapshot.get("classifier_pipeline")):
                review_pending = False
                return
            if not self.learning_model.is_ready:
                return
            review_pending = False
            try:
                queue = tuple(
                    ReviewCandidate(
                        ref=EmbeddingRef(item["recording_id"], item["chunk_index"]),
                        probability=item["probability"],
                        reason=ReviewReason(item["reason"]),
                    ) for item in review_state
                )
                self.learning_model.review_queue = queue
                self.learning_model.review_index = min(
                    max(0, int(self.snapshot.get("review_index", 0))), max(0, len(queue) - 1)
                )
                self.learning_model.review_skipped_refs = {
                    EmbeddingRef(item["recording_id"], item["chunk_index"])
                    for item in self.snapshot.get("review_skipped_refs", [])
                }
                self.learning.refresh_view()
            except (ValueError, KeyError, TypeError) as exc:
                print(f"Could not restore review queue: {exc}", file=sys.stderr)

        self.connect_external(self.learning.workspace_state_changed, restore_review)
        if (self.snapshot.get("classifier_prepared") and self.learning_model.selected_pipeline_name
                and self.learning_model.selected_classifier_id == chosen_classifier):
            self.learning.prepare_selected_pipeline()

    def after_save(self, callback, *, on_failure=None):
        self.pending_after_save = callback
        self.pending_save_failure = on_failure

    def busy(self):
        return self.save_progress is not None or self.workspace.is_busy

    def path(self):
        return self.project_path

    def shutdown(self):
        """Invalidate queued callbacks, cancel what can be cancelled, then detach."""
        if not self.alive:
            return
        self.alive = False
        self.pending_after_save = None
        self.pending_save_failure = None
        if self.save_progress is not None:
            self.save_progress.close()
            self.save_progress.deleteLater()
            self.save_progress = None
        for signal, slot in self._connections:
            signal.disconnect(slot)
        self._connections.clear()
        workspace = getattr(self, 'workspace', None)
        if workspace is not None:
            workspace.set_active(False)
        for controller in reversed(self._controllers):
            controller.shutdown()
        self.save_jobs.shutdown()
        # Normal shutdown uses explicit ownership. Only a constructor failure
        # needs a fallback for runners created before registration.
        if not self._constructed:
            for owner in (self, *self._owned_views):
                for job in owner.findChildren(LatestJobRunner):
                    if job not in self._workers:
                        self._workers.append(job)
            for job in self._workers:
                if job is not workspace:
                    job.shutdown()
        terminal = getattr(self, 'terminal_view', None)
        if terminal is not None:
            terminal.shutdown()
        for view in self._owned_views:
            view.hide()
        if workspace is not None and self.window.project_view is workspace:
            self.window.clear_project_views()

    @property
    def drained(self):
        return not any(worker.is_alive for worker in self._workers)

    def dispose(self):
        """Only delete Qt objects and temporary files once all work has stopped."""
        if self.alive or not self.drained:
            raise RuntimeError("Cannot dispose an active project session")
        owned = set(self._owned_views)
        for view in self._owned_views:
            parent = view.parent()
            while parent is not None and parent not in owned and parent is not self:
                parent = parent.parent()
            if parent not in owned and parent is not self:
                view.deleteLater()
        self.directory.cleanup()
        self.deleteLater()

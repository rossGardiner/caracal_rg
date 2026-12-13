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
from PySide6.QtWidgets import QFileDialog, QMessageBox

from src.ApplicationIdentity import APP_NAME
from src.ArchiveProgress import ArchiveProgress
from src.ErrorDialogs import show_error
from src.LatestJobRunner import LatestJobRunner
from src.ProjectFile import ProjectFile
from src.ProjectSaveState import ProjectSaveState, encode_session_snapshot
from src.EmbeddingCorpus import EmbeddingRef
from src.PreparationProgress import PreparationProgress


class ProjectSession(QObject):
    archive_ready = Signal(object)
    archive_failed = Signal(str)
    archive_progress = Signal(object)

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
        self.save_jobs.progress.connect(self._archive_progress)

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
        """Prepare archive and project stores before constructing views."""
        def job():
            from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
            from src.DetectionStore import DetectionStore
            payload = (ProjectFile.open_into(self.project_path, self.directory.name,
                           progress=partial(self.save_jobs.report_progress, 0))
                       if self.project_path is not None else None)
            self.save_jobs.report_progress(0, PreparationProgress('Loading project classifiers'))
            store = ActiveLearningClassifierStore(Path(self.directory.name) / ProjectFile.CLASSIFIERS)
            definitions = store.load()
            self.save_jobs.report_progress(0, PreparationProgress('Loading detection store'))
            detection_store = DetectionStore(Path(self.directory.name) / ProjectFile.DETECTIONS)
            from src.PipelineDefinition import PipelineDefinition
            from src.PipelineDefinitions import get_pipeline_definitions
            from src.PipelineFactory import PipelineFactory
            from src.ReviewSession import decode_review_sessions
            self.save_jobs.report_progress(0, PreparationProgress('Loading project configuration'))
            snapshot = payload['session'] if payload is not None else {}
            pipelines = tuple(PipelineDefinition.from_dict(item) for item in
                              (payload['pipelines'] if payload is not None else ()))
            builtin_names = {item.name for item in get_pipeline_definitions()}
            factory = PipelineFactory()
            for definition in pipelines:
                if definition.name in builtin_names:
                    raise ValueError(f"Project pipeline {definition.name!r} conflicts with a built-in pipeline")
                factory.validate_definition(definition)
            reviews = decode_review_sessions(snapshot.get('review_sessions', ()), definitions, skip_missing=True)
            detection_state = snapshot.get('detections', {})
            selected_refs = (frozenset(EmbeddingRef(item['recording_id'], item['chunk_index'])
                                       for item in detection_state.get('selected_refs', ()))
                             if isinstance(detection_state, dict) else frozenset())
            return payload, store, definitions, detection_store, pipelines, reviews, selected_refs
        self.save_jobs.submit(0, job)

    @Slot(int, object)
    def _archive_progress(self, number, state):
        if not self.alive:
            return
        if number == 0:
            self.archive_progress.emit(state)
        elif number == self.save_number and self.save_progress is not None:
            self.save_progress.update(state)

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

    def open(self, prepared):
        """Construct the session; the shell retires it even if construction fails."""
        from src.ActiveLearningController import ActiveLearningController
        from src.ActiveLearningModel import ActiveLearningModel
        from src.QuickReviewController import QuickReviewController
        from src.QuickReviewView import QuickReviewView
        from src.DetectionsModel import DetectionsModel
        from src.DetectionsView import DetectionsView
        from src.DetectionsController import DetectionsController
        from src.PipelineController import PipelineController
        from src.PipelineDefinitions import get_pipeline_definitions
        from src.PipelineFactory import PipelineFactory
        from src.PipelineRunner import PipelineRunner
        from src.PipelineRunModel import PipelineRunModel
        from src.TerminalView import TerminalView

        (project_payload, self.classifier_store, classifier_definitions, self.detections_store,
         user_pipeline_definitions, review_sessions, self._restored_detection_refs) = prepared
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
        pipeline_definitions = (
            tuple(builtin_pipeline_definitions)
            + user_pipeline_definitions
        )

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
            parent=self,
        )
        self._controllers.append(self.pipeline)

        self.learning_model = ActiveLearningModel(
            available_pipelines=tuple(
                definition.name
                for definition in self.pipeline.pipeline_definition_snapshot()
            ),
            classifier_definitions=classifier_definitions,
        )
        # Restore all batches before recording the saved-state baseline. A
        # batch contains references only and needs no prepared runtime learner.
        self.learning_model.review_sessions = review_sessions
        from src.Partitions import PartitionCatalog
        self.learning_model.partitions = PartitionCatalog.from_dict(self.snapshot.get("partitions", {}))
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
            scan_compatible=self.learning.can_infer_here,
        )
        self.detections.metadata.set_partitions(self.learning_model.partitions)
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
            preview_recording=self.review.show_recording_preview,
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
        self.connect_external(self.workspace.pipeline_settings_requested, self.open_pipeline_editor)
        self.detections.open_detection_requested.connect(self.open_detection)
        self.detections.training_examples_requested.connect(self.add_detection_training_examples)
        self._pending_detection_training = False
        self.learning.label_edit_finished.connect(self._detection_training_finished)
        self.saved_state = self.capture_save_state()
        if project_payload is not None:
            from dataclasses import replace
            chosen = self.snapshot.get('classifier_selected')
            if any(item.classifier_id == chosen for item in classifier_definitions):
                self.saved_state = replace(self.saved_state, selected_classifier=chosen)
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
        self.learning.set_recording_context(context)
        self.review.set_recording_context(context)
        self.detections.set_recording_context(context)

    def open_detection(self, space, ref, reveal):
        if not self.alive:
            return
        if reveal:
            self.review.show_detection(space, ref)

    def add_detection_training_examples(self, classifier_id, refs, embedding_space, label):
        if not self.alive:
            return
        success, message = self.learning.set_labels(classifier_id, refs, embedding_space, label)
        if success:
            self._pending_detection_training = True
        self.detections_view.show_status(message)

    def _detection_training_finished(self, _success, message):
        if self.alive and self._pending_detection_training:
            self._pending_detection_training = False
            self.detections_view.show_status(message)

    def collect_snapshot(self):
        active = self.learning_model
        detections = self.detections_model
        return {
            "guided_step": self.workspace.pages.currentIndex(),
            "classifier_selected": active.selected_classifier_id,
            "classifier_pipeline": active.selected_pipeline_name,
            "review_sessions": tuple(active.review_sessions.values()),
            "partitions": active.partitions,
            "detections": {
                "classifier_id": detections.classifier_id,
                "scope": self.detections_view.scan_scope.currentData(),
                "run_id": detections.run.run_id if detections.run is not None else None,
                "min_score": detections.min_score,
                "recording_id": detections.recording_id,
                "sort_by": detections.sort_by,
                "descending": detections.descending,
                "page": detections.page,
                "selected_refs": frozenset(detections.selected_refs),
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

    def capture_save_state(self, pipelines=None):
        return ProjectSaveState.capture(
            pipelines=self.user_pipelines() if pipelines is None else pipelines,
            selected_classifier=self.learning_model.selected_classifier_id,
            detection_store=self.detections_store,
            review_sessions=tuple(self.learning_model.review_sessions.values()),
            classifier_generation=self.classifier_store.generation,
            partitions=self.learning_model.partitions,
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
            self.pending_save_state = self.capture_save_state(pipelines)
        except Exception as exc:
            show_error(self.window, "Save failed", str(exc))
            return False
        self.save_number += 1
        number = self.save_number
        self.save_progress = ArchiveProgress(self.window, "Saving project…")
        self.window.save_project_action.setEnabled(False)
        self.window.save_as_project_action.setEnabled(False)
        self.window.open_project_action.setEnabled(False)
        self.window.new_project_action.setEnabled(False)
        self.window.close_project_action.setEnabled(False)
        detection_store, classifier_store = self.detections_store, self.classifier_store
        progress = partial(self.save_jobs.report_progress, number)
        def job():
            progress(PreparationProgress('Preparing project metadata'))
            return ProjectFile.save(destination, pipelines=pipelines,
                detection_store=detection_store, classifier_store=classifier_store,
                session=encode_session_snapshot(snapshot), progress=progress)
        self.save_jobs.submit(number, job)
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
            scope = self.detections_view.scan_scope
            scope.setCurrentIndex(max(0, scope.findData(detection_state.get("scope", "all"))))
            cls_id = detection_state.get("classifier_id")
            if (any(item.classifier_id == cls_id for item in self.learning_model.classifier_definitions)
                    or cls_id in self.detections_store.cached_classifier_ids()):
                self.detections.select_classifier(cls_id)
                run_id = detection_state.get("run_id")
                if run_id and self.detections_store.cached_run(run_id) is not None:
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
                    refs = self._restored_detection_refs
                    page = max(0, int(detection_state.get("page", 0)))
                    self.detections.restore_selection(refs, page)

        encoded = self.snapshot.get("window_geometry")
        if isinstance(encoded, str) and len(encoded) < 200000:
            try:
                self.window.restoreGeometry(QByteArray.fromBase64(encoded.encode("ascii")))
            except (ValueError, TypeError):
                pass

        # Review batches are already available without preparing a classifier.
        # Training and inference prepare the runtime only when requested.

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

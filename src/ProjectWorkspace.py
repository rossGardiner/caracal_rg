"""Caracal project workflow: preparation, learning and detections."""

from pathlib import Path
from functools import partial
from time import perf_counter, sleep
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QFormLayout,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QMenu,
    QProgressBar, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from src.PipelineController import PipelineController
from src.PipelineDefinitions import DEFAULT_MODEL_PATH
from src import GuidedModeText as Text
from src.GuidedModeStyle import GUIDED_STYLE
from src.GuidedWorkflowState import SetupCheck, check_setup
from src.PipelineRunModel import PipelineRunStatus
from src.ActiveLearningModel import ActiveLearningStatus
from src.EmbeddingWorkPlanner import Coverage, canonical_links, inventory
from src.PreparationProgressPlot import PreparationProgressPlot
from src.TrainingProgress import StageClock, format_duration
from src.LearningSession import LearningSession
from src.LearningDashboard import LearningDashboard
from src.LearningControls import LearningControls
from src.LearningActions import learning_actions
from src.RecordingContext import RecordingContext
from src.ModelLibrary import pipeline_signature, signature_key


_ACTIVE_RUN = {
    PipelineRunStatus.STARTING, PipelineRunStatus.RUNNING,
    PipelineRunStatus.PAUSED, PipelineRunStatus.STOPPING,
}


class _SetupSignals(QObject):
    finished = Signal(int, object)
    progress = Signal(int, object)


class _SetupWorker(QRunnable):
    def __init__(self, generation, root, model):
        super().__init__()
        self.generation = generation
        self.root = root
        self.model = model
        self.signals = _SetupSignals()

    def run(self):
        try:
            result = check_setup(self.root, self.model)
        except Exception:
            # Ensure the UI does not remain stuck checking after an unexpected
            # discovery failure. Log technical details outside the main GUI.
            import traceback
            traceback.print_exc()
            result = SetupCheck(self.root, self.model)
        self.signals.finished.emit(self.generation, result)


class _CoverageWorker(QRunnable):
    def __init__(self, generation, factory, definition, *, refresh_inventory=False):
        super().__init__()
        self.generation = generation
        self.factory = factory
        self.definition = definition
        self.refresh_inventory = refresh_inventory
        self.signals = _SetupSignals()
        self.cancelled = Event()

    def _check(self):
        if self.cancelled.is_set():
            raise InterruptedError("Preparation inventory superseded")

    def _inventory_progress(self, counts):
        self._check()
        self.signals.progress.emit(self.generation, counts)
        sleep(0)  # Yield between syslogs, including on Python-heavy parsers.

    def run(self):
        try:
            self._check()
            started = perf_counter()
            pipeline = self.factory.build(self.definition, metadata_only=True)
            links = canonical_links(pipeline)
            print(f"Preparation metadata graph: {perf_counter() - started:.3f}s", flush=True)
            started = perf_counter()
            packets = links[0].get_audio_packets(progress_callback=self._inventory_progress,
                                                  refresh=self.refresh_inventory)
            self._check()
            print(f"Preparation recording inventory: {perf_counter() - started:.3f}s "
                  f"({len(packets)} recordings)", flush=True)
            started = perf_counter()
            self.signals.progress.emit(self.generation, "cache")
            result = inventory(pipeline, check=self._check, links=links, packets=packets)
            context = RecordingContext.from_pipeline(links[1], links[6], packets,
                signature=signature_key(pipeline_signature(self.definition, self.factory)))
            result = (result, context)
            print(f"Preparation embedding coverage: {perf_counter() - started:.3f}s", flush=True)
        except Exception:
            import traceback
            result = traceback.format_exc()
        self.signals.finished.emit(self.generation, result)


def _explainer(text, parent):
    label = QLabel(text, parent)
    label.setWordWrap(True)
    label.setObjectName("guided_explanation")
    return label


def _value(text="—"):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def _button(text, handler):
    button = QPushButton(text)
    button.clicked.connect(handler)
    return button


class ProjectWorkspace(QWidget):
    """Single project workspace with four navigable workflow steps."""

    recording_context_changed = Signal(object)

    def __init__(self, *, pipeline, active_learning, detections,
                 detections_view, quick_review, review_view=None, preview_audio=None, parent=None):
        super().__init__(parent)
        self.setObjectName("guided_mode")
        self.pipeline = pipeline
        self.active_learning = active_learning
        self.detections = detections
        self.detections_view = detections_view
        self._quick_review = quick_review
        self._review_view = review_view
        self._preview_audio = preview_audio
        self._learning = None
        self._learning_message = ''
        self._last_definition = None
        self._loaded_inputs = None
        self._restore_step = None
        self._setup_generation = 0
        self._setup_result = None
        self._setup_worker = None
        self._setup_pending = False
        self._coverage = None
        self.recording_context = None
        self._refresh_inventory_requested = False
        self._coverage_enabled = False
        self._coverage_definition = None
        self._coverage_generation = 0
        self._coverage_pending = False
        self._coverage_error = None
        self._coverage_worker = None
        self._coverage_progress = None
        self._previous_run_status = None
        self._stop_and_train = False
        self._graph_definition = None
        self._training_prepare_clock = StageClock()
        self._training_round_clock = StageClock()
        self.setStyleSheet(GUIDED_STYLE)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 22, 24, 22)
        outer.setSpacing(16)

        workspace = QHBoxLayout()
        workspace.setSpacing(20)
        sidebar = QWidget(self)
        sidebar.setObjectName("guided_sidebar")
        sidebar.setFixedWidth(235)
        step_bar = QVBoxLayout(sidebar)
        step_bar.setContentsMargins(12, 16, 12, 16)
        step_bar.setSpacing(8)
        sidebar_heading = QLabel(Text.WORKFLOW, sidebar)
        sidebar_heading.setStyleSheet("font-weight: 600;")
        step_bar.addWidget(sidebar_heading)
        self.step_buttons = []
        for step, name in enumerate(Text.STEP_NAMES):
            button = QPushButton(f"{step + 1}. {name}")
            button.setObjectName(f"guided_step_{step}")
            button.setProperty("guidedStep", True)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, index=step: self.go_to(index))
            step_bar.addWidget(button)
            self.step_buttons.append(button)
        step_bar.addStretch()
        step_bar.addWidget(QLabel(Text.AUDIO_PREPARED))
        self.sidebar_coverage = _value()
        step_bar.addWidget(self.sidebar_coverage)
        self.sidebar_progress = QProgressBar()
        self.sidebar_progress.setRange(0, 1000)
        self.sidebar_progress.setTextVisible(False)
        step_bar.addWidget(self.sidebar_progress)
        workspace.addWidget(sidebar)

        content = QVBoxLayout()
        self.step_progress = QLabel(self)
        content.addWidget(self.step_progress)
        self.pages = QStackedWidget(self)
        self.pages.setObjectName("guided_pages")
        self.pages.addWidget(self._setup_page())
        self.pages.addWidget(self._embeddings_page())
        self.pages.addWidget(self._training_page())
        self.pages.addWidget(self._detections_page())
        content.addWidget(self.pages, 1)

        navigation = QHBoxLayout()
        self.back_button = _button(Text.BACK, lambda: self.go_to(self.pages.currentIndex() - 1))
        self.next_button = _button(Text.CONTINUE_PREPARATION, self._advance)
        self.next_button.setObjectName("guided_next")
        navigation.addWidget(self.back_button)
        navigation.addStretch()
        navigation.addWidget(self.next_button)
        content.addLayout(navigation)
        workspace.addLayout(content, 1)
        outer.addLayout(workspace, 1)

        self._setup_timer = QTimer(self)
        self._setup_timer.setSingleShot(True)
        self._setup_timer.setInterval(300)
        self._setup_timer.timeout.connect(self._start_setup_check)
        self.data_path.textChanged.connect(self._queue_setup_check)
        self.model_path.textChanged.connect(self._queue_setup_check)

        self._worker_pool = QThreadPool(self)
        self._worker_pool.setMaxThreadCount(2)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._process_state_change)
        self._progress_timer = QTimer(self)
        self._progress_timer.setSingleShot(True)
        self._progress_timer.setInterval(200)
        self._progress_timer.timeout.connect(self.schedule_refresh)
        self.pipeline.progress_changed.connect(self.schedule_progress_refresh)
        self.active_learning.progress_changed.connect(self.schedule_progress_refresh)
        self.pipeline.operation_state_changed.connect(self.schedule_refresh)
        self.active_learning.workspace_state_changed.connect(self.schedule_refresh)
        self.active_learning.import_finished.connect(self._classifier_import_finished)
        self.active_learning.import_failed.connect(self._classifier_import_failed)
        self.active_learning.review_changed.connect(self.schedule_refresh)
        self.detections.scan_availability_changed.connect(self.schedule_refresh)
        self._load_configuration()
        self.go_to(0)

    def set_active(self, active):
        """Start/stop project-local refresh and preparation checks."""
        self._coverage_enabled = bool(active)
        if active:
            self._invalidate_coverage()
            self._queue_setup_check()
            self.refresh()
        else:
            self.shutdown_learning()
            self._refresh_timer.stop()
            self._progress_timer.stop()
            self._setup_timer.stop()
            self._setup_pending = False
            self._setup_generation += 1
            self._worker_pool.clear()
            self._invalidate_coverage()

    @property
    def is_alive(self):
        return self._worker_pool.activeThreadCount() > 0

    @property
    def is_busy(self):
        return self.pipeline.is_busy or self._analysis_busy() or self._learning is not None

    @Slot()
    def schedule_refresh(self):
        if self._coverage_enabled and not self._refresh_timer.isActive():
            self._refresh_timer.start()

    @Slot()
    def schedule_progress_refresh(self):
        if self._coverage_enabled and not self._progress_timer.isActive():
            self._progress_timer.start()

    @Slot()
    def _process_state_change(self):
        if not self._coverage_enabled:
            return
        self._advance_learning()
        self.refresh()

    def _page(self, heading, explanation):
        panel = QWidget(self)
        scroll = QScrollArea(self)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(16)
        label = QLabel(heading, panel)
        label.setStyleSheet("font-size: 19px; font-weight: 600;")
        layout.addWidget(label)
        if explanation:
            layout.addWidget(_explainer(explanation, panel))
        return scroll, layout

    def _setup_page(self):
        page, layout = self._page(Text.SETUP_HEADING, Text.SETUP_INTRO)
        form = QFormLayout()
        self.data_path = QLineEdit()
        self.data_path.setObjectName("guided_data_path")
        self.data_path.setPlaceholderText(Text.FOLDER_PLACEHOLDER)
        data_row = QHBoxLayout()
        data_row.addWidget(self.data_path, 1)
        data_row.addWidget(_button(Text.BROWSE, self._browse_data))
        form.addRow(Text.RECORDING_FOLDER, data_row)
        layout.addLayout(form)
        layout.addWidget(_explainer(Text.FOLDER_GUIDANCE, page))

        self.setup_status = _value(Text.NO_SELECTION)
        self.setup_status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.setup_status)
        self.setup_model_status = _value("")
        layout.addWidget(self.setup_model_status)
        layout.addWidget(_explainer(Text.ORIGINALS, page))

        self.advanced_settings = QGroupBox(Text.ADVANCED_SETTINGS)
        self.advanced_settings.setCheckable(True)
        self.advanced_settings.setChecked(False)
        advanced_layout = QVBoxLayout(self.advanced_settings)
        model_panel = QWidget()
        model_form = QFormLayout(model_panel)
        model_form.setContentsMargins(0, 0, 0, 0)
        self.model_path = QLineEdit()
        self.model_path.setObjectName("guided_model_path")
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_path, 1)
        model_row.addWidget(_button(Text.BROWSE, self._browse_model))
        model_form.addRow(Text.EMBEDDING_MODEL, model_row)
        advanced_layout.addWidget(model_panel)
        model_panel.hide()
        self.advanced_settings.toggled.connect(model_panel.setVisible)
        layout.addWidget(self.advanced_settings)
        layout.addStretch()
        return page

    def _embeddings_page(self):
        page, layout = self._page(Text.PREPARE_HEADING, Text.PREPARE_INTRO)
        layout.addWidget(_explainer(Text.EMBEDDING_EXPLANATION, page))
        layout.addWidget(_explainer(" ".join((Text.PARTIAL_ALLOWED, Text.AUTO_SAVE,
                                              Text.RESUMABLE, Text.REUSE_EMBEDDINGS)), page))
        self.embedding_status = _value(Text.CHECKING_EMBEDDINGS)
        self.embedding_status.setToolTip(
            "Recording metadata is checked before cached embedding coverage is calculated.")
        layout.addWidget(self.embedding_status)
        self.embedding_progress = QProgressBar()
        self.embedding_progress.setObjectName("guided_embedding_progress")
        self.embedding_progress.setRange(0, 1000)
        layout.addWidget(self.embedding_progress)
        self.embedding_progress_note = _explainer(
            "Estimated from syslog durations, without scanning WAV files. "
            "Missing or skipped recordings may prevent reaching 100%.", page,
        )
        layout.addWidget(self.embedding_progress_note)
        statistics = QWidget()
        form = QFormLayout(statistics)
        self.embedding_audio = _value()
        self.embedding_total = _value()
        self.embedding_remaining = _value()
        self.embedding_eta = _value()
        form.addRow(Text.TOTAL_AUDIO, self.embedding_total)
        form.addRow(Text.PREPARED_AUDIO, self.embedding_audio)
        form.addRow(Text.REMAINING_AUDIO, self.embedding_remaining)
        form.addRow(Text.ETA, self.embedding_eta)
        layout.addWidget(statistics)
        controls = QHBoxLayout()
        self.embedding_start = _button(Text.START_PROCESSING, self._start_embeddings)
        self.embedding_stop = _button(Text.STOP_PROCESSING, self.pipeline.stop)
        controls.addWidget(self.embedding_start)
        controls.addWidget(self.embedding_stop)
        self.refresh_inventory_button = _button("Refresh recording inventory", self._refresh_inventory)
        self.refresh_inventory_button.setToolTip("Re-read recording logs and rebuild cached metadata.")
        controls.addWidget(self.refresh_inventory_button)
        controls.addStretch()
        layout.addLayout(controls)
        self.embedding_graph = PreparationProgressPlot(page)
        layout.addWidget(self.embedding_graph)
        self.embedding_guidance = _explainer(Text.NO_EMBEDDINGS, page)
        layout.addWidget(self.embedding_guidance)
        self.embedding_details = QGroupBox(Text.TECHNICAL_DETAILS)
        self.embedding_details.setCheckable(True)
        self.embedding_details.setChecked(False)
        details_layout = QVBoxLayout(self.embedding_details)
        detail_panel = QWidget()
        detail_form = QFormLayout(detail_panel)
        self.embedding_speed = _value()
        self.embedding_elapsed = _value()
        detail_form.addRow(Text.PROCESSING_SPEED, self.embedding_speed)
        detail_form.addRow(Text.ELAPSED, self.embedding_elapsed)
        details_layout.addWidget(detail_panel)
        detail_panel.hide()
        self.embedding_details.toggled.connect(detail_panel.setVisible)
        layout.addWidget(self.embedding_details)
        self.embedding_error = _value("")
        self.embedding_error.hide()
        self.embedding_error_button = _button(Text.VIEW_ERROR, lambda: self.embedding_error.show())
        self.embedding_error_button.hide()
        layout.addWidget(self.embedding_error_button)
        layout.addWidget(self.embedding_error)
        layout.addStretch()
        return page

    def _training_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        layout.setSpacing(12)
        classifier_row = QHBoxLayout()
        classifier_row.addWidget(QLabel("Classifier library"))
        self.training_classifier = QComboBox()
        self.training_classifier.setObjectName("guided_training_classifier")
        self.training_classifier.currentIndexChanged.connect(self._select_training_classifier)
        classifier_row.addWidget(self.training_classifier, 1)
        self.new_classifier_button = _button("New classifier", self._new_classifier)
        classifier_row.addWidget(self.new_classifier_button)
        self.import_classifier_button = QPushButton('Import…')
        import_menu = QMenu(self.import_classifier_button)
        import_menu.addAction('Classifier package…', self._import_classifier)
        import_menu.addAction('Legacy model folder…', lambda: self._import_classifier(folder=True))
        from src.ResourcePaths import resource_path
        bundled = resource_path('assets/models/lion')
        if bundled.is_dir():
            import_menu.addAction('Bundled Lion classifier', lambda: self._import_classifier(source=bundled))
        self.import_classifier_button.setMenu(import_menu)
        classifier_row.addWidget(self.import_classifier_button)
        self.classifier_settings_button = QPushButton("Settings")
        classifier_menu = QMenu(self.classifier_settings_button)
        self.configure_classifier_action = classifier_menu.addAction("Classifier settings…", lambda: self._configure_classifier(False))
        self.export_classifier_action = classifier_menu.addAction("Export classifier…", self._export_classifier)
        self.refine_classifier_action = classifier_menu.addAction("Create training copy here…", self._refine_classifier)
        classifier_menu.addAction("Delete from library…", self._delete_classifier)
        self.classifier_settings_button.setMenu(classifier_menu)
        classifier_row.addWidget(self.classifier_settings_button)
        layout.addLayout(classifier_row)
        self.training_status = _value()
        self.refine_classifier_button = _button('Create training copy here', self._refine_classifier)
        self.refine_classifier_button.hide()
        self.training_status.setStyleSheet("font-weight: 600;")
        self.learning_dashboard = LearningDashboard(browse=self._browse_examples,
                                                    imports=lambda: self._configure_classifier(True))
        self.training_prepare_progress = QProgressBar()
        self.training_prepare_progress.setObjectName("guided_training_prepare_progress")
        self.training_prepare_progress.hide()

        self.training_prepare_timing = _value()
        self.training_prepare_timing.hide()

        self.training_round = _value()

        self.training_round_progress = QProgressBar()
        self.training_round_progress.setObjectName("guided_training_round_progress")
        self.training_round_progress.hide()

        self.training_round_timing = _value()
        self.training_round_timing.hide()

        self.learning_controls = LearningControls(
            train=lambda: self._start_learning(train=True),
            find=lambda: self._start_learning(train=False),
            review=self._open_review,
            scan=self._scan_recordings,
            parent=page,
        )
        self.train_button = self.learning_controls.train_button
        layout.addWidget(self.learning_controls)
        for widget in (self.training_status, self.refine_classifier_button, self.training_prepare_progress, self.training_prepare_timing,
                       self.training_round, self.training_round_progress, self.training_round_timing):
            self.learning_controls.layout().addWidget(widget)
        layout.addWidget(self.learning_dashboard, 1)
        return page

    def _detections_page(self):
        # The detection view has one owner for the lifetime of this project.
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 8, 12, 12)
        self.detection_coverage_warning = _explainer(Text.COVERAGE_WARNING, page)
        layout.addWidget(self.detection_coverage_warning)
        self.detections_host = QScrollArea(page)
        self.detections_host.setFrameShape(QScrollArea.Shape.NoFrame)
        self.detections_host.setWidgetResizable(True)
        self.detections_host.setWidget(self.detections_view)
        layout.addWidget(self.detections_host, 1)
        return page

    def _setup_inputs(self):
        return self.data_path.text().strip(), self.model_path.text().strip()

    def _configured_inputs(self):
        definition = self.pipeline.pipeline_definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        if definition is None:
            return None
        return tuple(next((stage.parameters.get(key) for stage in definition.stages
                           if stage.stage_type == kind), None)
                     for kind, key in (("caracal_streamer", "rootpath"),
                                       ("embeddings_creator", "model_path")))

    def _setup_ready(self):
        result = self._setup_result
        return (result is not None and result.ready
                and (result.root, result.model) == self._setup_inputs())

    def _setup_committed(self):
        return self._setup_ready() and self._configured_inputs() == self._setup_inputs()

    def _can_configure(self):
        return self.pipeline.model.status not in _ACTIVE_RUN

    def _queue_setup_check(self, *_args):
        self._setup_generation += 1
        self._setup_result = None
        self._setup_pending = True
        root, _ = self._setup_inputs()
        self.setup_status.setText(Text.CHECKING if root else Text.NO_SELECTION)
        self.setup_model_status.clear()
        if self._coverage_enabled:
            self._setup_timer.start()
        self._refresh_navigation()

    def _start_setup_check(self):
        # At most one filesystem scan per view. A later edit replaces the
        # queued request; older results never enable Continue.
        if not self._coverage_enabled or self._setup_worker is not None or not self._setup_pending:
            return
        self._setup_pending = False
        worker = _SetupWorker(self._setup_generation, *self._setup_inputs())
        worker.signals.finished.connect(self._finish_setup_check, Qt.ConnectionType.QueuedConnection)
        self._setup_worker = worker
        self._worker_pool.start(worker)

    @Slot(int, object)
    def _finish_setup_check(self, generation, result):
        self._setup_worker = None
        if not self._coverage_enabled:
            return
        if generation == self._setup_generation:
            self._setup_result = result
            if not result.root:
                message = Text.NO_SELECTION
            elif not result.folder_accessible:
                message = Text.INVALID_FOLDER
            elif result.session_count:
                message = Text.SESSIONS_FOUND.format(count=result.session_count)
            else:
                message = Text.NO_RECORDINGS
            if result.missing_count:
                message += "\n" + Text.MISSING_SYSLOGS.format(count=result.missing_count)
            self.setup_status.setText(message)
            self.setup_model_status.setText(Text.MODEL_READY if result.model_exists else Text.MODEL_MISSING)
            if not result.model_exists:
                self.advanced_settings.setChecked(True)
            if not self._setup_committed() and self.pages.currentIndex() > 0:
                self.pages.setCurrentIndex(0)
        if self._setup_pending and not self._setup_timer.isActive():
            self._start_setup_check()
        self.refresh()

    def _coverage_now(self):
        run = self.pipeline.model
        if (run.incremental and run.selected_pipeline == PipelineController.GUIDED_PIPELINE_NAME
                and run.status in _ACTIVE_RUN and run.initial_coverage is not None):
            base = run.initial_coverage
            return Coverage(base.total, min(base.total, base.prepared + run.audio_seconds_processed),
                            base.chunks + run.chunks_processed, base.recordings)
        return self._coverage

    def _invalidate_coverage(self):
        self._coverage_generation += 1
        if self._coverage_worker is not None:
            self._coverage_worker.cancelled.set()
        self._coverage_progress = None
        self._coverage = None
        self._coverage_definition = None
        self._coverage_pending = False
        self._coverage_error = None
        if self.recording_context is not None:
            self.recording_context = None
            self.recording_context_changed.emit(None)

    def _refresh_inventory(self):
        if (not self._setup_committed() or self._analysis_busy() or not self._can_configure()
                or self._coverage_pending):
            return
        self._request_coverage(
            self.pipeline.pipeline_definitions[PipelineController.GUIDED_PIPELINE_NAME],
            refresh_inventory=True)
        self.refresh()

    def _request_coverage(self, definition, *, refresh_inventory=False):
        self._invalidate_coverage()
        self._refresh_inventory_requested = refresh_inventory
        self._coverage_definition = definition.copy()
        self._coverage_pending = True
        self._start_coverage_worker()

    def _start_coverage_worker(self):
        # Keep at most one inventory job alive. If the user changes folders,
        # cancel at the next syslog boundary and start only the newest request.
        if (not self._coverage_enabled or self._coverage_worker is not None
                or not self._coverage_pending):
            return
        worker = _CoverageWorker(self._coverage_generation, self.pipeline.pipeline_factory,
                                 self._coverage_definition.copy(),
                                 refresh_inventory=self._refresh_inventory_requested)
        self._refresh_inventory_requested = False
        worker.signals.finished.connect(self._coverage_finished, Qt.ConnectionType.QueuedConnection)
        worker.signals.progress.connect(self._coverage_advanced, Qt.ConnectionType.QueuedConnection)
        self._coverage_worker = worker
        self._worker_pool.start(worker)

    @Slot(int, object)
    def _coverage_advanced(self, generation, counts):
        if generation == self._coverage_generation:
            self._coverage_progress = counts
            self.schedule_progress_refresh()

    @Slot(int, object)
    def _coverage_finished(self, generation, result):
        self._coverage_worker = None
        if not self._coverage_enabled:
            return
        if generation != self._coverage_generation:
            self._start_coverage_worker()
            return
        self._coverage_pending = False
        self._coverage_progress = None
        started = perf_counter()
        print("Preparation UI: applying inventory snapshot", flush=True)
        if isinstance(result, tuple) and isinstance(result[0], Coverage):
            self._coverage, self.recording_context = result
            self.recording_context_changed.emit(self.recording_context)
        else:
            self._coverage_error = str(result)
        if self._stop_and_train:
            self._stop_and_train = False
            if (self._coverage is not None and self._coverage.chunks
                    and self.pipeline.model.status is not PipelineRunStatus.FAILED):
                self.go_to(2)
        self.refresh()
        print(f"Preparation UI: snapshot applied in {perf_counter() - started:.3f}s", flush=True)

    def _analysis_busy(self):
        return self.active_learning.is_busy or self.detections.is_busy

    def _refresh_navigation(self):
        index = self.pages.currentIndex()
        committed = self._setup_committed()
        run = self.pipeline.model
        busy = run.status in _ACTIVE_RUN
        guided_run = run.selected_pipeline == PipelineController.GUIDED_PIPELINE_NAME
        coverage = self._coverage_now()
        has_audio = coverage is not None and coverage.chunks > 0
        self.step_progress.setText(Text.STEP_PROGRESS.format(current=index + 1, total=self.pages.count()))
        learning = self._learning is not None or self._analysis_busy()
        self.back_button.setEnabled(index > 0 and not busy and not learning)
        self.next_button.setText(Text.CONTINUE_PREPARATION if index == 0 else
                                 (Text.STOP_AND_TRAIN if busy else Text.CONTINUE_TRAINING)
                                 if index == 1 else "Next →")
        self.next_button.setVisible(index < 2)
        if index == 0:
            enabled = not busy and self._setup_ready() and (committed or self._can_configure())
        elif index == 1:
            enabled = committed and has_audio and (not busy or (guided_run and run.status in {
                PipelineRunStatus.RUNNING, PipelineRunStatus.PAUSED}))
        else:
            enabled = committed and has_audio and not busy
        self.next_button.setEnabled(enabled and not learning)
        for step, button in enumerate(self.step_buttons):
            button.setEnabled(step == index or (not busy and not learning and (step == 0 or
                              (committed and (step == 1 or has_audio)))))
            button.setChecked(step == index)

    def _advance(self):
        self._restore_step = None
        index = self.pages.currentIndex()
        if index == 0:
            if self._save_setup():
                self.go_to(1)
        elif index == 1 and self.pipeline.model.status in _ACTIVE_RUN:
            self._stop_and_train = True
            self.pipeline.stop()
        else:
            self.go_to(index + 1)

    def go_to(self, index):
        self._restore_step = None
        if index < 0 or index >= self.pages.count():
            return
        coverage = self._coverage_now()
        if ((self._learning is not None or self._analysis_busy()) and index != self.pages.currentIndex()
                or self.pipeline.model.status in _ACTIVE_RUN and index != self.pages.currentIndex()
                or index > 0 and not self._setup_committed()
                or index > 1 and (coverage is None or not coverage.chunks)):
            self._refresh_navigation()
            return
        # Page navigation does not change the recording inventory or cache.
        # Definition edits and completed/stopped computation invalidate coverage.
        if index == 3 and self.pages.currentIndex() == 2 and not self._analysis_busy():
            classifier_id = self.active_learning.model.selected_classifier_id
            if classifier_id:
                self.detections.select_classifier(classifier_id)
        if index != self.pages.currentIndex() and self._review_view is not None:
            self._review_view.hide()
            self._review_view.stop_audio()
        self.pages.setCurrentIndex(index)
        self.refresh()

    def restore_step(self, index):
        """Restore navigation only after asynchronous readiness checks finish."""
        self._restore_step = index
        self.refresh()

    def _try_restore_step(self):
        index = self._restore_step
        if index is None:
            return
        if index == 0:
            self._restore_step = None
            self.pages.setCurrentIndex(0)
        elif self._setup_committed():
            coverage = self._coverage_now()
            if index == 1 or (coverage is not None and coverage.chunks):
                if self.pipeline.model.status not in _ACTIVE_RUN:
                    self._restore_step = None
                    self.pages.setCurrentIndex(index)
            elif not self._coverage_pending:
                self._restore_step = None
                self.pages.setCurrentIndex(1)
        elif self._setup_result is not None and not self._setup_ready():
            self._restore_step = None

    def _browse_data(self):
        chosen = QFileDialog.getExistingDirectory(
            self, "Select CARACAL recordings", self.data_path.text() or str(Path.home())
        )
        if chosen:
            if chosen == self.data_path.text():
                self._queue_setup_check()
            else:
                self.data_path.setText(chosen)
            self.commit_setup()

    def _browse_model(self):
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Select ONNX model", self.model_path.text(), "ONNX models (*.onnx);;All files (*)"
        )
        if chosen:
            if chosen == self.model_path.text():
                self._queue_setup_check()
            else:
                self.model_path.setText(chosen)
            # A model can be chosen before a recording directory.
            if self.data_path.text().strip():
                self.commit_setup()

    def _load_configuration(self):
        definition = self.pipeline.pipeline_definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        self._last_definition = definition.copy() if definition is not None else None
        self._invalidate_coverage()
        configured = self._configured_inputs()
        root, model = configured if configured is not None else ("", DEFAULT_MODEL_PATH)
        self.data_path.setText(root or "")
        self.model_path.setText(model if model is not None else DEFAULT_MODEL_PATH)
        self._loaded_inputs = self._setup_inputs()
        self._queue_setup_check()

    def _save_setup(self):
        return self._setup_ready() and self.commit_setup()

    def has_pending_setup(self):
        """Check for uncommitted text edits without writing or prompting."""
        definition = self.pipeline.pipeline_definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        if definition != self._last_definition:
            return False  # The pipeline editor changed the authoritative definition.
        inputs = self._setup_inputs()
        return inputs != self._loaded_inputs and inputs != self._configured_inputs()

    def commit_setup(self):
        """Flush a guided edit into the shared definition before save/switch.

        Filesystem readiness gates analysis, not project persistence. An
        offline drive or a pending preflight must not lose a selected path.
        """
        old = self.pipeline.pipeline_definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        if old != self._last_definition:
            # The pipeline editor is authoritative when it changes this definition.
            self._load_configuration()
        root, model = self._setup_inputs()
        configured = self._configured_inputs()
        if configured == (root, model) or self._loaded_inputs == (root, model):
            return True  # No pending edit; preserve custom pipeline settings.
        if not self._can_configure() or self._analysis_busy():
            return False
        if old is not None:
            old_root = next((stage.parameters.get("rootpath") for stage in old.stages
                             if stage.stage_type == "caracal_streamer"), None)
            old_model = next((stage.parameters.get("model_path") for stage in old.stages
                              if stage.stage_type == "embeddings_creator"), None)
            if old_root != root or old_model != model:
                bound = [item.name for item in self.active_learning.model.classifier_definitions
                         if item.embedding_space is not None
                         and item.pipeline_name == PipelineController.GUIDED_PIPELINE_NAME]
                if bound and QMessageBox.question(
                    self, "Change analysis configuration?",
                    "Changing the recording folder or model may make previously "
                    "trained classifiers incompatible with this pipeline.\n\n"
                    "Bound classifiers: " + ", ".join(bound) + "\n\nContinue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                ) != QMessageBox.StandardButton.Yes:
                    return False
        try:
            name = self.pipeline.configure_guided_pipeline(root, model)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Could not save setup", str(exc))
            self.setup_status.setText(str(exc))
            return False
        self._last_definition = self.pipeline.pipeline_definitions[name].copy()
        self._loaded_inputs = self._setup_inputs()
        self._invalidate_coverage()
        self.refresh()
        return True

    def _start_embeddings(self):
        name = PipelineController.GUIDED_PIPELINE_NAME
        if not self._setup_committed():
            self.go_to(0)
            return
        if self._analysis_busy() or self.pipeline.model.status in _ACTIVE_RUN:
            return
        self._stop_and_train = False
        self.pipeline.select_pipeline(name)
        self.embedding_graph.begin()
        self.pipeline.start(incremental=True)
        self.refresh()

    def _sync_classifier_options(self):
        definitions = self.active_learning.model.classifier_definitions
        signature = tuple((d.classifier_id, d.name) for d in definitions)
        if getattr(self, "_classifier_signature", None) != signature:
            self._classifier_signature = signature
            combo = self.training_classifier
            current = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for definition in definitions:
                combo.addItem(definition.name, definition.classifier_id)
            index = combo.findData(current) if current else -1
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        active_id = self.active_learning.model.selected_classifier_id
        training_index = self.training_classifier.findData(active_id)
        if self.training_classifier.currentIndex() != training_index:
            self.training_classifier.blockSignals(True)
            self.training_classifier.setCurrentIndex(training_index)
            self.training_classifier.blockSignals(False)

    def _select_training_classifier(self, index):
        classifier_id = self.training_classifier.itemData(index) if index >= 0 else None
        if classifier_id and self._learning is None:
            if self._review_view is not None:
                self._review_view.close()
            self._learning_message = ''
            self.active_learning.select_classifier(classifier_id)
            self.refresh()

    def _new_classifier(self):
        if (self._learning is not None or self._analysis_busy() or not self._setup_committed()
                or self.pipeline.model.status in _ACTIVE_RUN):
            return
        from src.ImportedPositiveExamples import import_audio, MAX_CLASSIFIER_BYTES
        from src.NewClassifierDialog import NewClassifierDialog
        name = PipelineController.GUIDED_PIPELINE_NAME
        definition = self.pipeline.pipeline_definitions.get(name)
        if definition is None or self.recording_context is None:
            return
        controller = self.active_learning
        try:
            existing = controller.model.classifier_definitions
            dialog = NewClassifierDialog(
                importer=partial(import_audio, controller.pipeline_factory, definition.copy(), None),
                budget=MAX_CLASSIFIER_BYTES, existing_names=tuple(item.name for item in existing), parent=self,
            )
            if not dialog.exec():
                return
            if (self._analysis_busy() or definition != self.pipeline.pipeline_definitions.get(name)
                    or existing != controller.model.classifier_definitions):
                raise ValueError('The project changed while creating the classifier. Please try again.')
            item = controller.create_classifier_from_audio(dialog.result_name, name, dialog.imported_examples)
            self.detections.select_classifier(item.classifier_id)
            self._learning_message = ''
        except Exception as exc:
            QMessageBox.warning(self, 'Could not create classifier', str(exc))
        self.refresh()

    def _library_idle(self):
        return self._learning is None and not self._analysis_busy() and not self.pipeline.is_busy

    def _import_classifier(self, *, folder=False, source=None):
        from src.ModelLibrary import FILTER
        if not self._library_idle():
            return
        if source is None:
            if folder:
                source = QFileDialog.getExistingDirectory(self, 'Select legacy classifier folder')
            else:
                source, _ = QFileDialog.getOpenFileName(self, 'Import classifier', '', FILTER)
        if not source:
            return
        # Recheck after a file dialog's nested event loop.
        if not self._library_idle():
            return
        if self._review_view is not None:
            self._review_view.close()
        try:
            self.active_learning.add_shared_model(source)
            self._learning_message = ''
        except Exception as exc:
            QMessageBox.warning(self, 'Could not import classifier', str(exc))
        self.refresh()

    @Slot(str)
    def _classifier_import_finished(self, classifier_id):
        self.detections.select_classifier(classifier_id)
        self._learning_message = ''
        self.schedule_refresh()

    @Slot(str)
    def _classifier_import_failed(self, message):
        self.schedule_refresh()
        QMessageBox.warning(self, 'Could not import classifier', message)

    def _refine_classifier(self):
        if not self._library_idle():
            return
        try:
            item = self.active_learning.create_refinement()
            self.detections.select_classifier(item.classifier_id)
            self._learning_message = ''
        except Exception as exc:
            QMessageBox.warning(self, 'Could not create training copy', str(exc))
        self.refresh()

    def _learning_action_state(self):
        model = self.active_learning.model
        selected = model.selected_classifier
        coverage = self._coverage_now() if self._setup_committed() else None
        available = bool(coverage is not None and coverage.chunks and not self.pipeline.is_busy
                         and not self._analysis_busy() and self._learning is None)
        saved = bool(selected and not model.library_import_running
                     and self.active_learning.classifier_store.has_model_state(selected.classifier_id))
        matching = self.active_learning.can_train_here(selected)
        inference_matching = self.active_learning.can_infer_here(selected)
        name = model.bound_pipeline_name or PipelineController.GUIDED_PIPELINE_NAME
        actions = learning_actions(model, busy=not available,
                                   compatible=matching, inference_compatible=inference_matching,
                                   review_available=matching,
                                   can_prepare=name in self.pipeline.pipeline_definitions,
                                   saved=saved,
                                   scan_blocker=self.detections.scan_blocker_for(model.selected_classifier_id))
        return actions, available, saved, matching

    def _start_learning(self, *, train=True):
        model = self.active_learning.model
        actions, _, _, _ = self._learning_action_state()
        if not (actions.train if train else actions.find):
            return
        name = model.bound_pipeline_name or PipelineController.GUIDED_PIPELINE_NAME
        if name not in self.pipeline.pipeline_definitions:
            QMessageBox.warning(self, 'Configure embeddings', 'The classifier’s embedding pipeline is unavailable.')
            return
        if model.review_unreviewed_count:
            if QMessageBox.question(self, 'Replace review batch?',
                    'There are unreviewed examples. Start a new batch?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        if self._review_view is not None:
            self._review_view.hide()
            self._review_view.stop_audio()
        self._learning_message = ''
        self._learning = LearningSession(model.selected_classifier_id, train=train)
        model.round_error = None
        model.error = None
        # Defer advancing until preparation has been requested. State signals
        # emitted during selection are coalesced by the event loop.
        if not model.is_ready:
            self.active_learning.select_pipeline(name)
            self.active_learning.prepare_selected_pipeline()
        self.schedule_refresh()

    def _open_review(self):
        actions, _, _, _ = self._learning_action_state()
        if not actions.review:
            return
        self._learning_message = ''
        self._quick_review()
        self.refresh()

    def _scan_recordings(self):
        # Detection generation and threshold configuration belong to Detections.
        if (self._learning is not None or self._analysis_busy()
                or self.pipeline.model.status in _ACTIVE_RUN):
            return
        if self._review_view is not None:
            self._review_view.hide()
            self._review_view.stop_audio()
        self.go_to(3)

    def _can_manage_examples(self):
        return self._library_idle() and self.active_learning.can_train_here(self.active_learning.model.selected_classifier)

    def _export_classifier(self):
        if self._library_idle():
            self.active_learning.export_shared_classifier()

    def _delete_classifier(self):
        if self._library_idle():
            if self._review_view is not None:
                self._review_view.close()
            self.active_learning.delete_selected_classifier()
            self.refresh()

    def _configure_classifier(self, imports):
        if not self._can_manage_examples():
            return
        model = self.active_learning.model
        if self._review_view is not None:
            self._review_view.close()
        self._learning_message = ''
        if model.selected_pipeline_name is None:
            self.active_learning.select_pipeline(PipelineController.GUIDED_PIPELINE_NAME)
        self.active_learning.configure_selected_classifier(show_imports=imports)
        self.refresh()

    def _browse_examples(self, positive):
        if not self._can_manage_examples():
            return
        from src.TrainingExamplesDialog import TrainingExamplesDialog
        if self._review_view is not None:
            self._review_view.close()
        dialog = TrainingExamplesDialog(self.active_learning, positive=positive, parent=self)
        dialog.exec()
        definition = self.active_learning.model.selected_classifier
        if (dialog.preview_ref is not None and self._preview_audio is not None
                and definition is not None and definition.classifier_id == dialog.classifier_id
                and self._can_manage_examples()):
            if (self.recording_context is not None
                    and self.recording_context.space == definition.embedding_space):
                self._preview_audio(definition.embedding_space, dialog.preview_ref)
            else:
                QMessageBox.warning(self, 'Audio unavailable', 'The matching recording inventory is unavailable.')
        self._learning_message = ''
        self.refresh()

    def _advance_learning(self):
        session = self._learning
        if session is None:
            return
        action = session.advance(self.active_learning.model)
        if action == 'train':
            self.active_learning.run_round()
        elif action == 'find':
            self.active_learning.find_examples()
        elif action == 'finish':
            self._learning_message = session.message
            self._learning = None

    def shutdown_learning(self):
        self._learning = None
        if self._review_view is not None:
            self._review_view.hide()
            self._review_view.stop_audio()

    @staticmethod
    def _render_training_progress(bar, label, clock, stage, completed=0, total=None):
        if stage is None:
            clock.reset()
            bar.hide()
            label.hide()
            return
        timing = clock.update(stage, completed, total)
        if total is None:
            bar.setRange(0, 0)
            bar.setTextVisible(False)
        else:
            # Fixed range avoids Qt's integer limit for very large corpora.
            bar.setRange(0, 1000)
            bar.setValue(min(1000, round(1000 * completed / total)))
            bar.setFormat("%p%")
            bar.setTextVisible(True)
        eta = (format_duration(timing.remaining) if timing.remaining is not None
               else Text.CALCULATING if total is not None else "—")
        label.setText(f"{Text.ELAPSED}: {format_duration(timing.elapsed)}"
                      f"  ·  {Text.ETA}: {eta}")
        bar.show()
        label.show()

    def refresh(self):
        """Render state and schedule coverage checks only when inputs change."""
        if self.pipeline is None or not self._coverage_enabled:
            return
        self._sync_classifier_options()
        guided = self.pipeline.pipeline_definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        if guided != self._last_definition:
            self._load_configuration()
        run = self.pipeline.model
        busy = run.status in _ACTIVE_RUN
        guided_run = run.selected_pipeline == PipelineController.GUIDED_PIPELINE_NAME
        if self._previous_run_status in _ACTIVE_RUN and not busy:
            self._invalidate_coverage()
        self._previous_run_status = run.status
        if (self._coverage_enabled and not busy and self._setup_committed()
                and guided != self._coverage_definition):
            self._request_coverage(guided)
        self._try_restore_step()
        coverage = self._coverage_now() if self._setup_committed() else None
        if guided != self._graph_definition:
            self.embedding_graph.clear_history()
            self._graph_definition = guided.copy() if guided is not None else None
        graph_active = busy and guided_run and run.incremental
        # Wait for the current run's inventory rather than plotting stale
        # pre-run coverage. Keep the trace while the final inventory refreshes.
        graph_coverage = None if graph_active and run.initial_coverage is None else coverage
        self.embedding_graph.update_coverage(graph_coverage, graph_active)
        has_audio = coverage is not None and coverage.chunks > 0
        complete = coverage is not None and coverage.complete
        self._refresh_navigation()
        self.embedding_start.setEnabled(self._setup_committed() and not busy
                                        and not self._analysis_busy()
                                        and not self._coverage_pending and not complete)
        self.refresh_inventory_button.setEnabled(
            not busy and self._setup_committed() and not self._analysis_busy()
            and not self._coverage_pending)
        self.embedding_start.setText(Text.RESUME_PROCESSING if has_audio else Text.START_PROCESSING)
        self.embedding_start.setVisible(not busy and not complete)
        self.embedding_stop.setVisible(busy and guided_run)
        self.embedding_stop.setEnabled(run.status in {PipelineRunStatus.STARTING,
                                                      PipelineRunStatus.RUNNING, PipelineRunStatus.PAUSED})
        error = self._coverage_error or (run.error if guided_run else None)
        if self._coverage_pending:
            counts = self._coverage_progress
            if counts == "cache":
                status = Text.CHECKING_EMBEDDINGS
            elif counts is None:
                status = "Checking recording inventory…"
            else:
                status = f"Checking recording inventory… {counts[0]:,}/{counts[1]:,}"
        elif busy and guided_run:
            status = {PipelineRunStatus.STARTING: Text.STARTING_PROCESSING,
                      PipelineRunStatus.STOPPING: Text.STOPPING_PROCESSING}.get(run.status, Text.PROCESSING)
        elif error:
            status = Text.PROCESSING_FAILED
        elif complete:
            status = Text.ALL_PREPARED
        elif guided_run and run.status is PipelineRunStatus.STOPPED:
            status = Text.STOPPED_PROCESSING
        else:
            status = Text.REUSE_EMBEDDINGS if has_audio else Text.NO_EMBEDDINGS
        self.embedding_status.setText(status)
        self.embedding_guidance.setText(Text.PARTIAL_COMPLETE if has_audio else Text.NO_EMBEDDINGS)
        self.embedding_guidance.setVisible(not complete and not busy)
        self.detection_coverage_warning.setVisible(not complete)
        self.embedding_error_button.setVisible(bool(error))
        self.embedding_error.setText(error or "")
        if not error:
            self.embedding_error.hide()
        if coverage is not None and coverage.total > 0:
            remaining = max(0., coverage.total - coverage.prepared)
            percentage = min(1000, round(1000 * coverage.prepared / coverage.total))
            self.embedding_progress.setRange(0, 1000)
            self.embedding_progress.setValue(percentage)
            self.embedding_progress.setFormat("%p%")
            self.sidebar_progress.setValue(percentage)
            self.sidebar_coverage.setText(Text.COVERAGE_FORMAT.format(
                prepared=f"{coverage.prepared / 3600:.2f}", total=f"{coverage.total / 3600:.2f}"))
            self.embedding_total.setText(f"{coverage.total / 3600:.2f} h")
            self.embedding_audio.setText(f"{coverage.prepared / 3600:.2f} h")
            self.embedding_remaining.setText(f"{remaining / 3600:.2f} h")
            self.embedding_eta.setText(f"{remaining / run.realtime_factor / 3600:.2f} h"
                                      if busy and guided_run and run.realtime_factor > 0
                                      else Text.CALCULATING if busy and guided_run else "—")
        else:
            self.embedding_progress.setRange(0, 0 if busy or self._coverage_pending else 1000)
            self.embedding_progress.setValue(0)
            self.sidebar_progress.setValue(0)
            self.sidebar_coverage.setText(status if self._coverage_pending else "—")
            for label in (self.embedding_total, self.embedding_audio, self.embedding_remaining, self.embedding_eta):
                label.setText("—")
        self.embedding_speed.setText(f"{run.realtime_factor:.2f}×" if guided_run else "—")
        self.embedding_elapsed.setText(f"{run.elapsed_seconds:.1f} s" if guided_run else "—")

        active = self.active_learning.model
        selected = active.selected_classifier
        actions, available, saved, matching = self._learning_action_state()
        fitted = saved and not selected.weights_stale
        learning = self._learning is not None
        self.new_classifier_button.setEnabled(available)
        self.training_classifier.setEnabled(self._library_idle())
        self.import_classifier_button.setEnabled(self._library_idle())
        self.import_classifier_button.setText("Importing…" if active.library_import_running else "Import…")
        has_seed = selected is not None and (selected.positive_count > 0 or saved)
        self.learning_controls.render(actions, stale=bool(selected and selected.weights_stale),
                                      fitted=bool(saved), can_navigate=available)
        self.classifier_settings_button.setEnabled(bool(selected and self._library_idle()))
        self.configure_classifier_action.setEnabled(self._can_manage_examples())
        self.export_classifier_action.setEnabled(bool(fitted and selected.pipeline_signature))
        can_refine = bool(fitted and self.active_learning.can_infer_here(selected) and self._library_idle())
        self.refine_classifier_button.setVisible(can_refine and not matching)
        self.refine_classifier_action.setVisible(not (can_refine and not matching))
        self.refine_classifier_action.setEnabled(can_refine)
        self.learning_dashboard.set_management_enabled(self._can_manage_examples())
        preparing = active.status is ActiveLearningStatus.PREPARING
        status_text = active.status.value
        if active.library_import_running:
            status_text = "Importing classifier…"
        elif learning:
            status_text = ('Preparing classifier…' if preparing else
                           'Training / finding examples…' if self._learning.train else 'Finding examples…')
        elif selected is not None and not matching:
            status_text = ('Ready for detections · create a training copy to refine'
                           if can_refine else 'Classifier requires a different prepared embedding pipeline.'
                           if not self.active_learning.can_infer_here(selected) else 'No current fitted weights available for these recordings.')
        elif selected is not None and selected.weights_stale:
            status_text = 'Retraining needed'
        elif selected is None:
            status_text = 'Create a classifier to begin.'
        elif fitted:
            status_text = 'Model up to date'
        elif self._learning_message:
            status_text = self._learning_message
        elif not has_seed:
            status_text = 'Add target examples to begin.'
        self.training_status.setText(status_text + (f"\n{active.error}" if active.error else ""))
        self._render_training_progress(
            self.training_prepare_progress, self.training_prepare_timing,
            self._training_prepare_clock,
            (active.selected_classifier_id, preparing) if preparing else None,
        )
        if self.pages.currentIndex() == 2:
            self.learning_dashboard.render(active)
        if active.round_progress is not None and active.round_running:
            progress = active.round_progress
            part = (f" ({progress.completed:,}/{progress.total:,})" if progress.total
                    else f" ({progress.completed:,})" if progress.completed else "")
            round_message = f"{progress.stage.value}{part}"
        elif active.round_running:
            round_message = "Training / scoring…"
        elif active.round_error:
            round_message = active.round_error
        elif self._learning_message and self._learning_message != "Review batch ready.":
            round_message = self._learning_message
        else:
            round_message = ""
        self.training_round.setText(round_message)
        self.training_round.setVisible(bool(round_message))
        progress = active.round_progress if active.round_running else None
        self._render_training_progress(
            self.training_round_progress, self.training_round_timing,
            self._training_round_clock,
            (active.selected_classifier_id, progress.stage if progress is not None else None)
            if active.round_running else None,
            progress.completed if progress is not None else 0,
            progress.total if progress is not None else None,
        )
        # Later stages retain their existing controls; do not claim completion
        # for a different selected pipeline or an uncommitted setup.
        statuses = (
            "✓" if self._setup_committed() else "",
            "✓" if self._setup_committed() and complete else "◐" if has_audio else "",
            "",  # Classifier and detection readiness will be addressed in later phases.
            "",
        )
        for index, button in enumerate(self.step_buttons):
            text = f"{index + 1}. {Text.STEP_NAMES[index]}  {statuses[index]}".rstrip()
            if button.text() != text:
                button.setText(text)

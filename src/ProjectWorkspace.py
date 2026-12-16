"""Caracal project workflow: preparation, learning and detections."""

from pathlib import Path
from copy import deepcopy
from functools import partial
from time import perf_counter
from threading import Event

from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QFileDialog, QFormLayout, QComboBox, QGridLayout, QSizePolicy,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QMenu, QInputDialog, QDialog,
    QProgressBar, QPushButton, QScrollArea, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from src.ApplicationIcons import icon
from src.PipelineController import PipelineController
from src.PipelineDefinitions import DEFAULT_MODEL_PATH
from src import WorkspaceText as Text
from src.WorkspaceStyle import WORKSPACE_STYLE
from src.RecordingSetup import SetupCheck, check_setup
from src.RecordingInspector import RecordingInspector
from src.RecordingInspection import InventoryInspection, inspect_packets
from src.EmbeddingCorpus import EmbeddingRef
from src.PipelineRunModel import PipelineRunStatus
from src.ActiveLearningModel import ActiveLearningStatus
from src.EmbeddingWorkPlanner import Coverage, canonical_links, inventory, discover_packets
from src.PreparationProgress import PreparationProgress, PreparationReporter
from src.PreparationProgressPlot import PreparationProgressPlot
from src.TrainingProgress import StageClock, format_duration
from src.LearningSession import LearningSession
from src.LearningDashboard import LearningDashboard
from src.RunTree import run_name
from src.LearningControls import LearningControls
from src.LearningActions import learning_actions
from src.RecordingContext import RecordingContext
from src.ProcessingIdentity import signature_key


_ACTIVE_RUN = {
    PipelineRunStatus.STARTING, PipelineRunStatus.RUNNING,
    PipelineRunStatus.PAUSED, PipelineRunStatus.STOPPING,
}


class _SetupSignals(QObject):
    finished = Signal(int, object)
    progress = Signal(int, object)


class _SetupWorker(QRunnable):
    def __init__(self, generation, root, model, source_kind, *, cache, recursive=False, refresh=False):
        super().__init__()
        self.generation = generation
        self.root = root
        self.model = model
        self.source_kind = source_kind
        self.cache = cache
        self.recursive = recursive
        self.refresh = refresh
        self.cancelled = Event()
        self.signals = _SetupSignals()

    def _check(self):
        if self.cancelled.is_set():
            raise InterruptedError('Recording discovery superseded')

    def run(self):
        try:
            reporter = PreparationReporter(lambda state: self.signals.progress.emit(self.generation, state))
            reporter.update('Discovering recordings')
            result = check_setup(self.root, self.model, source_kind=self.source_kind,
                                 recursive=self.recursive, inventory_cache=self.cache,
                                 reporter=reporter, check=self._check, refresh=self.refresh)
        except InterruptedError:
            result = SetupCheck(self.root, self.model, source_kind=self.source_kind)
        except Exception:
            # Ensure the UI does not remain stuck checking after an unexpected
            # discovery failure. Log technical details outside the main GUI.
            import traceback
            traceback.print_exc()
            result = SetupCheck(self.root, self.model, source_kind=self.source_kind,
                                error="Could not discover recordings; see terminal for details.")
        self.signals.finished.emit(self.generation, result)


class _CoverageWorker(QRunnable):
    def __init__(self, generation, factory, definition, *, refresh_inventory=False, packets=None):
        super().__init__()
        self.generation = generation
        self.factory = factory
        self.definition = definition
        self.refresh_inventory = refresh_inventory
        self.packets = packets
        self.signals = _SetupSignals()
        self.cancelled = Event()

    def _check(self):
        if self.cancelled.is_set():
            raise InterruptedError("Preparation inventory superseded")

    def run(self):
        try:
            self._check()
            started = perf_counter()
            reporter = PreparationReporter(lambda state: self.signals.progress.emit(self.generation, state))
            reporter.update('Loading processing configuration')
            pipeline = self.factory.build(self.definition, metadata_only=True)
            links = canonical_links(pipeline)
            print(f"Preparation metadata graph: {perf_counter() - started:.3f}s", flush=True)
            started = perf_counter()
            packets = (deepcopy(self.packets) if self.packets is not None
                       else discover_packets(links[0], self._check, reporter, refresh=self.refresh_inventory))
            self._check()
            print(f"Preparation recording inventory: {perf_counter() - started:.3f}s "
                  f"({len(packets)} recordings)", flush=True)
            started = perf_counter()
            result = inventory(pipeline, check=self._check, links=links, packets=packets,
                               refresh=self.refresh_inventory, reporter=reporter)
            reporter.update('Loading recording context')
            context = RecordingContext.from_pipeline(links[1], links[6], packets,
                signature=signature_key(links[6].processing_signature))
            result = (result, context, inspect_packets(packets, identified=True, check=self._check))
            print(f"Preparation embedding coverage: {perf_counter() - started:.3f}s", flush=True)
        except Exception:
            import traceback
            result = traceback.format_exc()
        self.signals.finished.emit(self.generation, result)


class _EmbeddingTransferWorker(QRunnable):
    """A durable database copy/merge on the existing workspace worker pool."""
    def __init__(self, cache_location, operation, filename):
        super().__init__()
        self.cache_location = cache_location
        self.operation = operation
        self.filename = filename
        self.signals = _SetupSignals()
        self.cancelled = Event()

    def _check(self):
        if self.cancelled.is_set():
            raise InterruptedError('Embedding transfer cancelled')

    def run(self):
        from src.EmbeddingStore import EmbeddingStore
        try:
            cache = EmbeddingStore(self.cache_location)
            progress = lambda state: self.signals.progress.emit(0, state)
            if self.operation == 'merge':
                inserted, duplicates = cache.merge(self.filename, check=self._check, progress=progress)
                message = f'Imported {inserted:,} embeddings. {duplicates:,} already present.'
            else:
                cache.export_snapshot(self.filename, check=self._check, progress=progress)
                message = 'Embedding database exported.'
            result = (True, message)
        except InterruptedError:
            result = (None, 'Embedding transfer cancelled; completed data was preserved.')
        except Exception as exc:
            result = (False, f'{type(exc).__name__}: {exc}')
        self.signals.finished.emit(0, result)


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


def _button(text, handler, symbol, *, primary=False):
    button = QPushButton(icon(symbol, light=primary), text)
    if primary:
        button.setProperty("primary", True)
    button.clicked.connect(handler)
    return button


class ProjectWorkspace(QWidget):
    """Single project workspace with four navigable workflow steps."""

    recording_context_changed = Signal(object)
    pipeline_settings_requested = Signal()

    def __init__(self, *, pipeline, active_learning, detections,
                 detections_view, quick_review, review_view=None, preview_audio=None, preview_recording=None, parent=None):
        super().__init__(parent)
        self.setObjectName("guided_mode")
        self.pipeline = pipeline
        self.active_learning = active_learning
        self.detections = detections
        self.detections_view = detections_view
        self._quick_review = quick_review
        self._review_view = review_view
        self._preview_audio = preview_audio
        self._preview_recording = preview_recording
        self._partition_panel = None
        self._partition_selected_events = frozenset()
        self._learning = None
        self._confidence_key = None
        self._learning_message = ''
        self._last_definition = None
        self._loaded_inputs = None
        self._restore_step = None
        self._setup_generation = 0
        self._setup_result = None
        self._setup_worker = None
        self._setup_pending = False
        self._setup_refresh_requested = False
        self._defer_coverage = False
        self._after_coverage = None
        self._setup_progress = None
        self._inventory_packets = None
        self._coverage = None
        self.recording_context = None
        self._refresh_inventory_requested = False
        self._coverage_enabled = False
        self._coverage_definition = None
        self._coverage_generation = 0
        self._coverage_pending = False
        self._coverage_error = None
        self._coverage_worker = None
        self._embedding_transfer = None
        self._transfer_progress = None
        self._coverage_progress = None
        self._previous_run_status = None
        self._graph_definition = None
        self._training_prepare_clock = StageClock()
        self._training_round_clock = StageClock()
        self.setStyleSheet(WORKSPACE_STYLE)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 14, 10)

        workspace = QHBoxLayout()
        workspace.setSpacing(16)
        sidebar = QWidget(self)
        sidebar.setObjectName("guided_sidebar")
        sidebar.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        step_bar = QVBoxLayout(sidebar)
        step_bar.setContentsMargins(9, 14, 9, 10)
        step_bar.setSpacing(5)
        sidebar_heading = QLabel(Text.WORKFLOW, sidebar)
        sidebar_heading.setObjectName("workflow_heading")
        step_bar.addWidget(sidebar_heading)
        self.step_progress = QLabel(sidebar)
        self.step_progress.setObjectName("workflow_progress")
        step_bar.addWidget(self.step_progress)
        step_bar.addSpacing(9)
        self.step_buttons = []
        self.step_statuses = []
        symbols = ("folder", "layers", "training", "scan")
        for step, name in enumerate(Text.STEP_NAMES):
            button = QPushButton(icon(symbols[step]), f"{step + 1}. {name}")
            button.setObjectName(f"guided_step_{step}")
            button.setProperty("guidedStep", True)
            button.setCheckable(True)
            button.clicked.connect(lambda checked=False, index=step: self.go_to(index))
            row = QHBoxLayout()
            row.setSpacing(4)
            status = QLabel()
            status.setObjectName("step_status")
            status.setFixedWidth(16)
            status.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.addWidget(button, 1)
            row.addWidget(status)
            step_bar.addLayout(row)
            self.step_buttons.append(button)
            self.step_statuses.append(status)
        step_bar.addStretch()
        workspace.addWidget(sidebar)

        content = QVBoxLayout()
        self.library_activity_label = QLabel(self)
        self.library_activity_bar = QProgressBar(self)
        self.library_activity_bar.setRange(0, 0)
        self.library_activity_label.hide()
        self.library_activity_bar.hide()
        content.addWidget(self.library_activity_label)
        content.addWidget(self.library_activity_bar)
        self.pages = QStackedWidget(self)
        self.pages.setObjectName("guided_pages")
        self.pages.addWidget(self._setup_page())
        self.pages.addWidget(self._embeddings_page())
        self.pages.addWidget(self._training_page())
        self.pages.addWidget(self._detections_page())
        content.addWidget(self.pages, 1)

        navigation = QHBoxLayout()
        self.back_button = _button(Text.BACK, lambda: self.go_to(self.pages.currentIndex() - 1), 'back')
        self.next_button = _button(Text.NEXT, self._advance, 'next', primary=True)
        self.next_button.setObjectName("guided_next")
        navigation.addWidget(self.back_button)
        navigation.addStretch()
        navigation.addWidget(self.next_button)
        step_bar.addLayout(navigation)
        workspace.addLayout(content, 1)
        outer.addLayout(workspace, 1)

        self._setup_timer = QTimer(self)
        self._setup_timer.setSingleShot(True)
        self._setup_timer.setInterval(300)
        self._setup_timer.timeout.connect(self._start_setup_check)
        self.source_kind.currentIndexChanged.connect(self._source_changed)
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
        self.active_learning.classifier_added.connect(self._classifier_added)
        self.active_learning.import_failed.connect(self._classifier_import_failed)
        self.active_learning.model_library_ready.connect(self._show_new_classifier, Qt.ConnectionType.QueuedConnection)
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
            self.setup_activity.hide()
            self._setup_generation += 1
            if self._setup_worker is not None:
                self._setup_worker.cancelled.set()
            if self._embedding_transfer is not None:
                self._embedding_transfer.cancelled.set()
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

    def _page(self, heading, explanation, status):
        panel = QWidget(self)
        scroll = QScrollArea(self)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        label = QLabel(heading, panel)
        label.setObjectName("page_heading")
        title = QHBoxLayout()
        title.addWidget(label)
        status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        title.addWidget(status, 1)
        layout.addLayout(title)
        layout.addWidget(_explainer(explanation, panel))
        return scroll, layout

    def _setup_page(self):
        self.setup_status = _value(Text.NO_SELECTION)
        self.setup_status.setTextFormat(Qt.TextFormat.PlainText)
        page, layout = self._page(Text.SETUP_HEADING, Text.SETUP_INTRO, self.setup_status)
        self.setup_activity = QProgressBar()
        self.setup_activity.setRange(0, 0)
        self.setup_activity.hide()
        layout.addWidget(self.setup_activity)
        self.recording_tabs = QTabWidget(page)
        self.recording_tabs.addTab(self._inventory_tab(), icon("audio"), 'Recording inventory')
        self.partition_page = QWidget(self.recording_tabs)
        self.partition_layout = QVBoxLayout(self.partition_page)
        self.partition_status = _explainer('Select a recording source first.', self.partition_page)
        self.partition_status.setTextFormat(Qt.TextFormat.PlainText)
        self.partition_layout.addWidget(self.partition_status)
        self.partition_layout.addStretch()
        self.recording_tabs.addTab(self.partition_page, icon("layers"), 'Partitions')
        self.recording_tabs.currentChanged.connect(self._recording_tab_changed)
        layout.addWidget(self.recording_tabs, 1)
        return page

    def _inventory_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(9)
        form = QFormLayout()
        self.source_kind = QComboBox()
        self.source_kind.addItem('CARACAL data', 'caracal_streamer')
        self.source_kind.addItem('Generic audio', 'generic_audio_source')
        source_row = QHBoxLayout()
        source_row.addWidget(self.source_kind)
        source_row.addSpacing(6)
        self.source_guidance = _explainer(Text.FOLDER_GUIDANCE, page)
        source_row.addWidget(self.source_guidance, 1)
        form.addRow('Source type', source_row)
        self.data_path = QLineEdit()
        self.data_path.setObjectName("guided_data_path")
        self.data_path.setPlaceholderText("Select a source…")
        data_row = QHBoxLayout()
        data_row.addWidget(self.data_path, 1)
        self.browse_folder_button = _button('Browse folder…', self._browse_data, 'folder')
        self.browse_file_button = _button('Browse file…', self._browse_audio_file, 'file')
        self.setup_refresh_button = _button('Refresh', self._refresh_setup, 'refresh')
        self.setup_refresh_button.setToolTip('Rediscover audio and metadata only; embedding checks are deferred.')
        for button in (self.browse_folder_button, self.browse_file_button, self.setup_refresh_button):
            data_row.addWidget(button)
        form.addRow('Source path', data_row)
        layout.addLayout(form)

        self.recording_inspector = RecordingInspector(page)
        self.recording_inspector.preview_requested.connect(self._listen_to_recording)
        layout.addWidget(self.recording_inspector, 1)
        actions = QHBoxLayout()
        self.pipeline_settings_button = _button('Pipeline settings', lambda: self.pipeline_settings_requested.emit(), 'settings')
        actions.addWidget(self.pipeline_settings_button)
        actions.addSpacing(6)
        actions.addWidget(_explainer(Text.ORIGINALS, page), 1)
        self.setup_model_status = _value("")
        actions.addWidget(self.setup_model_status)
        layout.addLayout(actions)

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
        model_row.addWidget(_button(Text.BROWSE, self._browse_model, 'folder'))
        model_form.addRow(Text.EMBEDDING_MODEL, model_row)
        advanced_layout.addWidget(model_panel)
        model_panel.hide()
        self.advanced_settings.toggled.connect(model_panel.setVisible)
        layout.addWidget(self.advanced_settings)
        return page

    def _embeddings_page(self):
        self.embedding_status = _value(Text.CHECKING_EMBEDDINGS)
        intro = " ".join((Text.PREPARE_INTRO, Text.EMBEDDING_EXPLANATION))
        page, layout = self._page(Text.PREPARE_HEADING, intro, self.embedding_status)
        layout.addWidget(_explainer(" ".join((Text.PARTIAL_ALLOWED, Text.AUTO_SAVE,
                                              Text.RESUMABLE)), page))
        self.embedding_status.setToolTip(
            "Recording metadata is checked before cached embedding coverage is calculated.")
        self.embedding_progress = QProgressBar()
        self.embedding_progress.setObjectName("guided_embedding_progress")
        self.embedding_progress.setRange(0, 1000)
        layout.addWidget(self.embedding_progress)
        self.embedding_progress_note = _explainer(
            "Coverage for the whole project, including previously prepared chunks. "
            "Missing or skipped recordings may prevent reaching 100%.", page,
        )
        layout.addWidget(self.embedding_progress_note)
        statistics = QWidget()
        statistics.setObjectName("embedding_statistics")
        grid = QGridLayout(statistics)
        grid.setContentsMargins(14, 8, 14, 8)
        grid.setVerticalSpacing(2)
        self.embedding_audio = _value()
        self.embedding_total = _value()
        self.embedding_remaining = _value()
        self.embedding_eta = _value()
        fields = ((Text.TOTAL_AUDIO, self.embedding_total),
                  (Text.PREPARED_AUDIO, self.embedding_audio),
                  (Text.REMAINING_AUDIO, self.embedding_remaining),
                  (Text.ETA, self.embedding_eta))
        for column, (caption, value) in enumerate(fields):
            title = QLabel(caption)
            title.setObjectName("stat_caption")
            value.setObjectName("stat_value")
            grid.addWidget(title, 0, column)
            grid.addWidget(value, 1, column)
            grid.setColumnStretch(column, 1)
        layout.addWidget(statistics)
        self.embedding_scope = QComboBox()
        self.embedding_scope.setObjectName('embedding_scope')
        self.embedding_scope.addItem('All data', 'all')
        self._embedding_catalog = None
        self._embedding_run_scope = None
        scope_row = QHBoxLayout()
        scope_row.addWidget(QLabel('Create embeddings for'))
        self.embedding_scope.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.embedding_scope.setMinimumContentsLength(10)
        scope_row.addWidget(self.embedding_scope, 1)
        layout.addLayout(scope_row)
        controls = QHBoxLayout()
        self.embedding_start = _button(Text.PREPARE_RECORDINGS, self._start_embeddings, 'play', primary=True)
        self.embedding_stop = _button(Text.STOP_PROCESSING, self.pipeline.stop, 'stop')
        controls.addWidget(self.embedding_start)
        controls.addWidget(self.embedding_stop)
        self.refresh_inventory_button = _button("Refresh recording inventory", self._refresh_inventory, 'refresh')
        self.refresh_inventory_button.setToolTip("Re-read recording logs and verify audio contents again.")
        scope_row.addWidget(self.refresh_inventory_button)
        self.embedding_database_button = QPushButton(icon('database'), 'Embedding database…')
        menu = QMenu(self.embedding_database_button)
        menu.addAction(icon('folder'), 'Use existing database…', self._choose_embedding_database)
        menu.addAction(icon('plus'), 'Create database…', self._create_embedding_database)
        menu.addAction(
            icon('database'), 'Use default database', lambda: self._change_embedding_database('cache/embeddings'))
        menu.addSeparator()
        menu.addAction(icon('import'), 'Import embeddings…', lambda: self._transfer_embeddings('merge'))
        menu.addAction(icon('export'), 'Export database…', lambda: self._transfer_embeddings('export'))
        self.embedding_database_button.setMenu(menu)
        scope_row.addWidget(self.embedding_database_button)
        self.cancel_transfer_button = _button('Cancel transfer', self._cancel_embedding_transfer, 'close')
        self.cancel_transfer_button.hide()
        controls.addWidget(self.cancel_transfer_button)
        controls.addStretch()
        layout.addLayout(controls)
        self.embedding_graph = PreparationProgressPlot(page)
        layout.addWidget(self.embedding_graph, 1)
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
        self.embedding_error_button = _button(Text.VIEW_ERROR, lambda: self.embedding_error.show(), 'file')
        self.embedding_error_button.hide()
        layout.addWidget(self.embedding_error_button)
        layout.addWidget(self.embedding_error)
        return page

    def _training_page(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        heading = QHBoxLayout()
        self.classifier_name = _value('No classifier selected')
        self.classifier_name.setTextFormat(Qt.TextFormat.PlainText)
        self.classifier_name.setObjectName("page_heading")
        heading.addWidget(self.classifier_name, 1)
        self.training_status = _value()
        self.training_status.setObjectName("guided_explanation")
        self.training_status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        heading.addWidget(self.training_status, 1)
        layout.addLayout(heading)
        classifier_row = QHBoxLayout()
        self.new_classifier_button = _button('New classifier…', self._new_classifier, 'plus')
        classifier_row.addWidget(self.new_classifier_button)
        self.resume_classifier_button = _button('Switch classifier…', self._resume_classifier, 'switch')
        classifier_row.addWidget(self.resume_classifier_button)
        self.publish_classifier_button = _button('Save to model library…', self._publish_classifier, 'save')
        classifier_row.addWidget(self.publish_classifier_button)
        self.classifier_settings_button = QPushButton(icon("settings"), "Settings")
        classifier_menu = QMenu(self.classifier_settings_button)
        self.configure_classifier_action = classifier_menu.addAction(
            icon('settings'), "Classifier settings…", lambda: self._configure_classifier(False))
        self.browse_targets_action = classifier_menu.addAction(
            icon('check'), 'Browse target examples…', lambda: self._browse_examples(True))
        self.browse_others_action = classifier_menu.addAction(
            icon('close'), 'Browse other examples…', lambda: self._browse_examples(False))
        self.manage_imports_action = classifier_menu.addAction(
            icon('audio'), 'Manage imported audio…', lambda: self._configure_classifier(True))
        classifier_menu.addAction(icon('trash'), "Delete from project…", self._delete_classifier)
        self.classifier_settings_button.setMenu(classifier_menu)
        self.data_button = _button('Training data…', self._choose_classifier_data, 'layers')
        classifier_row.addWidget(self.data_button)
        classifier_row.addWidget(self.classifier_settings_button)
        layout.addLayout(classifier_row)
        self.refine_classifier_button = _button('Create training copy here', self._refine_classifier, 'copy')
        self.refine_classifier_button.hide()
        self.learning_dashboard = LearningDashboard()
        self.learning_dashboard.runs.requested.connect(self._select_training_run)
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
            next_round=self._start_learning,
            review=self._open_review,
            parent=page,
        )
        chunks = self.learning_dashboard.confidence.chunks
        chunks.browse.connect(self._browse_confidence)
        chunks.selection_changed.connect(self._update_review_button)
        self.active_learning.confidence_ready.connect(self._confidence_ready)
        self.learning_dashboard.tabs.currentChanged.connect(self.schedule_refresh)
        layout.addWidget(self.learning_controls)
        for widget in (self.refine_classifier_button, self.training_prepare_progress, self.training_prepare_timing,
                       self.training_round, self.training_round_progress, self.training_round_timing):
            self.learning_controls.layout().addWidget(widget)
        layout.addWidget(self.learning_dashboard, 1)
        # Keep the heading and actions at the top when no classifier is selected.
        layout.addStretch(0)
        return page

    def _detections_page(self):
        # The detection view has one owner for the lifetime of this project.
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        self.detection_coverage_warning = _explainer(Text.COVERAGE_WARNING, page)
        layout.addWidget(self.detection_coverage_warning)
        self.detections_host = QScrollArea(page)
        self.detections_host.setFrameShape(QScrollArea.Shape.NoFrame)
        self.detections_host.setWidgetResizable(True)
        self.detections_host.setWidget(self.detections_view)
        layout.addWidget(self.detections_host, 1)
        return page

    def _setup_inputs(self):
        return self.data_path.text().strip(), self.model_path.text().strip(), self.source_kind.currentData()

    def embedding_check(self):
        """Snapshot the current model and project settings on the GUI thread."""
        from src.ONNXRuntimeDiagnostics import EmbeddingCheck
        from src.PipelineDefinitions import DEFAULT_EMBEDDING_PIPELINE

        definition = self.pipeline.pipeline_definitions.get(
            PipelineController.GUIDED_PIPELINE_NAME, DEFAULT_EMBEDDING_PIPELINE)
        return EmbeddingCheck.from_pipeline(definition, self.model_path.text().strip())

    def _configured_inputs(self):
        definition = self.pipeline.pipeline_definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        if definition is None:
            return None
        source = definition.stages[0]
        key = 'rootpath' if source.stage_type == 'caracal_streamer' else 'path'
        model = next((stage.parameters.get('model_path') for stage in definition.stages
                      if stage.stage_type == 'embeddings_creator'), None)
        return source.parameters.get(key), model, source.stage_type

    def _source_changed(self, *_):
        self._queue_setup_check()

    def _refresh_setup(self):
        if not self.data_path.text().strip() or not self._can_configure() or self._analysis_busy():
            return
        self._restore_step = None
        self._queue_setup_check(refresh=True, defer_coverage=True)
        self.refresh()

    def _check_for_inspector_action(self, action):
        """Identify audio only when an operation actually needs chunk identities."""
        if not self._setup_committed() or self._coverage_pending:
            return
        definition = self.pipeline.pipeline_definitions[PipelineController.GUIDED_PIPELINE_NAME]
        self._request_coverage(definition)
        self._after_coverage = action
        self.refresh()

    def _listen_to_recording(self, recording_id):
        context = self.recording_context
        if context is None and self._defer_coverage and not self.is_busy:
            # Unidentified inspector rows carry event IDs, not chunk identities.
            def preview():
                row = next((row for row in self.recording_inspector.model.snapshot.recordings
                            if row.event_id == recording_id), None)
                if row is not None and row.preview_id:
                    self._listen_to_recording(row.preview_id)
            self._check_for_inspector_action(preview)
            return
        if (self._preview_recording is not None and self._setup_committed() and context is not None
                and recording_id in context.packets and not self.is_busy):
            self._preview_recording(context.space, EmbeddingRef(recording_id, 0))

    def _clear_partition_panel(self):
        panel, self._partition_panel = self._partition_panel, None
        if panel is not None:
            panel.end_review()
            self.partition_layout.removeWidget(panel)
            panel.hide()
            panel.deleteLater()

    @Slot(int)
    def _recording_tab_changed(self, index):
        if index == 0:
            self._clear_partition_panel()
            return
        inspector = self.recording_inspector
        self._partition_selected_events = frozenset(
            record.event_id for index in inspector.tree.selectionModel().selectedRows(0)
            if (record := inspector.model.recording(index)))
        if self._setup_ready() and not self.is_busy:
            if not self._setup_committed() and not self.commit_setup():
                self.recording_tabs.setCurrentIndex(0)
                return
            if (self._setup_committed() and self.recording_context is None
                    and not self._coverage_pending):
                definition = self.pipeline.pipeline_definitions[PipelineController.GUIDED_PIPELINE_NAME]
                self._request_coverage(definition)
        self.refresh()

    def _refresh_partition_tab(self):
        if self.pages.currentIndex() != 0 or self.recording_tabs.currentIndex() != 1:
            self._clear_partition_panel()
            return
        context = self.recording_context
        model = self.active_learning.model
        catalog = model.partitions
        panel = self._partition_panel
        if (panel is not None and panel.context is context and panel.catalog == catalog
                and panel.classifiers == model.classifier_definitions and self._setup_committed()):
            panel.setEnabled(not self.is_busy and not self._coverage_pending)
            return
        self._clear_partition_panel()
        status = self.partition_status
        status.show()
        if not self._setup_ready():
            status.setText('Select a recording source first.')
            return
        if self._coverage_pending:
            status.setText('Checking recording identities…')
            return
        if not self._setup_committed() or context is None:
            status.setText('Recording identities are unavailable. Return to Recording inventory and reopen Partitions.')
            return
        if self.is_busy:
            status.setText('Wait for the current operation to finish.')
            return
        try:
            catalog.validate_context(context)
        except ValueError as exc:
            status.setText(str(exc))
            return
        from src.PartitionDialog import PartitionPanel
        selected = frozenset(record.preview_id for record in self.recording_inspector.model.snapshot.recordings
                             if record.event_id in self._partition_selected_events and record.preview_id)
        def can_edit():
            return (not self.is_busy and self.recording_context is context and self._setup_committed()
                    and self.pages.currentIndex() == 0 and self.recording_tabs.currentIndex() == 1)
        def update(previous, updated):
            model = self.active_learning.model
            if not can_edit() or model.partitions != previous:
                raise ValueError('The project changed. Return to Recording inventory and open Partitions again.')
            previous.validate_update(updated, model.classifier_definitions)
            model.partitions = updated
            self.detections.metadata.set_partitions(updated)
            self.detections.set_recording_context(context)
            self.schedule_refresh()
        self._partition_panel = PartitionPanel(catalog=catalog, context=context, selected=selected,
            classifiers=model.classifier_definitions, update=update,
            preview=self._preview_recording, can_edit=can_edit, player=self._review_view,
            parent=self.partition_page)
        status.hide()
        self.partition_layout.insertWidget(0, self._partition_panel, 1)

    def _choose_classifier_data(self):
        from src.PartitionDialog import ClassifierDataDialog
        model = self.active_learning.model
        item = model.selected_classifier
        if not self._library_idle() or item is None:
            return
        dialog = ClassifierDataDialog(model.partitions, item, self.recording_context, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if (not self._library_idle() or model.selected_classifier is not item
                or model.partitions is not dialog.catalog or self.recording_context is not dialog.context):
            QMessageBox.warning(self, 'Training data', 'The project changed. Reopen the selection.')
            return
        model.partitions = dialog.result_catalog
        self.refresh()

    def _refresh_inspector_controls(self, busy):
        idle = not busy and not self._analysis_busy() and self._learning is None
        generic = self.source_kind.currentData() == 'generic_audio_source'
        self.source_guidance.setText('Choose one audio file or a folder of audio files.' if generic else Text.FOLDER_GUIDANCE)
        self.source_kind.setEnabled(idle)
        self.data_path.setEnabled(idle)
        self.model_path.setEnabled(idle)
        self.browse_folder_button.setEnabled(idle)
        self.browse_file_button.setEnabled(idle and generic)
        self.setup_refresh_button.setEnabled(idle and bool(self.data_path.text().strip()) and not self._coverage_pending and self._setup_worker is None)
        self.pipeline_settings_button.setEnabled(idle and self._setup_committed())
        self._refresh_partition_tab()
        self.recording_inspector.set_preview_allowed(
            idle and self._setup_committed() and not self._coverage_pending
            and (self.recording_context is not None or self._defer_coverage)
            and self._preview_recording is not None,
            allow_unidentified=self._defer_coverage)

    def _setup_ready(self):
        result = self._setup_result
        return (result is not None and result.ready
                and (result.root, result.model, result.source_kind) == self._setup_inputs())

    def _setup_committed(self):
        return self._setup_ready() and self._configured_inputs() == self._setup_inputs()

    def _can_configure(self):
        return self.pipeline.model.status not in _ACTIVE_RUN

    def _queue_setup_check(self, *_args, refresh=False, defer_coverage=False):
        self.recording_tabs.setCurrentIndex(0)
        self._setup_generation += 1
        if self._setup_worker is not None:
            self._setup_worker.cancelled.set()
        self._setup_refresh_requested = refresh
        self._defer_coverage = defer_coverage
        self._setup_progress = None
        self._invalidate_coverage()
        self._inventory_packets = None
        self.recording_inspector.replace(InventoryInspection())
        self._setup_result = None
        self._setup_pending = True
        root, _, _ = self._setup_inputs()
        self.setup_status.setText("Discovering recordings…" if root else Text.NO_SELECTION)
        self.setup_activity.setRange(0, 0)
        self.setup_activity.setVisible(bool(root) and self._coverage_enabled)
        self.setup_model_status.clear()
        if self._coverage_enabled:
            self._setup_timer.start()
        self._refresh_navigation()
        self._refresh_inspector_controls(self.pipeline.is_busy)

    def _start_setup_check(self):
        # At most one filesystem scan per view. A later edit replaces the
        # queued request; older results never enable Continue.
        if not self._coverage_enabled or self._setup_worker is not None or not self._setup_pending:
            return
        self._setup_pending = False
        source = self._last_definition.stages[0] if self._last_definition else None
        recursive = bool(source and source.stage_type == 'generic_audio_source' and source.parameters.get('recursive'))
        worker = _SetupWorker(self._setup_generation, *self._setup_inputs(),
                              cache=self.pipeline.pipeline_factory.recording_inventory_cache,
                              recursive=recursive, refresh=self._setup_refresh_requested)
        worker.signals.progress.connect(self._setup_advanced, Qt.ConnectionType.QueuedConnection)
        worker.signals.finished.connect(self._finish_setup_check, Qt.ConnectionType.QueuedConnection)
        self._setup_worker = worker
        self._worker_pool.start(worker)

    @Slot(int, object)
    def _setup_advanced(self, generation, progress):
        if generation != self._setup_generation or not self._coverage_enabled:
            return
        self._setup_progress = progress
        self.setup_status.setText(progress.status)
        self.schedule_progress_refresh()
        if progress.total:
            self.setup_activity.setRange(0, progress.total)
            self.setup_activity.setValue(progress.completed)
        else:
            self.setup_activity.setRange(0, 0)

    @Slot(int, object)
    def _finish_setup_check(self, generation, result):
        self._setup_worker = None
        if not self._coverage_enabled:
            return
        if generation == self._setup_generation:
            self._setup_progress = None
            self.setup_activity.hide()
            self._setup_result = result
            self._inventory_packets = result.packets if result.ready else None
            self.recording_inspector.replace(result.inspection)
            if result.error:
                message = result.error
            elif not result.root:
                message = Text.NO_SELECTION
            elif not result.folder_accessible:
                message = "The selected source could not be found or accessed."
            elif result.session_count:
                message = f"{result.session_count:,} recordings discovered."
            else:
                message = "No recordings were discovered in this source."
            if result.missing_count:
                message += "\n" + Text.MISSING_SYSLOGS.format(count=result.missing_count)
            self.setup_status.setText(message)
            self.setup_model_status.setText(Text.MODEL_READY if result.model_exists else Text.MODEL_MISSING)
            if not result.model_exists:
                self.advanced_settings.setChecked(True)
            if not self._setup_committed() and self.pages.currentIndex() > 0:
                self.pages.setCurrentIndex(0)
            elif self._setup_committed() and self._setup_refresh_requested and not self._defer_coverage:
                # The preflight has already refreshed the logs. Reuse its packets
                # but resample audio fingerprints for an explicit refresh.
                self._request_coverage(self.pipeline.pipeline_definitions[PipelineController.GUIDED_PIPELINE_NAME],
                                       refresh_inventory=True)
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
        self._after_coverage = None
        self._clear_partition_panel()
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

    def _embedding_database_idle(self):
        return (self._setup_committed() and not self.pipeline.is_busy
                and not self._analysis_busy() and self._learning is None
                and not self._coverage_pending)

    def _choose_embedding_database(self):
        if not self._embedding_database_idle():
            return
        filename, _ = QFileDialog.getOpenFileName(self, 'Use embedding database', '',
                                                 'Embedding databases (*.sqlite3 *.sqlite *.db)')
        if filename:
            self._change_embedding_database(filename)

    def _create_embedding_database(self):
        if not self._embedding_database_idle():
            return
        filename, _ = QFileDialog.getSaveFileName(self, 'Create embedding database',
                                                 'embeddings.sqlite3', 'Embedding databases (*.sqlite3)')
        if filename:
            if not filename.lower().endswith('.sqlite3'):
                filename += '.sqlite3'
            # Selecting a location never truncates an existing database.
            self._change_embedding_database(filename)

    def _change_embedding_database(self, location):
        if not self._embedding_database_idle():
            return
        try:
            self.pipeline.set_embedding_database(location)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, 'Could not select embedding database', str(exc))
        self.refresh()

    def _transfer_embeddings(self, operation):
        if not self._embedding_database_idle():
            return
        if operation == 'merge':
            filename, _ = QFileDialog.getOpenFileName(self, 'Import embeddings', '',
                                                     'Embedding databases (*.sqlite3 *.sqlite *.db)')
        else:
            filename, _ = QFileDialog.getSaveFileName(self, 'Export embedding database',
                                                     'embeddings.sqlite3', 'Embedding databases (*.sqlite3)')
            if filename and not filename.lower().endswith('.sqlite3'):
                filename += '.sqlite3'
        if not filename or not self._embedding_database_idle():
            return
        definition = self.pipeline.pipeline_definitions[PipelineController.GUIDED_PIPELINE_NAME]
        location = next(stage.parameters.get('cache_directory', 'cache/embeddings')
                        for stage in definition.stages if stage.stage_type == 'embedding_cache_loader')
        worker = _EmbeddingTransferWorker(location, operation, filename)
        worker.signals.finished.connect(self._embedding_transfer_finished, Qt.ConnectionType.QueuedConnection)
        worker.signals.progress.connect(self._embedding_transfer_advanced, Qt.ConnectionType.QueuedConnection)
        self._transfer_progress = PreparationProgress('Starting embedding transfer')
        self._embedding_transfer = worker
        self._worker_pool.start(worker)
        self.refresh()

    @Slot()
    def _cancel_embedding_transfer(self):
        if self._embedding_transfer is not None:
            self._embedding_transfer.cancelled.set()
            self._transfer_progress = PreparationProgress('Cancelling embedding transfer')
            self.refresh()

    @Slot(int, object)
    def _embedding_transfer_advanced(self, _number, state):
        if self._embedding_transfer is not None and not self._embedding_transfer.cancelled.is_set():
            self._transfer_progress = state
            self.schedule_progress_refresh()

    @Slot(int, object)
    def _embedding_transfer_finished(self, _number, result):
        worker, self._embedding_transfer = self._embedding_transfer, None
        self._transfer_progress = None
        if not self._coverage_enabled:
            return
        ok, message = result
        if ok and worker is not None and worker.operation == 'merge':
            self._invalidate_coverage()
        self.refresh()
        if ok is not False:
            QMessageBox.information(self, 'Embedding database', message)
        else:
            QMessageBox.warning(self, 'Embedding database', message)

    def _refresh_inventory(self):
        if (not self._setup_committed() or self._analysis_busy() or not self._can_configure()
                or self._coverage_pending):
            return
        # The separate preparation-page action still explicitly verifies audio.
        self._queue_setup_check(refresh=True)
        self.refresh()

    def _request_coverage(self, definition, *, refresh_inventory=False):
        self._invalidate_coverage()
        self._defer_coverage = False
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
                                 refresh_inventory=self._refresh_inventory_requested,
                                 packets=self._inventory_packets)
        self._refresh_inventory_requested = False
        self._inventory_packets = None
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
        action, self._after_coverage = self._after_coverage, None
        started = perf_counter()
        print("Preparation UI: applying inventory snapshot", flush=True)
        if isinstance(result, tuple) and isinstance(result[0], Coverage):
            self._coverage, self.recording_context, inspection = result
            self.recording_inspector.replace(inspection)
            self.recording_context_changed.emit(self.recording_context)
        else:
            self._coverage_error = str(result)
        self.refresh()
        print(f"Preparation UI: snapshot applied in {perf_counter() - started:.3f}s", flush=True)
        if (action is not None and generation == self._coverage_generation
                and self.recording_context is not None
                and self.pages.currentIndex() == 0 and self._setup_committed() and not self.is_busy):
            action()

    def _analysis_busy(self):
        return (self.active_learning.is_busy or self.detections.is_busy
                or self._embedding_transfer is not None)

    def _refresh_navigation(self):
        index = self.pages.currentIndex()
        committed = self._setup_committed()
        run = self.pipeline.model
        busy = run.status in _ACTIVE_RUN
        coverage = self._coverage_now()
        has_audio = coverage is not None and coverage.chunks > 0
        self.step_progress.setText(Text.STEP_PROGRESS.format(current=index + 1, total=self.pages.count()))
        learning = self._learning is not None or self._analysis_busy()
        self.back_button.setEnabled(index > 0 and not busy and not learning)
        self.next_button.setVisible(index < 2)
        if index == 0:
            enabled = not busy and self._setup_ready() and (committed or self._can_configure())
        elif index == 1:
            enabled = committed and has_audio and not busy and not self._coverage_pending
        else:
            enabled = committed and has_audio and not busy
        self.next_button.setEnabled(enabled and not learning)
        for step, button in enumerate(self.step_buttons):
            button.setEnabled(step == index or (not busy and not learning and (step == 0 or
                              (committed and (step == 1 or has_audio)))))
            button.setChecked(step == index)

    def _advance(self):
        if not self.next_button.isEnabled() or self.pipeline.model.status in _ACTIVE_RUN:
            return
        self._restore_step = None
        index = self.pages.currentIndex()
        if index == 0:
            if self._save_setup():
                self.go_to(1)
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
            self, "Select recording folder", self.data_path.text() or str(Path.home())
        )
        if chosen:
            if chosen == self.data_path.text():
                self._queue_setup_check()
            else:
                self.data_path.setText(chosen)
            self.commit_setup()

    def _browse_audio_file(self):
        chosen, _ = QFileDialog.getOpenFileName(self, 'Select audio file', self.data_path.text(),
                                               'Audio files (*.wav *.wave *.flac *.mp3 *.ogg *.opus *.aif *.aiff *.au *.caf);;All files (*)')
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
        root, model, kind = configured if configured is not None else ("", DEFAULT_MODEL_PATH, "caracal_streamer")
        self.source_kind.setCurrentIndex(max(0, self.source_kind.findData(kind)))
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
        root, model, kind = self._setup_inputs()
        configured = self._configured_inputs()
        if configured == (root, model, kind) or self._loaded_inputs == (root, model, kind):
            return True  # No pending edit; preserve custom pipeline settings.
        if not self._can_configure() or self._analysis_busy():
            return False
        if old is not None:
            if configured != (root, model, kind):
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
            name = self.pipeline.configure_guided_pipeline(root, model, source_kind=kind)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Could not save setup", str(exc))
            self.setup_status.setText(str(exc))
            return False
        self._last_definition = self.pipeline.pipeline_definitions[name].copy()
        self._loaded_inputs = self._setup_inputs()
        self._invalidate_coverage()
        self.refresh()
        return True

    def _refresh_embedding_scope(self, busy):
        catalog = self.active_learning.model.partitions
        self.embedding_scope.setEnabled(not busy and not self._analysis_busy())
        if self._embedding_catalog is catalog:
            return
        self._embedding_catalog = catalog
        previous = self.embedding_scope.currentData()
        self.embedding_scope.clear()
        for key, title in catalog.scan_choices():
            if key == 'test' and not catalog.tests:
                continue
            self.embedding_scope.addItem(title, key)
        self.embedding_scope.setCurrentIndex(max(0, self.embedding_scope.findData(previous)))

    def _start_embeddings(self):
        name = PipelineController.GUIDED_PIPELINE_NAME
        if not self._setup_committed():
            self.go_to(0)
            return
        if self._analysis_busy() or self.pipeline.model.status in _ACTIVE_RUN:
            return
        catalog = self.active_learning.model.partitions
        if catalog is not self._embedding_catalog:
            self._refresh_embedding_scope(False)
            return
        key = self.embedding_scope.currentData()
        selection_factory = None
        self._embedding_run_scope = None
        if key != 'all':
            selection_factory = partial(catalog.scan_selection, scope=key)
            self._embedding_run_scope = self.embedding_scope.currentText()
        self.pipeline.select_pipeline(name)
        self.embedding_graph.begin()
        self.pipeline.start(incremental=True, selection_factory=selection_factory)
        self.refresh()

    def _resume_classifier(self):
        if not self._library_idle():
            return
        definitions = self.active_learning.model.classifier_definitions
        if not definitions:
            return
        dialog = QInputDialog(self)
        dialog.setWindowTitle('Switch project classifier')
        dialog.setLabelText('Classifier in this project')
        dialog.setOption(QInputDialog.InputDialogOption.UseListViewForComboBoxItems)
        dialog.setComboBoxItems([item.name for item in definitions])
        dialog.setComboBoxEditable(False)
        selected = self.active_learning.model.selected_classifier
        if selected is not None:
            dialog.setTextValue(selected.name)
        if dialog.exec() != QDialog.DialogCode.Accepted or not self._library_idle():
            return
        item = next((item for item in definitions if item.name == dialog.textValue()), None)
        if item is not None and item in self.active_learning.model.classifier_definitions:
            if self._review_view is not None:
                self._review_view.close()
            self._learning_message = ''
            self.active_learning.select_classifier(item.classifier_id)
            self.refresh()

    def _new_classifier(self):
        _, available, _, _ = self._learning_action_state()
        if not available or not self._library_idle() or self.recording_context is None:
            return
        try:
            self.active_learning.browse_model_library()
        except Exception as exc:
            QMessageBox.warning(self, 'Could not read model library', str(exc))
        self.refresh()

    @Slot(object)
    def _show_new_classifier(self, entries):
        if not self._coverage_enabled or self.pages.currentIndex() != 2:
            return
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
        context = self.recording_context
        try:
            existing = controller.model.classifier_definitions
            dialog = NewClassifierDialog(
                importer=partial(import_audio, controller.pipeline_factory, definition.copy(), None),
                budget=MAX_CLASSIFIER_BYTES, existing_names=tuple(item.name for item in existing),
                library_entries=entries, parent=self,
            )
            if not dialog.exec():
                return
            if (not self._coverage_enabled or not self._library_idle()
                    or self.recording_context is not context
                    or definition != self.pipeline.pipeline_definitions.get(name)
                    or existing != controller.model.classifier_definitions):
                raise ValueError('The project changed while creating the classifier. Please try again.')
            if self._review_view is not None:
                self._review_view.close()
            if dialog.model_source is not None:
                controller.add_shared_model(dialog.model_source, working_name=dialog.result_name)
            elif dialog.random_start:
                controller.create_classifier_random(dialog.result_name, name)
            else:
                controller.create_classifier_from_audio(dialog.result_name, name, dialog.imported_examples)
            self._learning_message = ''
        except Exception as exc:
            QMessageBox.warning(self, 'Could not create classifier', str(exc))
        self.refresh()

    def _select_training_run(self, number):
        controller = self.active_learning
        item = controller.model.selected_classifier
        if item is None or not self._library_idle() or number == item.current_training_run:
            return
        store = controller.classifier_store
        revision = dict(store.training_runs(item)).get(number)
        if revision is None:
            return
        branch = number in item.training_parents.values()
        name = run_name(number)
        message = (f"Training again from {name} will start a new branch."
                   if branch else f"Continue from {name} on this branch?")
        message += ("\n\nAll labels and saved runs will be kept. The plots will follow "
                    "the selected path. The current review batch will be cleared.")
        answer = QMessageBox.question(self, "Start a new branch?" if branch else "Switch runs?",
            message, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if (answer == QMessageBox.StandardButton.Yes and self._library_idle()
                and item is controller.model.selected_classifier):
            self.learning_dashboard.confidence.clear_range()
            controller.select_training_run(revision, run_number=number)

    def _library_idle(self):
        return self._learning is None and not self._analysis_busy() and not self.pipeline.is_busy

    def _publish_classifier(self):
        if not self._library_idle():
            return
        selected = self.active_learning.model.selected_classifier
        if selected is None:
            return
        name, accepted = QInputDialog.getText(self, 'Save to model library',
                                              'Model name', text=selected.name)
        if not accepted or not name.strip():
            return
        if not self._library_idle() or self.active_learning.model.selected_classifier != selected:
            return
        try:
            self.active_learning.publish_selected_classifier(name.strip())
        except Exception as exc:
            QMessageBox.warning(self, 'Could not save to model library', str(exc))
        self.refresh()

    @Slot(str)
    def _classifier_added(self, classifier_id):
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
            self.active_learning.create_refinement()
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
        saved = bool(selected and not model.library_operation_running
                     and self.active_learning.classifier_store.cached_model_revision(selected.classifier_id))
        matching = self.active_learning.can_train_here(selected)
        name = model.bound_pipeline_name or PipelineController.GUIDED_PIPELINE_NAME
        actions = learning_actions(model, busy=not available,
                                   compatible=matching,
                                   review_available=matching,
                                   can_prepare=name in self.pipeline.pipeline_definitions,
                                   saved=saved)
        return actions, available, saved, matching

    def _start_learning(self):
        model = self.active_learning.model
        actions, _, _, _ = self._learning_action_state()
        if actions.next_round is None:
            return
        name = model.bound_pipeline_name or PipelineController.GUIDED_PIPELINE_NAME
        if name not in self.pipeline.pipeline_definitions:
            QMessageBox.warning(self, 'Configure embeddings', 'The classifier’s embedding pipeline is unavailable.')
            return
        if model.review_unreviewed_count and self.active_learning.confidence_key is None:
            if QMessageBox.question(self, 'Replace review batch?',
                    'There are unreviewed examples. Start a new batch?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
        if self._review_view is not None:
            self._review_view.hide()
            self._review_view.stop_audio()
        self._learning_message = ''
        # The highlighted ranges belong to the displayed scores, never to
        # the predictions about to be produced by training.
        self.active_learning.cancel_confidence_request()
        self._confidence_key = None
        self.learning_dashboard.confidence.clear_range()
        self._learning = LearningSession(model.selected_classifier_id, train=actions.next_round == 'train')
        model.round_error = None
        model.error = None
        # Defer advancing until preparation has been requested. State signals
        # emitted during selection are coalesced by the event loop.
        if not model.is_ready:
            self.active_learning.select_pipeline(name)
            self.active_learning.prepare_selected_pipeline()
        self.schedule_refresh()

    def _update_review_button(self):
        plot = self.learning_dashboard.confidence
        if self.active_learning.confidence_key is not None:
            enabled = bool(plot.chunks.selection) and self._can_review_confidence()
        else:
            enabled = self._learning_action_state()[0].review
        self.learning_controls.render_review(selected=bool(plot.selected_bins), enabled=enabled)

    def _open_review(self):
        if self.active_learning.confidence_key is not None:
            self._sample_confidence()
            return
        actions, _, _, _ = self._learning_action_state()
        if not actions.review:
            return
        self._learning_message = ''
        self._quick_review()
        self.refresh()

    def _sync_confidence(self):
        dashboard = self.learning_dashboard
        plot = dashboard.confidence
        plot.setEnabled(self._library_idle())
        controller = self.active_learning
        key = controller.confidence_key
        if self._confidence_key == key and key is not None:
            return
        if self._confidence_key is not None:
            controller.cancel_confidence_request()
            self._confidence_key = None
        if key is None:
            plot.chunks.reset('No scores yet.')
        elif not controller.can_train_here(controller.model.selected_classifier):
            plot.chunks.reset('Prepare the matching recordings to browse these chunks.')
        elif self._library_idle() and dashboard.tabs.currentWidget() is plot:
            self._confidence_key = key
            plot.chunks.reset('Loading chunk scores…')
            controller.request_confidence_scores()

    def _confidence_ready(self, scores, error):
        if self._confidence_key is None or self._confidence_key != self.active_learning.confidence_key:
            return
        panel = self.learning_dashboard.confidence.chunks
        if error:
            panel.reset(error)
        else:
            panel.set_scores(scores, self.detections.metadata)

    def _can_review_confidence(self):
        return (self._library_idle() and self._confidence_key is not None
                and self._confidence_key == self.active_learning.confidence_key
                and self.active_learning.can_train_here(self.active_learning.model.selected_classifier))

    def _browse_confidence(self, rows, position):
        if self._can_review_confidence():
            self._quick_review(rows=rows, start=position)

    def _sample_confidence(self):
        plot = self.learning_dashboard.confidence
        rows = plot.chunks.selection
        if not self._can_review_confidence() or not rows:
            return
        item = self.active_learning.model.selected_classifier
        try:
            sample = rows.sample(item.active_learning_parameters.review_queue_size, item.label_for)
        except OSError as exc:
            QMessageBox.warning(self, 'Review sample', str(exc))
            return
        if sample:
            self._quick_review(rows=sample)
        else:
            plot.chunks.status.setText('All matching chunks are already labelled.')

    def _can_manage_examples(self):
        return self._library_idle() and self.active_learning.can_train_here(self.active_learning.model.selected_classifier)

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
                and guided != self._coverage_definition
                and (not self._defer_coverage or self.pages.currentIndex() > 0)):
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
        self._refresh_inspector_controls(busy)
        self._refresh_embedding_scope(busy)
        self.embedding_start.setEnabled(self._setup_committed() and not busy
                                        and not self._analysis_busy()
                                        and not self._coverage_pending and not complete)
        self.refresh_inventory_button.setEnabled(
            not busy and self._setup_committed() and not self._analysis_busy()
            and not self._coverage_pending)
        self.embedding_database_button.setEnabled(self._embedding_database_idle())
        self.cancel_transfer_button.setVisible(self._embedding_transfer is not None)
        self.cancel_transfer_button.setEnabled(self._embedding_transfer is not None
                                              and not self._embedding_transfer.cancelled.is_set())
        if guided is not None:
            location = next((stage.parameters.get('cache_directory', 'cache/embeddings')
                             for stage in guided.stages if stage.stage_type == 'embedding_cache_loader'), '')
            self.embedding_database_button.setToolTip('Default embedding database' if location == 'cache/embeddings' else location)
        self.embedding_stop.setEnabled(guided_run and run.status in {
            PipelineRunStatus.STARTING, PipelineRunStatus.RUNNING, PipelineRunStatus.PAUSED})
        error = self._coverage_error or (run.error if guided_run else None)
        preflight = None
        if self._embedding_transfer is not None:
            preflight = self._transfer_progress or PreparationProgress('Starting embedding transfer')
        elif (self._setup_pending or self._setup_worker is not None) and self.data_path.text().strip():
            preflight = self._setup_progress or PreparationProgress("Discovering recordings")
        elif self._coverage_pending:
            preflight = self._coverage_progress or PreparationProgress('Checking recording inventory')
        elif busy and guided_run and run.incremental and run.initial_coverage is None:
            preflight = run.preparation_progress or PreparationProgress('Loading processing configuration')
        if preflight is not None:
            status = preflight.status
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
        if self._embedding_run_scope and guided_run and run.incremental and not preflight and not error:
            if busy or run.status in (PipelineRunStatus.FINISHED, PipelineRunStatus.STOPPED):
                state = 'Finished' if run.status is PipelineRunStatus.FINISHED else status
                status = f'{state} · {self._embedding_run_scope} · {run.chunks_processed:,} new chunks'
        self.embedding_status.setText(status)
        if self._setup_committed():
            self.setup_activity.setVisible(preflight is not None)
            if preflight is not None:
                self.setup_status.setText(preflight.status)
                if preflight.total:
                    self.setup_activity.setRange(0, preflight.total)
                    self.setup_activity.setValue(preflight.completed)
                else:
                    self.setup_activity.setRange(0, 0)
            else:
                message = f'{len(self.recording_inspector.model.snapshot.recordings):,} recordings discovered.'
                if self._setup_result.missing_count:
                    message += '\n' + Text.MISSING_SYSLOGS.format(count=self._setup_result.missing_count)
                if self._coverage_error:
                    message += '\nCould not check embeddings. See preparation for details.'
                self.setup_status.setText(message)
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
            if preflight is None:
                self.embedding_progress.setRange(0, 1000)
                self.embedding_progress.setValue(percentage)
                self.embedding_progress.setFormat("%p%")
            self.embedding_total.setText(f"{coverage.total / 3600:.2f} h")
            self.embedding_audio.setText(f"{coverage.prepared / 3600:.2f} h")
            self.embedding_remaining.setText(f"{remaining / 3600:.2f} h")
            self.embedding_eta.setText("—" if self._embedding_run_scope and guided_run and run.incremental else
                                       f"{remaining / run.realtime_factor / 3600:.2f} h"
                                      if busy and guided_run and run.realtime_factor > 0
                                      else Text.CALCULATING if busy and guided_run else "—")
        else:
            if preflight is None:
                self.embedding_progress.setRange(0, 0 if busy else 1000)
                self.embedding_progress.setValue(0)
            for label in (self.embedding_total, self.embedding_audio, self.embedding_remaining, self.embedding_eta):
                label.setText("—")
        if preflight is not None:
            self.embedding_progress_note.setText('Progress for the current preparation operation.')
            if not preflight.total:
                self.embedding_progress.setRange(0, 0)
            else:
                self.embedding_progress.setRange(0, 1000)
                self.embedding_progress.setValue(round(1000 * preflight.completed / preflight.total))
                self.embedding_progress.setFormat('%p%')
            self.embedding_eta.setText(format_duration(preflight.remaining)
                                       if preflight.remaining is not None else Text.CALCULATING)
        else:
            self.embedding_progress_note.setText(
                'Coverage for the whole project, including previously prepared chunks. '
                'Missing or skipped recordings may prevent reaching 100%.')
        self.embedding_speed.setText(f"{run.realtime_factor:.2f}×" if guided_run else "—")
        self.embedding_elapsed.setText(format_duration(preflight.elapsed) if preflight is not None
                                       else f"{run.elapsed_seconds:.1f} s" if guided_run else "—")

        active = self.active_learning.model
        self.library_activity_label.setText(active.library_operation + '…')
        self.library_activity_label.setVisible(active.library_operation_running)
        self.library_activity_bar.setVisible(active.library_operation_running)
        selected = active.selected_classifier
        actions, available, saved, matching = self._learning_action_state()
        fitted = saved and not selected.weights_stale
        learning = self._learning is not None
        self.new_classifier_button.setEnabled(available and self.recording_context is not None)
        self.classifier_name.setText(selected.name if selected is not None else 'No classifier selected')
        self.resume_classifier_button.setEnabled(self._library_idle() and any(
            item.classifier_id != active.selected_classifier_id for item in active.classifier_definitions))
        self.publish_classifier_button.setEnabled(bool(fitted and selected.pipeline_signature and self._library_idle()))
        self.learning_controls.setVisible(selected is not None)
        self.learning_dashboard.setVisible(selected is not None)
        has_seed = selected is not None and (selected.positive_count > 0 or saved)
        self.learning_controls.render(actions, epochs=selected.classifier_parameters.epochs if selected else 0)
        self.classifier_settings_button.setEnabled(bool(selected and self._library_idle()))
        self.configure_classifier_action.setEnabled(self._can_manage_examples())
        self.data_button.setEnabled(bool(selected and self._library_idle()))
        can_refine = bool(fitted and self.active_learning.can_infer_here(selected) and self._library_idle())
        self.refine_classifier_button.setVisible(can_refine and not matching)
        for action in (self.browse_targets_action, self.browse_others_action, self.manage_imports_action):
            action.setEnabled(self._can_manage_examples())
        preparing = active.status is ActiveLearningStatus.PREPARING
        status_text = active.status.value
        if active.library_operation_running:
            status_text = active.library_operation + "…"
        elif learning:
            status_text = ('Preparing classifier…' if preparing else
                           'Training / finding examples…' if self._learning.train else 'Finding examples…')
        elif selected is not None and not matching:
            status_text = ('Ready for detections · create a training copy to refine'
                           if can_refine else 'Classifier requires a different prepared embedding pipeline.'
                           if not self.active_learning.can_infer_here(selected) else 'No current fitted weights available for these recordings.')
        elif selected is not None and selected.weights_stale:
            status_text = ('Retraining needed' if active.positive_label_count else
                           'Target examples needed before retraining')
        elif selected is None:
            status_text = 'Create a classifier to begin.'
        elif fitted:
            status_text = ('Model up to date' if active.positive_label_count else
                           'Starting model ready')
        elif self._learning_message:
            status_text = self._learning_message
        elif not has_seed:
            status_text = 'Untrained classifier · find and review random examples to identify a target.'
        self.training_status.setText(status_text + (f"\n{active.error}" if active.error else ""))
        self._render_training_progress(
            self.training_prepare_progress, self.training_prepare_timing,
            self._training_prepare_clock,
            (active.selected_classifier_id, preparing) if preparing else None,
        )
        if self.pages.currentIndex() == 2 and selected is not None:
            self.learning_dashboard.partition.setEnabled(not active.library_operation_running)
            store = self.active_learning.classifier_store
            self.learning_dashboard.runs.setEnabled(self._library_idle())
            self.learning_dashboard.render(active, available=dict(store.training_runs(selected)))
            self._sync_confidence()
            self._update_review_button()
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
        for label, status in zip(self.step_statuses, statuses):
            label.setText(status)
            label.setToolTip({"✓": "Complete", "◐": "Partially prepared"}.get(status, ""))

"""Controller for saved detection scans, paged browsing, and audio playback requests."""

from functools import partial
from threading import Event
from types import SimpleNamespace

from PySide6.QtCore import QObject, QSettings, Signal, Slot

from src.ActiveLearningModel import ActiveLearningStatus
from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier
from src.DetectionMetadata import DetectionMetadata
from src.DetectionExporter import (
    DetectionExporter, DetectionExportProgress,
)
from src.DetectionScanner import (
    DetectionScanProgress, DetectionScanner, fingerprint_classifier_state,
)
from src.DetectionStore import DetectionStore
from src.DetectionsModel import DetectionsModel, PAGE_SIZE
from src.DetectionsView import DetectionsView
from src.LatestJobRunner import LatestJobRunner
from src.PreparationProgress import PreparationProgress, PreparationReporter
from src.ApplicationIdentity import ORGANIZATION_NAME, SETTINGS_NAME, LEGACY_SETTINGS_IDENTITIES


class DetectionsController(QObject):
    """Own browsing and background scan orchestration, not audio playback."""

    # The composition root validates the embedding space before navigating.
    scan_availability_changed = Signal()
    open_detection_requested = Signal(object, object, bool)  # space, ref, explicit open
    training_examples_requested = Signal(str, object, object, object)

    def __init__(
        self, *, model: DetectionsModel, view: DetectionsView,
        store: DetectionStore, active_learning_model, classifier_store,
        parent=None, grouping_preference=None, grouping_gap=None,
        scan_corpus_job=None, scan_compatible=None,
    ):
        super().__init__(parent)
        self.model = model
        self.view = view
        self.store = store
        self.active_learning_model = active_learning_model
        self.classifier_store = classifier_store
        self.scan_corpus_job = scan_corpus_job
        self.scan_compatible = scan_compatible
        self.metadata = DetectionMetadata()
        self.recording_context = None
        self.view.set_scan_scopes(active_learning_model.partitions.scan_choices())
        self._available_classifiers = ()
        self._classifier_choices = ()
        self._historical_classifier_ids = self.store.cached_classifier_ids()
        self._verification_request_id = 0
        self._verifying = False
        self._scan_request_id = 0
        self._scan_cancel_event = None
        self._export_request_id = 0
        self._export_cancel_event = None
        self._exporting = False
        self._provenance_request_id = 0
        self._provenance_key = None
        self._model_state = "unknown"
        self._current_model_id = None
        self._runs = ()
        self._group_request_id = 0
        self._group_cancel_event = None
        self._page_groups = ()
        # Checked by default, but remember an explicit choice across launches.
        self._settings = QSettings(ORGANIZATION_NAME, SETTINGS_NAME)
        def setting_with_legacy(key, default, value_type):
            if self._settings.contains(key):
                return self._settings.value(key, type=value_type)
            for organization, application in LEGACY_SETTINGS_IDENTITIES:
                legacy_settings = QSettings(organization, application)
                if legacy_settings.contains(key):
                    return legacy_settings.value(key, type=value_type)
            return default

        self._grouping_preferred = (
            bool(grouping_preference) if grouping_preference is not None
            else setting_with_legacy("detections/group_colours", True, bool)
        )
        self.model.grouping_gap_s = (
            float(grouping_gap) if grouping_gap is not None
            else setting_with_legacy("detections/group_gap_s", 10.0, float)
        )
        self.view.group_gap.setValue(self.model.grouping_gap_s)
        self.view.set_grouping_state(self._grouping_preferred, message="")
        self._selection_request_id = 0
        self._selection_cancel_event = None
        self._page_request_id = 0
        self.page_jobs = LatestJobRunner(name="detection-page", parent=self)
        self.page_jobs.ready.connect(self._page_ready)
        self.page_jobs.failed.connect(self._page_failed)
        self.selection_jobs = LatestJobRunner(name="detection-selection", parent=self)
        self.selection_jobs.ready.connect(self._selection_ready)
        self.selection_jobs.failed.connect(self._selection_failed)
        self.selection_jobs.progress.connect(self._selection_progress)
        self.grouping_jobs = LatestJobRunner(name="detection-temporal-groups", parent=self)
        self.grouping_jobs.ready.connect(self._grouping_ready)
        self.grouping_jobs.failed.connect(self._grouping_failed)
        self.grouping_jobs.progress.connect(self._grouping_progress)
        self.provenance_jobs = LatestJobRunner(name="detection-provenance", parent=self)
        self.provenance_jobs.ready.connect(self._provenance_ready)
        self.provenance_jobs.failed.connect(self._provenance_failed)
        self.scan_jobs = LatestJobRunner(name="detection-scans", parent=self, exclusive=True)
        self.scan_jobs.ready.connect(self._scan_ready)
        self.scan_jobs.failed.connect(self._scan_failed)
        self.scan_jobs.progress.connect(self._scan_progress)

        view.classifier_selected.connect(self.select_classifier)
        view.run_selected.connect(self.select_run)
        view.filters_requested.connect(self.apply_filters)
        view.sort_requested.connect(self.set_sort)
        view.page_requested.connect(self.change_page)
        view.detection_row_selected.connect(self.select_row)
        view.previous_requested.connect(self.previous)
        view.next_requested.connect(self.next)
        view.open_requested.connect(self.open_selected)
        view.refresh_requested.connect(self.refresh_runs)
        view.generate_requested.connect(self.generate)
        view.cancel_requested.connect(self.cancel_scan)
        self.export_jobs = LatestJobRunner(name="detection-csv-export", parent=self, exclusive=True)
        self.export_jobs.ready.connect(self._export_ready)
        self.export_jobs.failed.connect(self._export_failed)
        self.export_jobs.progress.connect(self._export_progress)
        view.export_requested.connect(self.export_csv)
        view.cancel_export_requested.connect(self.cancel_export)
        view.context_menu_requested.connect(self.show_detection_context_menu)
        self.verification_jobs = LatestJobRunner(name="detection-verification", parent=self, exclusive=True)
        self.verification_jobs.ready.connect(self._verification_ready)
        self.verification_jobs.failed.connect(self._verification_failed)
        self.verification_jobs.progress.connect(self._verification_progress)
        view.verification_requested.connect(self.request_verification)
        view.training_examples_requested.connect(self.request_training_examples)
        view.grouping_requested.connect(self.configure_grouping)
        view.selected_page_refs_changed.connect(self.set_visible_selection)
        view.clear_selection_requested.connect(self.clear_selection)
        view.select_all_matching_requested.connect(self.select_all_matching)
        view.select_group_requested.connect(self.select_group)
        view.verify_selected_requested.connect(self.verify_selected)
        view.training_selected_requested.connect(self.training_selected)
        self.refresh_from_active_learning()

    @Slot()
    def refresh_from_active_learning(self):
        """Update classifier names and scan readiness without resetting pages."""
        if self.active_learning_model.library_operation_running:
            # The library may be waiting for a SQLite writer. Do not read it
            # synchronously just to refresh an inactive detection workspace.
            self._update_scan_enabled()
            return
        definitions = tuple(self.active_learning_model.classifier_definitions)
        ids = {item.classifier_id for item in definitions}
        choices = definitions + tuple(SimpleNamespace(classifier_id=cid, name=f'Unavailable classifier ({cid[:8]})')
                                      for cid in self._historical_classifier_ids if cid not in ids)
        signature = tuple((item.classifier_id, item.name) for item in choices)
        old_signature = tuple((item.classifier_id, item.name) for item in self._classifier_choices)
        self._available_classifiers = definitions
        self._classifier_choices = choices
        if signature != old_signature:
            choice_ids = {item.classifier_id for item in choices}
            if self.model.classifier_id not in choice_ids:
                self.model.classifier_id = (
                    self.active_learning_model.selected_classifier_id
                    if self.active_learning_model.selected_classifier_id in choice_ids
                    else choices[0].classifier_id if choices else None
                )
                self.view.set_classifiers(choices, self.model.classifier_id)
                self.refresh_runs()
            else:
                self.view.set_classifiers(choices, self.model.classifier_id)
        self._refresh_model_provenance()
        self._update_scan_enabled()
        self._update_export_enabled()

    def _refresh_model_provenance(self):
        """Hash saved weights in a worker only when their library revision changes."""
        definition = next(
            (item for item in self._available_classifiers
             if item.classifier_id == self.model.classifier_id), None
        )
        classifier_id = self.model.classifier_id
        signature = (None if classifier_id is None or getattr(definition, "weights_stale", False)
                     else self.classifier_store.cached_model_revision(classifier_id))
        # Include the parameters because they contribute to the model hash.
        parameters = getattr(definition, "classifier_parameters", None)
        key = (classifier_id, signature, repr(parameters))
        if key == self._provenance_key:
            return
        self._provenance_key = key
        self._provenance_request_id += 1
        request_id = self._provenance_request_id
        self._current_model_id = None
        if classifier_id is None or signature is None:
            self._model_state = "missing"
        elif parameters is None:
            self._model_state = "error"
        else:
            self._model_state = "checking"

            def job():
                saved = self.classifier_store.load_model_state(classifier_id)
                if saved is None:
                    raise RuntimeError("Saved classifier weights disappeared")
                return fingerprint_classifier_state(parameters, saved)

            self.provenance_jobs.submit(request_id, job)
        self._show_provenance()

    def _show_provenance(self):
        if self._runs:
            selected_id = self.model.run.run_id if self.model.run else None
            self.view.set_runs(
                self._runs, selected_id, current_model_id=self._current_model_id,
                model_state=self._model_state,
            )
        if self.model.run is not None and self.model.rows and not self.model.scanning:
            self.view.show_status(self._compatibility_status())

    @Slot(int, object)
    def _provenance_ready(self, request_id, model_id):
        if request_id != self._provenance_request_id:
            return
        # The revision can change while a background hash runs.
        classifier_id, signature, _ = self._provenance_key
        current_signature = self.classifier_store.cached_model_revision(classifier_id)
        if current_signature != signature:
            self._refresh_model_provenance()
            return
        self._current_model_id = model_id
        self._model_state = "ready"
        self._show_provenance()

    @Slot(int, str)
    def _provenance_failed(self, request_id, _message):
        if request_id != self._provenance_request_id:
            return
        self._current_model_id = None
        self._model_state = "error"
        self._show_provenance()

    def _scan_definition(self, classifier_id):
        # Read the same committed definitions for both readiness and execution.
        return next((item for item in self.active_learning_model.classifier_definitions
                     if item.classifier_id == classifier_id), None)

    def _scan_blocker(self):
        return self.scan_blocker_for(self.model.classifier_id)

    def scan_blocker_for(self, classifier_id):
        """Check an explicit classifier without changing the selected results."""
        active = self.active_learning_model
        definition = self._scan_definition(classifier_id)
        if self.model.scanning or self._exporting or self._verifying:
            return "Wait for the current operation to finish."
        if active.library_operation_running:
            return "Wait for the classifier operation to finish."
        if active.round_running or active.status is ActiveLearningStatus.PREPARING:
            return "Wait for classifier preparation or training to finish."
        if definition is None:
            return "Select a classifier."
        if definition.weights_stale:
            if not definition.positive_count:
                return "Find and confirm a target in Active Learning, then train before scanning."
            return "Training labels have changed. Retrain in Active Learning before scanning."
        if not self.classifier_store.cached_model_revision(definition.classifier_id):
            return "Train this classifier in Active Learning before scanning."
        if self.scan_corpus_job is not None and self.scan_compatible is not None and self.scan_compatible(definition):
            return None
        return "Prepare recordings with the classifier's required embedding pipeline."

    def _update_scan_enabled(self):
        blocker = self._scan_blocker()
        self.view.set_scan_availability(blocker)
        self.view.scan_threshold.setEnabled(not self.model.scanning)
        self.view.scan_scope.setEnabled(not self.model.scanning)
        self.view.cancel_button.setVisible(bool(self.model.scanning))
        self.view.cancel_button.setEnabled(
            self.model.scanning
            and self._scan_cancel_event is not None
            and not self._scan_cancel_event.is_set()
        )

        self._show_selection_count()
        self.scan_availability_changed.emit()

    def _update_export_enabled(self):
        self.view.set_export_state(
            available=self.model.run is not None and not self.model.scanning and not self._verifying,
            running=self._exporting,
            cancelling=(
                self._export_cancel_event is not None
                and self._export_cancel_event.is_set()
            ),
        )

    @Slot(str)
    def select_classifier(self, classifier_id):
        if (classifier_id or None) == self.model.classifier_id:
            self._update_scan_enabled()
            return
        self.model.classifier_id = classifier_id or None
        self.view.set_classifiers(self._classifier_choices, self.model.classifier_id)
        self._refresh_model_provenance()
        self.refresh_runs()
        self._update_scan_enabled()
        self._update_export_enabled()

    @Slot()
    def refresh_runs(self, *, preferred_id=None):
        """Load compact run headers; detection rows remain paged on disk."""
        if self.model.classifier_id is None:
            self._cancel_grouping_request()
            self.model.clear_results()
            self._page_groups = ()
            self.view.set_grouping_available(False)
            self.view.set_grouping_state(self._grouping_preferred, message="")
            self._runs = ()
            self.view.set_runs((), None)
            self._show_empty("Select a classifier to browse saved detections.")
            return
        self._refresh_model_provenance()
        try:
            runs = self.store.cached_runs(self.model.classifier_id)
        except Exception as exc:
            self._runs = ()
            self._show_empty(f"Could not load detection scans: {exc}")
            return
        previous = preferred_id or (self.model.run.run_id if self.model.run else None)
        selected = next((run for run in runs if run.run_id == previous), None)
        if selected is None and runs:
            selected = runs[0]
        self._runs = runs
        self.view.set_runs(
            runs, selected.run_id if selected else None,
            current_model_id=self._current_model_id, model_state=self._model_state,
        )
        self._set_run(selected)

    @Slot(str)
    def select_run(self, run_id):
        if self.model.run is not None and self.model.run.run_id == run_id:
            return
        try:
            run = self.store.cached_run(run_id) if run_id else None
            if run is not None and run.classifier_id != self.model.classifier_id:
                raise ValueError("Detection scan belongs to a different classifier")
        except Exception as exc:
            self._show_empty(f"Cannot load detection scan: {exc}")
            return
        self._set_run(run)

    def _set_run(self, run):
        # A refresh of the same saved scan may retain selection; switching
        # classifier or run must never carry references into another scan.
        old_run_id = self.model.run.run_id if self.model.run else None
        new_run_id = run.run_id if run else None
        self._cancel_selection_request()
        if old_run_id != new_run_id:
            self.model.clear_selection()
        self._cancel_grouping_request()
        self.model.clear_grouping()
        self._page_groups = ()
        self.view.set_sort_indicator(self.model.sort_by, self.model.descending)
        self.view.set_grouping_available(run is not None)
        self.view.set_grouping_state(self._grouping_preferred, message="")
        self._page_request_id += 1
        self.view.set_page_loading(False)
        self.model.run = run
        self._show_selection_count()
        self.model.set_page(0, (), 0)
        self._update_export_enabled()
        self.model.min_score = run.threshold if run else None
        self.model.recording_id = None
        self.view.recording_filter.clear()
        self.view.set_filters_enabled(run is not None, run.threshold if run else 0.0)
        if run is not None:
            self.view.min_score.setValue(run.threshold)
            if self._grouping_preferred:
                self.configure_grouping(True, self.model.grouping_gap_s)
            else:
                self._load_page(0)
        else:
            self._show_empty("No saved detections. Select a trained classifier and click Scan.")

    def _cancel_grouping_request(self):
        self._group_request_id += 1
        if self._group_cancel_event is not None:
            self._group_cancel_event.set()
        self._group_cancel_event = None

    @Slot(bool, float)
    def configure_grouping(self, enabled, max_gap_s):
        """Rebuild a persisted time grouping off-thread; never score embeddings."""
        self._cancel_selection_request()
        self._show_selection_count()
        self._cancel_grouping_request()
        self.model.grouping_enabled = False
        self.model.grouping = None
        self._page_groups = ()
        if self.model.sort_by == "group":
            self.model.sort_by, self.model.descending = "score", True
            self.view.set_sort_indicator("score", True)
        run = self.model.run
        self._grouping_preferred = bool(enabled)
        self._settings.setValue("detections/group_colours", self._grouping_preferred)
        self.model.grouping_gap_s = float(max_gap_s)
        self._settings.setValue("detections/group_gap_s", self.model.grouping_gap_s)
        if run is None or not enabled:
            self.view.set_grouping_state(False)
            if run is not None:
                self._load_page(self.model.page)
            return
        if (self.metadata.space != run.embedding_space
                or self.metadata.grid is None):
            self.view.set_grouping_state(
                True, message="The matching recording inventory is required to colour detections."
            )
            self._load_page(self.model.page)
            return

        # A canonical chunk grid must match the detection scan's pipeline.
        # No fallback to a guessed five-second grid is permitted.
        grid = self.metadata.grid
        run_id = run.run_id
        request_id = self._group_request_id
        cancel_event = Event()
        self._group_cancel_event = cancel_event
        self.view.set_grouping_state(
            True, message="Calculating temporal groups (full saved scan)…", busy=True,
        )
        self._load_page(self.model.page)
        def job():
            return self.store.build_temporal_grouping(
                run_id, max_gap_s=max_gap_s, grid=grid,
                cancel_event=cancel_event,
                progress_callback=lambda done, total: self.grouping_jobs.report_progress(
                    request_id, (done, total),
                ),
            )
        self.grouping_jobs.submit(request_id, job)

    @Slot(int, object)
    def _grouping_progress(self, request_id, counts):
        if request_id == self._group_request_id and self._group_cancel_event is not None:
            assigned, total = counts
            self.view.update_grouping_progress(assigned, total)

    @Slot(int, object)
    def _grouping_ready(self, request_id, grouping):
        if request_id != self._group_request_id:
            return
        if self.model.run is None or grouping.run_id != self.model.run.run_id:
            return
        self._group_cancel_event = None
        self.model.grouping = grouping
        self.model.grouping_enabled = True
        self.view.set_grouping_state(
            True, message=f"{grouping.group_count:,} temporal groups "
                          f"({grouping.detection_count:,} detections in full scan)",
        )
        self._load_page(self.model.page)

    @Slot(int, str)
    def _grouping_failed(self, request_id, message):
        if request_id != self._group_request_id:
            return
        self._group_cancel_event = None
        self.model.clear_grouping()
        self.view.set_grouping_state(
            self._grouping_preferred, message=f"Grouping unavailable: {message}"
        )
        if self.model.run is not None:
            self._load_page(self.model.page)

    @Slot(float, str)
    def apply_filters(self, min_score, recording_id):
        if self.model.run is None:
            return
        self._cancel_selection_request()
        self._show_selection_count()
        self.model.min_score = max(self.model.run.threshold, float(min_score))
        self.model.recording_id = recording_id.strip() or None
        self._load_page(0)

    @Slot(str, bool)
    def set_sort(self, sort_by, descending):
        if sort_by not in self.view.table_model.FIELDS:
            return
        if sort_by == "group" and self.model.grouping is None:
            self.view.group_status.setText("Apply temporal grouping first to sort by Group.")
            self.view.set_sort_indicator(self.model.sort_by, self.model.descending)
            return
        self.model.sort_by, self.model.descending = sort_by, bool(descending)
        self.view.set_sort_indicator(sort_by, descending)
        self._load_page(0)

    @Slot(int)
    def change_page(self, change):
        if self.model.run is None:
            return
        page = self.model.page + int(change)
        if 0 <= page < self._page_count():
            self._load_page(page)

    def _page_count(self):
        return (self.model.total + PAGE_SIZE - 1) // PAGE_SIZE

    def _load_page(self, page, *, select_local=0):
        run = self.model.run
        if run is None:
            return
        self._page_request_id += 1
        request_id = self._page_request_id
        min_score, recording_id = self.model.min_score, self.model.recording_id
        sort_by, descending = self.model.sort_by, self.model.descending
        grouping_id = self.model.grouping.grouping_id if self.model.grouping is not None else None
        metadata_source = self.metadata.snapshot()
        store = self.store
        sort_value = self._sort_value(run, metadata=metadata_source)
        page = max(0, int(page))
        self.model.set_page(page, (), self.model.total)
        self._page_groups = ()
        self.view.show_page((), ())
        self.view.show_details(None, None, None)
        self.view.set_navigation(0, 0, 0, 0)
        self.view.show_status("Loading detections…")
        self.view.set_page_loading(True)

        def job():
            total = store.count_detections(run.run_id, min_score=min_score, recording_id=recording_id)
            actual_page = min(page, max(0, (total - 1) // PAGE_SIZE))
            rows = store.list_detections(run.run_id, min_score=min_score, recording_id=recording_id,
                sort_by=sort_by, descending=descending, limit=PAGE_SIZE, offset=actual_page * PAGE_SIZE,
                sort_value=sort_value, grouping_id=grouping_id)
            metadata = tuple(metadata_source.resolve(run, detection) for detection in rows)
            membership = (store.temporal_groups_for_page(grouping_id, (row.ref for row in rows))
                          if grouping_id is not None else {})
            return run.run_id, actual_page, rows, total, metadata, membership, select_local

        self.page_jobs.submit(request_id, job)

    @Slot(int, object)
    def _page_ready(self, request_id, result):
        if request_id != self._page_request_id or self.model.run is None:
            return
        run_id, page, rows, total, metadata, membership, select_local = result
        if run_id != self.model.run.run_id:
            return
        self.view.set_page_loading(False)
        self.model.set_page(page, rows, total)
        select_local = min(max(0, select_local), max(0, len(rows) - 1))
        self._page_groups = tuple(membership.get(row.ref) for row in rows)
        self.view.show_page(
            rows, metadata, selected_row=select_local if rows else None,
            groups=self._page_groups, selected_refs=self.model.selected_refs,
        )
        self._show_selection_count()
        if rows:
            # Refreshing a page, changing filters or reloading metadata must
            # not trigger playback. Only explicit navigation should do that.
            self._select_row(select_local)
        if not rows:
            self.view.show_details(None, None, None)
            self.view.set_navigation(0, total, page, self._page_count())
            self.view.show_status("No detections match these filters." if total == 0 else "No results in this page.")
        else:
            self.view.show_status(self._compatibility_status())

    def _sort_value(self, run, *, metadata=None):
        """Live values for columns whose sort keys are not stored in SQLite."""
        sort_by = self.model.sort_by
        if sort_by == "group" or sort_by in self.store._NATIVE_SORTS:
            return None
        source = self.metadata if metadata is None else metadata
        return lambda recording_id, chunk_index: source.sort_value(
            run, sort_by, recording_id, chunk_index,
        )

    @Slot(int, str)
    def _page_failed(self, request_id, message):
        if request_id == self._page_request_id:
            self._show_empty(f"Could not load detections: {message}")

    def _show_empty(self, message):
        self.view.set_page_loading(False)
        self._page_request_id += 1
        self._page_groups = ()
        self.model.set_page(0, (), 0)
        self._update_export_enabled()
        self.view.show_page((), ())
        self._show_selection_count()
        self.view.show_details(None, None, None)
        self.view.set_navigation(0, 0, 0, 0)
        self.view.show_status(message)

    @Slot(int)
    def select_row(self, local_row):
        self._select_row(local_row)

    def _select_row(self, local_row):
        detection = self.model.select_local_row(local_row)
        self.view.set_navigation(
            self.model.position, self.model.total, self.model.page, self._page_count()
        )
        if detection is None:
            self.view.show_details(None, None, None)
            return
        metadata = self.metadata.resolve(self.model.run, detection)
        group = (self._page_groups[local_row]
                 if 0 <= local_row < len(self._page_groups) else None)
        self.view.show_details(self.model.run, detection, metadata, group=group)
        source_status = metadata.get("source_status")
        status = self._compatibility_status()
        if (self.metadata.space == self.model.run.embedding_space
                and source_status != "Chunk reference resolves in recording inventory"):
            status = (status + " " if status else "") + "Selected source: " + str(source_status) + "."
        self.view.show_status(status)
    @Slot(int, object)
    def show_detection_context_menu(self, local_row, global_position):
        run = self.model.run
        if run is None or not 0 <= local_row < len(self.model.rows):
            return
        detection = self.model.rows[local_row]
        # Right-click changes the inspector selection but never starts playback.
        self._select_row(local_row)
        self.view.set_context_group(
            self._page_groups[local_row]
            if 0 <= local_row < len(self._page_groups) else None
        )
        self.view.set_context_action_refs(
            self.model.action_targets_for(detection.ref),
            outside_selection=(
                self.model.selection_count > 0
                and detection.ref not in self.model.selected_refs
            ),
        )
        self.view.show_verification_menu(global_position, detection, run,
            can_train=self._can_add_training(run), can_verify=self._can_verify())

    def _can_verify(self):
        return (not self.is_busy and self._selection_cancel_event is None
                and self.model.run is not None)

    def _can_add_training(self, run):
        active = self.active_learning_model
        return (run is not None and self._can_verify()
                and not active.library_operation_running and not active.round_running
                and active.status is not ActiveLearningStatus.PREPARING
                and any(item.classifier_id == run.classifier_id
                        and item.embedding_space == run.embedding_space
                        for item in active.classifier_definitions))

    def _valid_action_refs(self, run_id, refs):
        run = self.model.run
        if run is None or run.run_id != run_id or not refs:
            return False
        # A right-click outside the selection targets only that visible row.
        return (refs == self.model.selected_refs or
                len(refs) == 1 and any(row.ref in refs for row in self.model.rows))

    @Slot()
    def verify_selected(self):
        if self._can_verify() and self.model.selected_refs:
            self.view.show_selection_verification_menu(self.model.run, frozenset(self.model.selected_refs))

    @Slot()
    def training_selected(self):
        if self._can_add_training(self.model.run) and self.model.selected_refs:
            self.view.show_training_menu(self.model.run, frozenset(self.model.selected_refs))

    @Slot(object, str, str)
    def request_verification(self, refs, run_id, decision):
        refs = frozenset(refs)
        if not self._can_verify() or not self._valid_action_refs(run_id, refs):
            self.view.show_status("Scan or selection changed; verification was not applied.")
            return
        self._verification_request_id += 1
        request_id = self._verification_request_id
        self._verifying = True
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.show_status("Saving verification…")
        self.view.set_action_progress(PreparationProgress("Saving verification"))
        store = self.store

        def job():
            return run_id, store.set_verifications(run_id, refs, decision,
                progress=partial(self.verification_jobs.report_progress, request_id))

        try:
            if not self.verification_jobs.submit(request_id, job):
                raise RuntimeError("Verification worker is closed")
        except Exception as exc:
            self._verification_failed(request_id, str(exc))

    @Slot(int, object)
    def _verification_progress(self, request_id, state):
        if request_id == self._verification_request_id and self._verifying:
            self.view.set_action_progress(state)

    @Slot(int, object)
    def _verification_ready(self, request_id, result):
        if request_id != self._verification_request_id:
            return
        self._verifying = False
        self.view.set_action_progress(None)
        run_id, changed = result
        self._update_scan_enabled()
        self._update_export_enabled()
        if self.model.run is not None and self.model.run.run_id == run_id:
            selected = self.model.selected_index
            self._load_page(self.model.page, select_local=selected % PAGE_SIZE if selected is not None else 0)
        self.view.show_status(f"Saved verification for {changed:,} changed detections.")

    @Slot(int, str)
    def _verification_failed(self, request_id, message):
        if request_id != self._verification_request_id:
            return
        self._verifying = False
        self.view.set_action_progress(None)
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.show_status(f"Could not save verification: {message}")

    @Slot(object, str, object)
    def request_training_examples(self, refs, run_id, label):
        """Only this explicit action can change training data."""
        refs = frozenset(refs)
        run = self.model.run
        if not self._can_add_training(run) or not self._valid_action_refs(run_id, refs):
            self.view.show_status("Selection changed or classifier cannot train on these embeddings.")
            return
        from src.ActiveLearner import BinaryLabel
        if not isinstance(label, BinaryLabel):
            return
        self.training_examples_requested.emit(run.classifier_id, tuple(refs), run.embedding_space, label)

    @Slot(object)
    def set_visible_selection(self, refs):
        """Sync only the current page; keep selected refs on hidden pages."""
        if self.model.run is None:
            return
        self.model.replace_visible_selection(
            (row.ref for row in self.model.rows), refs,
        )
        self._show_selection_count()

    def _show_selection_count(self):
        self.view.set_selection_state(
            self.model.selection_count,
            available=self.model.run is not None and not self.is_busy,
            busy=self._selection_cancel_event is not None,
            can_train=self._can_add_training(self.model.run),
            saving=self._verifying,
        )

    def _cancel_selection_request(self):
        self._selection_request_id += 1
        if self._selection_cancel_event is not None:
            self._selection_cancel_event.set()
            self.view.set_action_progress(None)
        self._selection_cancel_event = None

    @Slot()
    def clear_selection(self):
        self._cancel_selection_request()
        self.model.clear_selection()
        self.view.restore_bulk_selection(self.model.rows, ())
        self._show_selection_count()

    @Slot()
    def select_all_matching(self):
        if self.model.run is None:
            return
        self._begin_selection(
            grouping_id=None, group_id=None,
            respect_filters=True, description="all matching detections",
        )

    @Slot(int, bool)
    def select_group(self, group_id, respect_filters):
        grouping = self.model.grouping
        if self.model.run is None or grouping is None:
            self.view.show_status("Enable temporal grouping before selecting a group.")
            return
        try:
            if not 0 < group_id <= grouping.group_count:
                raise ValueError("Invalid temporal group")
        except (TypeError, ValueError):
            self.view.show_status("Invalid temporal group.")
            return
        self._begin_selection(
            grouping_id=grouping.grouping_id, group_id=group_id,
            respect_filters=respect_filters,
            description=f"temporal group {group_id}"
                        + (" (matching only)" if respect_filters else " (entire group)"),
        )

    def _begin_selection(self, *, grouping_id, group_id, respect_filters, description):
        """Resolve potentially thousands of refs off-thread, without GUI stalls."""
        if self.is_busy:
            return
        self._cancel_selection_request()
        request_id = self._selection_request_id
        cancel = Event()
        self._selection_cancel_event = cancel
        run_id = self.model.run.run_id
        min_score = self.model.min_score if respect_filters else None
        recording_id = self.model.recording_id if respect_filters else None
        self._show_selection_count()
        stage = f'Selecting {description}'
        self.view.show_status(stage + '…')
        self.view.set_action_progress(PreparationProgress(stage))

        def job():
            reporter = PreparationReporter(partial(self.selection_jobs.report_progress, request_id))
            total = (self.store.count_detections(run_id, min_score=min_score, recording_id=recording_id)
                     if grouping_id is None else None)
            if cancel.is_set():
                return (run_id, None, description)
            reporter.update(stage, 0, total)
            result = set()
            for ref in self.store.iter_selection_refs(
                run_id, min_score=min_score, recording_id=recording_id,
                grouping_id=grouping_id, group_id=group_id,
            ):
                if cancel.is_set():
                    return (run_id, None, description)
                result.add(ref)
                reporter.update(stage, len(result), total)
            if cancel.is_set():
                return (run_id, None, description)
            return (run_id, result, description)

        self.selection_jobs.submit(request_id, job)

    @Slot(int, object)
    def _selection_progress(self, request_id, state):
        if request_id == self._selection_request_id and self._selection_cancel_event is not None:
            self.view.set_action_progress(state)

    @Slot(int, object)
    def _selection_ready(self, request_id, payload):
        if request_id != self._selection_request_id:
            return
        run_id, refs, description = payload
        if self.model.run is None or self.model.run.run_id != run_id:
            return
        self._selection_cancel_event = None
        self.view.set_action_progress(None)
        if refs is None:
            self._show_selection_count()
            return
        self.model.add_selection(refs)
        self.view.restore_bulk_selection(self.model.rows, self.model.selected_refs)
        self._show_selection_count()
        self.view.show_status(
            f"Selected {len(refs):,} from {description}; "
            f"{self.model.selection_count:,} total selected."
        )

    @Slot(int, str)
    def _selection_failed(self, request_id, message):
        if request_id != self._selection_request_id:
            return
        self._selection_cancel_event = None
        self.view.set_action_progress(None)
        self._show_selection_count()
        self.view.show_status(f"Selection failed: {message}")

    @Slot()
    def previous(self):
        self._move(-1)

    @Slot()
    def next(self):
        self._move(1)

    def _move(self, amount):
        if not self.model.rows:
            return
        current = self.model.selected_index
        target = (0 if current is None else current + amount)
        if not 0 <= target < self.model.total:
            return
        page, local = divmod(target, PAGE_SIZE)
        if page != self.model.page:
            self._load_page(page, select_local=local)
        else:
            self.view.move_current_to_row(local)
            # A programmatic row selection may not emit currentRowChanged if
            # Qt already considers the requested row current.
            if self.model.selected_index != target:
                self._select_row(local)

    @Slot()
    def open_selected(self):
        self._navigate_selected(reveal=True)

    def _navigate_selected(self, *, reveal):
        run, detection = self.model.run, self.model.selected
        if run is None or detection is None:
            return
        if self.metadata.space != run.embedding_space:
            self.view.show_status(self._compatibility_status())
            return
        self.open_detection_requested.emit(run.embedding_space, detection.ref, reveal)

    def _compatibility_status(self):
        run = self.model.run
        if run is None:
            return "No detection run selected."
        # Never disguise a historical scan as current predictions.
        messages = []
        if self._model_state == "ready" and run.model_id != self._current_model_id:
            messages.append("Saved scan uses earlier classifier weights.")
        elif self._model_state == "missing":
            messages.append("Saved scan; no current fitted weights.")
        elif self._model_state == "error":
            messages.append("Could not verify saved model version.")
        if self.metadata.space != run.embedding_space:
            messages.append("The matching recording inventory is required to listen to detections.")
        if self.model.recording_id or (self.model.min_score is not None and self.model.min_score > run.threshold):
            messages.append("Results filtered.")
        return " ".join(messages)

    def set_recording_context(self, context):
        """Apply one shared recording snapshot, not individual selection changes."""
        space = context.space if context is not None else None
        grid = context.grid if context is not None else None
        old_space, old_grid = self.metadata.space, self.metadata.grid
        self.recording_context = context
        self.view.set_scan_scopes(self.active_learning_model.partitions.scan_choices())
        self.metadata.set_context(context)
        self._update_scan_enabled()
        if self.model.run is None:
            return
        if self._grouping_preferred and (
            old_space != space or old_grid is not grid or
            (self.model.grouping is None and self._group_cancel_event is None
             and space == self.model.run.embedding_space and grid is not None)
        ):
            self.configure_grouping(True, self.model.grouping_gap_s)
            return
        selected = self.model.selected_index
        if selected is None:
            self._load_page(self.model.page)
        else:
            page, local = divmod(selected, PAGE_SIZE)
            self._load_page(page, select_local=local)

    @Slot(float)
    def generate(self, threshold):
        """Scan saved trained weights only; never score a mutable training head."""
        active = self.active_learning_model
        blocker = self._scan_blocker()
        if blocker is not None:
            if not self.model.scanning and not self._exporting:
                self.view.show_status(blocker)
            self._update_scan_enabled()
            return
        definition = self._scan_definition(self.model.classifier_id)
        classifier_id = definition.classifier_id
        parameters = definition.classifier_parameters
        try:
            # Always resolve the current project pipeline, not the training
            # directory used to train the classifier.
            corpus_job = self.scan_corpus_job(definition)
            key = self.view.scan_scope.currentData()
            scope = self.view.scan_scope.currentText()
            selection = active.partitions.detection_selection(self.recording_context, key)
        except Exception as exc:
            self.view.show_status(f"Could not prepare scan: {exc}")
            return
        store = self.store
        classifier_store = self.classifier_store

        self._scan_request_id += 1
        request_id = self._scan_request_id
        cancel_event = Event()
        self._scan_cancel_event = cancel_event
        self.model.scanning = True
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.start_scan_progress()
        self.view.show_status("Preparing scan…")

        def job():
            corpus = corpus_job()
            saved_state = classifier_store.load_model_state(classifier_id)
            if saved_state is None:
                raise RuntimeError("No saved fitted model. Run an Active Learning round after your latest label changes.")
            classifier = BinaryEmbeddingClassifier(parameters)
            classifier.restore_state(saved_state)
            scanner = DetectionScanner(
                corpus=corpus, classifier=classifier,
                store=store, classifier_id=classifier_id,
            )
            return scanner.scan(
                threshold=threshold, selection=selection, scope=scope,
                progress_callback=partial(self.scan_jobs.report_progress, request_id),
                cancel_event=cancel_event,
            )

        self.scan_jobs.submit(request_id, job)

    @Slot()
    def cancel_scan(self):
        """Cooperatively stop the running scan without discarding older runs."""
        if self.model.scanning and self._scan_cancel_event is not None:
            self._scan_cancel_event.set()
            self.view.show_status(
                "Cancelling scan… waiting for the current embedding batch to finish."
            )
            self._update_scan_enabled()

    @Slot(int, object)
    def _scan_progress(self, request_id, progress):
        if (request_id != self._scan_request_id or not self.model.scanning
                or not isinstance(progress, DetectionScanProgress)):
            return
        if self._scan_cancel_event is not None and self._scan_cancel_event.is_set():
            return
        self.view.update_scan_progress(progress)
        loaded = max(progress.scored_count, progress.loaded_count or 0)
        total = progress.total_count
        read_status = (f"{loaded:,} / {total:,} embeddings read, "
                       if total is not None and loaded <= total
                       else f"{loaded:,} embeddings read, ")
        self.view.show_status(
            f"Scanning… {read_status}{progress.scored_count:,} scored, "
            f"{progress.detection_count:,} detections found."
        )

    @Slot(int, object)
    def _scan_ready(self, request_id, run):
        if request_id != self._scan_request_id:
            return
        self.model.scanning = False
        self.view.finish_scan_progress()
        self._scan_cancel_event = None
        self._update_scan_enabled()
        self._update_export_enabled()
        self._historical_classifier_ids = tuple(sorted(set(self._historical_classifier_ids) | {run.classifier_id}))
        if run.classifier_id == self.model.classifier_id:
            self.refresh_runs(preferred_id=run.run_id)
        else:
            self.view.show_status(
                "Scan completed for another classifier; select it to view its saved results."
            )

    @Slot(int, str)
    def _scan_failed(self, request_id, message):
        if request_id != self._scan_request_id:
            return
        self.model.scanning = False
        self.view.finish_scan_progress()
        cancelled = message.startswith("DetectionScanCancelled:")
        self._scan_cancel_event = None
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.show_status(
            "Scan cancelled. Previously completed detection runs were preserved."
            if cancelled else f"Could not generate detections: {message}"
        )

    @Slot()
    def export_csv(self):
        """Export from SQLite (not from the visible 200-row table page)."""
        if self.model.run is None or self.is_busy:
            return
        run = self.model.run
        chosen = self.view.choose_csv_export(
            run, self.model.total, self.model.selection_count,
            filters_active=bool(
                self.model.recording_id or
                self.model.min_score is not None and
                self.model.min_score > run.threshold
            ),
        )
        if chosen is None:
            return
        destination, scope = chosen
        # Accept the former boolean return value from pre-Patch 18 test stubs.
        if scope not in ("all", "filtered", "selected", True, False):
            self.view.show_export_status("Invalid export scope.")
            return
        if scope == "selected" and not self.model.selected_refs:
            self.view.show_export_status("Select detections before exporting.")
            return
        filtered = scope is True or scope == "filtered"
        selected_refs = (frozenset(self.model.selected_refs)
                         if scope == "selected" else None)
        # Snapshot active context before entering the worker thread; switching
        # pipeline while exporting must not affect CSV rows. Verification writes
        # are excluded for the duration of an export.
        metadata = self.metadata.snapshot()
        filters = dict(
            min_score=self.model.min_score if filtered else None,
            recording_id=self.model.recording_id if filtered else None,
            sort_by=self.model.sort_by,
            descending=self.model.descending,
            sort_value=self._sort_value(run, metadata=metadata),
            grouping_id=(self.model.grouping.grouping_id
                         if self.model.grouping is not None else None),
            selected_refs=selected_refs,
        )
        self._export_request_id += 1
        request_id = self._export_request_id
        cancel_event = Event()
        self._export_cancel_event = cancel_event
        self._exporting = True
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.show_export_status(
            "Exporting selected detections…" if selected_refs is not None
            else "Exporting detections…"
        )

        def job():
            return DetectionExporter(self.store).export_csv(
                run, destination, metadata=metadata,
                cancel_event=cancel_event,
                progress_callback=partial(self.export_jobs.report_progress, request_id),
                **filters,
            )

        self.export_jobs.submit(request_id, job)

    @Slot()
    def cancel_export(self):
        if self._exporting and self._export_cancel_event is not None:
            self._export_cancel_event.set()
            self._update_export_enabled()
            self.view.show_export_status("Cancelling CSV export…")

    @Slot(int, object)
    def _export_progress(self, request_id, progress):
        if (request_id != self._export_request_id
                or not isinstance(progress, DetectionExportProgress)
                or self._export_cancel_event is None
                or self._export_cancel_event.is_set()):
            return
        self.view.update_export_progress(progress.written, progress.total)

    @Slot(int, object)
    def _export_ready(self, request_id, result):
        if request_id != self._export_request_id:
            return
        self._exporting = False
        self._export_cancel_event = None
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.show_export_status(
            f"Exported {result.written:,} detections to {result.path}"
        )

    @Slot(int, str)
    def _export_failed(self, request_id, message):
        if request_id != self._export_request_id:
            return
        cancelled = message.startswith("DetectionExportCancelled:")
        self._exporting = False
        self._export_cancel_event = None
        self._update_scan_enabled()
        self._update_export_enabled()
        self.view.show_export_status(
            "CSV export cancelled; existing destination was preserved."
            if cancelled else f"CSV export failed: {message}"
        )

    @property
    def is_busy(self):
        return self.model.scanning or self._exporting or self._verifying

    @property
    def grouping_preferred(self):
        return self._grouping_preferred

    @property
    def background_jobs(self):
        return (self.selection_jobs, self.grouping_jobs, self.provenance_jobs,
                self.scan_jobs, self.export_jobs, self.page_jobs, self.verification_jobs)

    def restore_selection(self, refs, page):
        self.model.selected_refs = set(refs)
        self._show_selection_count()
        if self.model.run is not None:
            self._load_page(page)

    def shutdown(self):
        self._scan_request_id += 1
        self._export_request_id += 1
        self._provenance_request_id += 1
        self._page_request_id += 1
        self._verification_request_id += 1
        self.verification_jobs.shutdown()
        self.page_jobs.shutdown()
        self.blockSignals(True)
        self._cancel_selection_request()
        self.selection_jobs.shutdown()
        self._cancel_grouping_request()
        self.grouping_jobs.shutdown()
        if self._scan_cancel_event is not None:
            self._scan_cancel_event.set()
        if self._export_cancel_event is not None:
            self._export_cancel_event.set()
        self.export_jobs.shutdown()
        self.scan_jobs.shutdown()
        self.provenance_jobs.shutdown()

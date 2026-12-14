"""Qt view for paged detection browsing; no scanning or persistence logic."""

from pathlib import Path

from PySide6.QtCore import (
    QAbstractTableModel, QModelIndex, QItemSelection, QItemSelectionModel,
    QSignalBlocker, Qt, Signal,
)
from PySide6.QtGui import QBrush, QColor
from src.ActiveLearner import BinaryLabel
from src.ApplicationIcons import icon
from src.Detection import VERIFICATION_STATES
from src.TrainingProgress import StageClock, format_duration

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QCheckBox,
    QDoubleSpinBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QProgressBar,
    QRadioButton,
    QSizePolicy,
    QTableView,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class DetectionTableModel(QAbstractTableModel):
    """A fixed-size page of detections, not one widget per corpus chunk."""

    HEADERS = (
        "Score", "Group", "Recording", "Recording ID", "Chunk", "Verification",
        "Start (s)", "End (s)", "Duration (s)", "Device", "Captured (UTC)",
        "Location", "Latitude", "Longitude", "Partition", "Partition name",
    )
    FIELDS = (
        "score", "group", "recording", "recording_id", "chunk", "verification",
        "start_s", "end_s", "duration_s", "device_id", "capture_start",
        "location", "latitude", "longitude", "partition_id", "partition_name",
    )
    _GROUP_COLOURS = (
        QColor("#3b82f6"), QColor("#22a878"), QColor("#e3a12f"),
        QColor("#a78bfa"), QColor("#ed7795"), QColor("#0baabd"),
        QColor("#b0a34b"), QColor("#df8b55"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows = ()
        self.metadata = ()
        self.groups = ()

    def set_page(self, rows, metadata, groups=None):
        self.beginResetModel()
        self.rows = tuple(rows)
        self.metadata = tuple(metadata)
        self.groups = tuple(groups) if groups is not None else (None,) * len(self.rows)
        if len(self.rows) != len(self.metadata) or len(self.rows) != len(self.groups):
            raise ValueError("Detection table rows, metadata and groups must align")
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            return self.HEADERS[section]
        return section + 1

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        field = self.FIELDS[index.column()]
        group = self.groups[index.row()]
        if role == Qt.ItemDataRole.BackgroundRole and group is not None:
            # Blend rather than replace the palette, remaining legible in
            # dark/light themes. Group numbers provide non-colour identity.
            parent = self.parent()
            base = parent.palette().base().color() if parent is not None else QColor("#ffffff")
            accent = self._GROUP_COLOURS[(group.group_id - 1) % len(self._GROUP_COLOURS)]
            weight = 0.16
            return QBrush(QColor(
                round(base.red() * (1-weight) + accent.red() * weight),
                round(base.green() * (1-weight) + accent.green() * weight),
                round(base.blue() * (1-weight) + accent.blue() * weight),
            ))
        if role == Qt.ItemDataRole.ToolTipRole and group is not None:
            return (f"Temporal group {group.group_id} · "
                    f"{group.detection_count:,} detections (entire scan) · "
                    f"{group.start_s:.2f}–{group.end_s:.2f} s")
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return (
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                if field in ("score", "group", "chunk", "start_s", "end_s", "duration_s")
                else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
            )
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if field == "group":
            return str(group.group_id) if group is not None else "—"
        value = self.metadata[index.row()].get(field)
        if value is None:
            return "—"
        if field == "score":
            return f"{value:.3f}"
        if field in ("start_s", "end_s", "duration_s"):
            return f"{value:.2f}"
        if field in ("latitude", "longitude"):
            return f"{value:.5f}"
        return str(value)


class DetectionTableView(QTableView):
    """Allow keyboard browsing to continue across database page boundaries."""

    previous_at_boundary = Signal()
    next_at_boundary = Signal()
    open_at_selection = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.bulk_selection_in_progress = False

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            # Qt's default right-click handling can collapse an existing
            # ExtendedSelection before the context menu action is chosen.
            # Leave highlighting untouched: contextMenuEvent still fires.
            event.accept()
            return
        self.bulk_selection_in_progress = bool(event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
        ))
        try:
            super().mousePressEvent(event)
        finally:
            self.bulk_selection_in_progress = False

    def keyPressEvent(self, event):
        if event.modifiers() & (
            Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
        ):
            return super().keyPressEvent(event)

        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.open_at_selection.emit()
            event.accept()
            return

        index = self.currentIndex()
        count = self.model().rowCount() if self.model() is not None else 0
        if index.isValid() and count:
            if event.key() == Qt.Key.Key_Down and index.row() == count - 1:
                self.next_at_boundary.emit()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Up and index.row() == 0:
                self.previous_at_boundary.emit()
                event.accept()
                return
        super().keyPressEvent(event)


class DetectionsView(QWidget):
    """Displays detection snapshots and emits user intent to its controller."""

    classifier_selected = Signal(str)
    run_selected = Signal(str)
    filters_requested = Signal(float, str)
    sort_requested = Signal(str, bool)
    page_requested = Signal(int)
    detection_row_selected = Signal(int)
    previous_requested = Signal()
    next_requested = Signal()
    open_requested = Signal()
    refresh_requested = Signal()
    generate_requested = Signal(float)
    cancel_requested = Signal()
    export_requested = Signal()
    cancel_export_requested = Signal()
    context_menu_requested = Signal(int, object)
    verification_requested = Signal(object, str, str)  # refs, run ID, decision
    training_examples_requested = Signal(object, str, object)  # refs, run ID, label
    grouping_requested = Signal(bool, float)
    selected_page_refs_changed = Signal(object)
    clear_selection_requested = Signal()
    select_all_matching_requested = Signal()
    select_group_requested = Signal(int, bool)  # group ID, respect filters
    verify_selected_requested = Signal()
    training_selected_requested = Signal()


    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("detections_workspace")
        self.setMinimumWidth(0)
        self._sort_by = "score"
        self._descending = True
        self._context_group = None
        self._context_action_refs = frozenset()
        self._context_outside_selection = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        # The primary workflow is a named classifier and a one-click scan.
        header = QGridLayout()
        header.setHorizontalSpacing(10)
        header.setVerticalSpacing(8)
        header.addWidget(QLabel("Classifier"), 0, 0)
        self.classifier_combo = QComboBox()
        self.classifier_combo.setObjectName("detections_classifier")
        self.classifier_combo.setMinimumContentsLength(12)
        self.classifier_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        header.addWidget(self.classifier_combo, 0, 1)
        header.setColumnStretch(1, 3)
        header.addWidget(QLabel("Run detections on"), 0, 2)
        self.scan_scope = QComboBox()
        self.scan_scope.setObjectName("detections_scan_scope")
        self.scan_scope.setMinimumContentsLength(14)
        self.scan_scope.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.scan_scope.setToolTip('Applies to the next scan. Training data includes Main and all Train partitions.')
        self.scan_scope.addItem('All data', 'all')
        header.addWidget(self.scan_scope, 0, 3)
        header.setColumnStretch(3, 2)
        self.generate_button = QPushButton("Scan")
        self.generate_button.setIcon(icon("scan", light=True))
        self.generate_button.setObjectName("detections_scan")
        self.generate_button.setProperty("primary", True)
        header.addWidget(self.generate_button, 0, 4)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setIcon(icon("close"))
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        header.addWidget(self.cancel_button, 0, 5)
        self.details_toggle = QToolButton()
        self.details_toggle.setObjectName("detections_details_toggle")
        self.details_toggle.setText("More options")
        self.details_toggle.setCheckable(True)
        self.details_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        header.addWidget(self.details_toggle, 0, 6)
        layout.addLayout(header)
        self.scan_blocker_label = QLabel()
        self.scan_blocker_label.setWordWrap(True)
        self.scan_blocker_label.hide()
        layout.addWidget(self.scan_blocker_label)
        self._scan_clock = StageClock()
        self.scan_progress_bar = QProgressBar()
        self.scan_progress_bar.setObjectName("detections_scan_progress")
        self.scan_progress_bar.setTextVisible(True)
        self.scan_progress_bar.hide()
        layout.addWidget(self.scan_progress_bar)
        self.page_activity = QProgressBar()
        self.page_activity.setRange(0, 0)
        self.page_activity.hide()
        layout.addWidget(self.page_activity)
        self.group_activity_label = QLabel('')
        self.group_activity_label.setWordWrap(True)
        self.group_activity = QProgressBar()
        self.group_activity_label.hide()
        self.group_activity.hide()
        self._group_clock = StageClock()
        layout.addWidget(self.group_activity_label)
        layout.addWidget(self.group_activity)

        # Core scan and filter controls remain visible; only secondary options
        # and the metadata inspector are collapsible.
        self.details_panel = QWidget()
        details_layout = QVBoxLayout(self.details_panel)
        details_layout.setContentsMargins(0, 0, 0, 0)
        header.addWidget(QLabel("Saved scan"), 1, 0)
        self.run_combo = QComboBox()
        self.run_combo.setObjectName("detections_run")
        self.run_combo.setMinimumContentsLength(12)
        self.run_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        header.addWidget(self.run_combo, 1, 1, 1, 3)
        header.addWidget(QLabel("New scan cutoff"), 1, 4, 1, 2, Qt.AlignmentFlag.AlignRight)
        self.scan_threshold = QDoubleSpinBox()
        self.scan_threshold.setObjectName("detections_scan_threshold")
        self.scan_threshold.setRange(0.0, 1.0)
        self.scan_threshold.setDecimals(2)
        self.scan_threshold.setSingleStep(0.05)
        self.scan_threshold.setValue(0.5)
        self.scan_threshold.setToolTip("Only detections at or above this score are stored by the next scan")
        header.addWidget(self.scan_threshold, 1, 6)

        filters = QHBoxLayout()
        filters.addWidget(QLabel("Show scores ≥"))
        self.min_score = QDoubleSpinBox()
        self.min_score.setRange(0.0, 1.0)
        self.min_score.setDecimals(3)
        self.min_score.setSingleStep(0.01)
        self.min_score.setToolTip("Filter saved results only; lower scores require a new scan with a lower cutoff.")
        filters.addWidget(self.min_score)
        filters.addWidget(QLabel("Recording"))
        self.recording_filter = QLineEdit()
        self.recording_filter.setPlaceholderText("Recording ID (exact)")
        filters.addWidget(self.recording_filter, 1)
        self.apply_button = QPushButton("Apply")
        self.apply_button.setIcon(icon("check"))
        filters.addWidget(self.apply_button)
        self.grouping_checkbox = QCheckBox("Group detections")
        self.grouping_checkbox.setObjectName("detections_grouping_enabled")
        self.grouping_checkbox.setChecked(True)
        self.grouping_checkbox.setToolTip(
            "Colour nearby detections in the same recording. "
            "Every detection remains a separate row."
        )
        filters.addWidget(self.grouping_checkbox)
        layout.addLayout(filters)
        options_row = QHBoxLayout()
        options_row.addWidget(QLabel("Max group gap"))
        self.group_gap = QDoubleSpinBox()
        self.group_gap.setObjectName("detections_group_gap")
        self.group_gap.setRange(0.0, 86400.0)
        self.group_gap.setDecimals(3)
        self.group_gap.setSingleStep(1.0)
        self.group_gap.setValue(10.0)
        self.group_gap.setSuffix(" s")
        self.group_gap.setToolTip("Maximum gap between consecutive detection intervals")
        options_row.addWidget(self.group_gap)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setIcon(icon("refresh"))
        self.refresh_button.setToolTip("Reload saved scans")
        options_row.addWidget(self.refresh_button)
        self.select_all_matching_button = QPushButton("Select all")
        self.select_all_matching_button.setIcon(icon("select"))
        self.select_all_matching_button.setObjectName("detections_select_all_matching")
        self.select_all_matching_button.setToolTip(
            "Select every detection matching the applied filters, across all pages"
        )
        self.prev_page_button = QPushButton(icon("back"), "Page")
        self.prev_page_button.setAccessibleName("Previous page")
        self.next_page_button = QPushButton(icon("next"), "Page")
        self.next_page_button.setAccessibleName("Next page")
        self.next_page_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        self.columns_button = QToolButton()
        self.columns_button.setText("Columns…")
        self.columns_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.columns_button.setIcon(icon("settings"))
        self.columns_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.columns_menu = QMenu(self.columns_button)
        self.columns_button.setMenu(self.columns_menu)
        options_row.addWidget(self.columns_button)
        self.group_status = QLabel("")
        self.group_status.setWordWrap(True)
        options_row.addWidget(self.group_status, 1)
        details_layout.addLayout(options_row)
        self.details = QPlainTextEdit()
        self.details.setObjectName("detection_details")
        self.details.setReadOnly(True)
        self.details.setPlainText("Select a result to see its metadata.")
        self.details.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.details.setMinimumHeight(90)
        self.details.setMaximumHeight(190)
        details_layout.addWidget(self.details, 1)
        self.details_panel.hide()
        layout.addWidget(self.details_panel, 1)

        self.status_label = QLabel("Select a classifier to browse saved detections.")
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.count_label = QLabel("0 detections")
        self.count_label.setObjectName("detections_count")
        self.count_label.setStyleSheet("font-size: 17px; font-weight: 600;")
        summary = QHBoxLayout()
        summary.setSpacing(14)
        summary.addWidget(self.count_label)
        summary.addWidget(self.status_label, 1)
        layout.addLayout(summary)

        self.table = DetectionTableView()
        self.table.setObjectName("detections_table")
        self.table_model = DetectionTableModel(self.table)
        self.table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.table.setMinimumHeight(110)
        self.table.setModel(self.table_model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._context_menu_at)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setSectionsClickable(True)
        self.table.horizontalHeader().setSortIndicatorShown(True)
        self.table.horizontalHeader().setSortIndicator(0, Qt.SortOrder.DescendingOrder)
        # Reserve enough space for the recording header on small screens.
        header_view = self.table.horizontalHeader()
        header_view.setMinimumSectionSize(78)
        for column, width in enumerate((78, 78, 180, 140, 78, 96, 78, 78, 106, 130, 152, 80, 80, 86, 78, 126)):
            self.table.setColumnWidth(column, width)
        header_view.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setToolTip(
            "Click a row to inspect it; use Up/Down to browse across pages, "
            "Enter or double-click to listen, or click any column heading to sort "
            "the entire filtered detection list (click again to reverse). "
            "Ctrl-click / Shift-click to select multiple rows, even across pages. "
            "Right-click a selected row to verify every selected detection; "
            "right-click an unselected row to verify only that row."
        )
        # Keep essential score, verification, time and geographical metadata
        # visible. Extra identifiers and interval details are optional.
        for column in (1, 3, 4, 7, 8, 9):
            self.table.hideColumn(column)
        for column, label in enumerate(self.table_model.HEADERS):
            action = self.columns_menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(not self.table.isColumnHidden(column))
            action.toggled.connect(
                lambda checked, col=column: self.table.setColumnHidden(col, not checked)
            )
        layout.addWidget(self.table, 3)

        selection_controls = QHBoxLayout()
        self.selection_count_label = QLabel("0 selected")
        self.selection_count_label.setObjectName("detections_selection_count")
        self.verify_button = QPushButton("Verify…")
        self.verify_button.setIcon(icon("verify"))
        self.verify_button.setObjectName("detections_verify_selected")
        self.verify_button.setEnabled(False)
        self.verify_button.setToolTip("Verify selected detections without changing the classifier")
        self.training_button = QPushButton("Add to training…")
        self.training_button.setIcon(icon("training"))
        self.training_button.setEnabled(False)
        self.training_button.setToolTip("Add selected sounds to the scan classifier; retraining may be required")
        self.clear_selection_button = QPushButton("Clear")
        self.clear_selection_button.setIcon(icon("close"))
        self.clear_selection_button.setObjectName("detections_clear_selection")
        self.clear_selection_button.setEnabled(False)
        self.open_button = QPushButton("Listen")
        self.open_button.setIcon(icon("listen"))
        self.open_button.setToolTip("Open the current detection for listening")
        self.export_button = QPushButton("Export…")
        self.export_button.setIcon(icon("export"))
        self.export_button.setObjectName("detections_export_csv")
        self.export_button.setToolTip("Export all, filtered, or selected detections to CSV")
        self.export_button.setEnabled(False)
        self.cancel_export_button = QPushButton("Cancel export")
        self.cancel_export_button.setIcon(icon("close"))
        self.cancel_export_button.setEnabled(False)
        self.cancel_export_button.hide()
        selection_controls.addWidget(self.selection_count_label)
        selection_controls.addWidget(self.select_all_matching_button)
        selection_controls.addWidget(self.verify_button)
        selection_controls.addWidget(self.training_button)
        selection_controls.addWidget(self.clear_selection_button)
        selection_controls.addStretch(1)
        selection_controls.addWidget(self.export_button)
        layout.addLayout(selection_controls)
        self.action_progress_label = QLabel('')
        self.action_progress_label.setWordWrap(True)
        self.action_progress_bar = QProgressBar()
        self.action_progress_label.hide()
        self.action_progress_bar.hide()
        layout.addWidget(self.action_progress_label)
        layout.addWidget(self.action_progress_bar)
        self.export_status_label = QLabel("")
        self.export_status_label.setWordWrap(True)
        self.export_status_label.hide()
        export_progress = QHBoxLayout()
        export_progress.addWidget(self.export_status_label, 1)
        export_progress.addWidget(self.cancel_export_button)
        layout.addLayout(export_progress)
        self.export_progress_bar = QProgressBar()
        self.export_progress_bar.hide()
        self._export_clock = StageClock()
        layout.addWidget(self.export_progress_bar)

        footer = QHBoxLayout()
        self.prev_button = QPushButton(icon("back"), "")
        self.prev_button.setAccessibleName("Previous detection")
        self.prev_button.setToolTip("Previous detection")
        self.next_button = QPushButton(icon("next"), "")
        self.next_button.setAccessibleName("Next detection")
        self.next_button.setToolTip("Next detection")
        footer.addWidget(self.prev_button)
        footer.addWidget(self.open_button)
        footer.addWidget(self.next_button)
        self.position_label = QLabel("0 / 0")
        footer.addStretch(1)
        footer.addWidget(self.prev_page_button)
        footer.addWidget(self.position_label)
        footer.addWidget(self.next_page_button)
        layout.addLayout(footer)

        self.classifier_combo.currentIndexChanged.connect(
            lambda _: self.classifier_selected.emit(self.classifier_combo.currentData() or "")
        )
        self.run_combo.currentIndexChanged.connect(
            lambda _: self.run_selected.emit(self.run_combo.currentData() or "")
        )
        self.generate_button.clicked.connect(self._start_scan)
        self.refresh_button.clicked.connect(self.refresh_requested)
        self.cancel_button.clicked.connect(self.cancel_requested)
        self.export_button.clicked.connect(self.export_requested)
        self.cancel_export_button.clicked.connect(self.cancel_export_requested)
        self.apply_button.clicked.connect(self._apply_filters)
        self.recording_filter.returnPressed.connect(self._apply_filters)
        self.table.selectionModel().currentRowChanged.connect(
            lambda current, _: self.detection_row_selected.emit(current.row())
        )
        self.table.selectionModel().selectionChanged.connect(self._emit_page_selection)
        self.select_all_matching_button.clicked.connect(self.select_all_matching_requested)
        self.verify_button.clicked.connect(self.verify_selected_requested)
        self.training_button.clicked.connect(self.training_selected_requested)
        self.clear_selection_button.clicked.connect(self.clear_selection_requested)
        self.table.doubleClicked.connect(lambda _: self.open_requested.emit())
        self.table.open_at_selection.connect(self.open_requested)
        self.table.previous_at_boundary.connect(self.previous_requested)
        self.table.next_at_boundary.connect(self.next_requested)
        self.table.horizontalHeader().sectionClicked.connect(self._sort_column)
        self.group_gap.editingFinished.connect(self._apply_grouping)
        self.details_toggle.toggled.connect(self._toggle_details)
        self.grouping_checkbox.toggled.connect(self._grouping_toggled)
        self.prev_button.clicked.connect(self.previous_requested)
        self.next_button.clicked.connect(self.next_requested)
        self.open_button.clicked.connect(self.open_requested)
        self.prev_page_button.clicked.connect(lambda: self.page_requested.emit(-1))
        self.next_page_button.clicked.connect(lambda: self.page_requested.emit(1))
        self.set_navigation(0, 0, 0, 0)
        self.generate_button.setEnabled(False)
        self.set_filters_enabled(False)
        self.set_grouping_available(False)
        self.set_selection_state(0, available=False)

    def set_scan_availability(self, blocker):
        self.generate_button.setEnabled(blocker is None)
        self.generate_button.setToolTip(blocker or "Scan saved embeddings with this classifier")
        self.scan_blocker_label.setText(blocker or '')
        self.scan_blocker_label.setVisible(blocker is not None)

    def _start_scan(self):
        self.generate_requested.emit(self.scan_threshold.value())

    def _toggle_details(self, expanded):
        self.details_panel.setVisible(expanded)
        self.details_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )

    def _grouping_toggled(self, enabled):
        self.group_gap.setEnabled(enabled and self.grouping_checkbox.isEnabled())
        self._apply_grouping()

    def _apply_grouping(self):
        if self.grouping_checkbox.isEnabled():
            self.grouping_requested.emit(self.grouping_checkbox.isChecked(), self.group_gap.value())

    def set_grouping_available(self, available):
        self.grouping_checkbox.setEnabled(available)
        self.group_gap.setEnabled(available and self.grouping_checkbox.isChecked())

    def set_grouping_state(self, enabled, *, message="Grouping off", busy=False):
        with QSignalBlocker(self.grouping_checkbox):
            self.grouping_checkbox.setChecked(bool(enabled))
        self.group_gap.setEnabled(self.grouping_checkbox.isEnabled() and enabled and not busy)
        self.group_status.setText(message)
        self._group_clock.reset()
        self.group_activity_label.setText(message)
        self.group_activity_label.setVisible(busy)
        self.group_activity.setRange(0, 0)
        self.group_activity.setVisible(busy)

    def update_grouping_progress(self, assigned, total):
        timing = self._group_clock.update('Grouping', assigned, total)
        message = f'Grouping: {assigned:,} / {total:,} detections…'
        if total:
            self.group_activity.setRange(0, 1000)
            self.group_activity.setValue(min(999, 1000 * assigned // total))
            self.group_activity.setFormat('%p%')
        if assigned >= total:
            message = 'Finalising temporal groups…'
        elif timing.remaining is not None:
            message += ' · Estimated remaining: ' + format_duration(timing.remaining)
        self.group_status.setText(message)
        self.group_activity_label.setText(message)

    def _verification_actions(self, menu, run, refs):
        for decision in VERIFICATION_STATES[1:] + VERIFICATION_STATES[:1]:
            text = "Clear verification" if decision == "Unreviewed" else decision
            action = menu.addAction(text)
            action.triggered.connect(
                lambda _checked=False, value=decision:
                    self.verification_requested.emit(refs, run.run_id, value)
            )

    def _training_actions(self, menu, run, refs):
        for text, label in (("Add as target sounds", BinaryLabel.POSITIVE),
                            ("Add as other sounds", BinaryLabel.NEGATIVE)):
            action = menu.addAction(text)
            action.triggered.connect(
                lambda _checked=False, value=label:
                    self.training_examples_requested.emit(refs, run.run_id, value)
            )

    def show_selection_verification_menu(self, run, refs):
        menu = QMenu(self.verify_button)
        menu.addSection(f"Verify {len(refs):,} detections")
        self._verification_actions(menu, run, refs)
        menu.exec(self.verify_button.mapToGlobal(self.verify_button.rect().bottomLeft()))

    def show_training_menu(self, run, refs):
        menu = QMenu(self.training_button)
        menu.addSection(f"Add {len(refs):,} sounds to scan classifier")
        self._training_actions(menu, run, refs)
        menu.exec(self.training_button.mapToGlobal(self.training_button.rect().bottomLeft()))

    def _context_menu_at(self, position):
        """Ask the controller for actions scoped to this row."""
        index = self.table.indexAt(position)
        if not index.isValid():
            return
        # Preserve any Ctrl/Shift multi-selection. Right-click changes the
        # inspected row only; it must not silently replace the bulk selection.
        with QSignalBlocker(self.table.selectionModel()):
            self.table.selectionModel().setCurrentIndex(
                index, QItemSelectionModel.SelectionFlag.NoUpdate
            )
        self.context_menu_requested.emit(
            index.row(), self.table.viewport().mapToGlobal(position)
        )

    def _emit_page_selection(self, *_):
        selected = tuple(
            self.table_model.rows[index.row()].ref
            for index in self.table.selectionModel().selectedRows()
            if 0 <= index.row() < len(self.table_model.rows)
        )
        self.selected_page_refs_changed.emit(selected)

    def set_selection_state(self, count, *, available=True, busy=False, can_train=False, saving=False):
        self.selection_count_label.setText(
            f"{count:,} selected" + (" · saving verification…" if saving else " · selecting…" if busy else "")
        )
        self.clear_selection_button.setEnabled(count > 0 or busy)
        self.verify_button.setEnabled(available and count > 0 and not busy and not saving)
        self.training_button.setEnabled(available and count > 0 and not busy and not saving and can_train)
        self.select_all_matching_button.setEnabled(available and not busy)

    def set_context_group(self, group):
        self._context_group = group

    def set_context_action_refs(self, refs, *, outside_selection=False):
        """Snapshot which detections the actions will affect."""
        self._context_action_refs = frozenset(refs)
        self._context_outside_selection = bool(outside_selection)

    def move_current_to_row(self, row):
        """Navigate the inspector without changing the bulk selection."""
        index = self.table_model.index(row, 0)
        if index.isValid():
            self.table.selectionModel().setCurrentIndex(
                index, QItemSelectionModel.SelectionFlag.NoUpdate
            )
            self.table.scrollTo(index)

    def restore_bulk_selection(self, rows, selected_refs):
        """Update highlights without replacing the current inspected row."""
        selected = set(selected_refs)
        selection_model = self.table.selectionModel()
        with QSignalBlocker(selection_model):
            selection_model.clearSelection()
            selection = QItemSelection()
            for row_index, detection in enumerate(rows):
                if detection.ref in selected:
                    selection.select(
                        self.table_model.index(row_index, 0),
                        self.table_model.index(row_index, len(self.table_model.FIELDS) - 1),
                    )
            if not selection.isEmpty():
                selection_model.select(
                    selection, QItemSelectionModel.SelectionFlag.Select
                )

    def show_verification_menu(self, global_position, detection, run, *, can_train=False, can_verify=True):
        """The same actions as the toolbar, scoped to the clicked selection."""
        menu = QMenu(self.table)
        context_refs = self._context_action_refs or frozenset((detection.ref,))
        multiple = len(context_refs) > 1
        group = self._context_group
        if group is not None:
            group_action = menu.addAction(
                f"Select entire temporal group {group.group_id} "
                f"({group.detection_count:,} detections)"
            )
            group_action.triggered.connect(
                lambda _checked=False, gid=group.group_id:
                    self.select_group_requested.emit(gid, False)
            )
            matching_action = menu.addAction("Select matching members of this group")
            matching_action.triggered.connect(
                lambda _checked=False, gid=group.group_id:
                    self.select_group_requested.emit(gid, True)
            )
            menu.addSeparator()
        clear_action = menu.addAction("Clear bulk selection")
        clear_action.triggered.connect(self.clear_selection_requested)
        menu.addSeparator()

        if multiple:
            menu.addSection(f"Verify {len(context_refs):,} selected detections")
        elif self._context_outside_selection:
            menu.addSection("This detection only (outside selection)")
        if can_verify:
            self._verification_actions(menu, run, context_refs)
        if can_train:
            self._training_actions(menu.addMenu("Add to training examples…"), run, context_refs)
        menu.exec(global_position)

    def _apply_filters(self):
        self.filters_requested.emit(self.min_score.value(), self.recording_filter.text().strip())

    def _sort_column(self, column):
        # The table only contains a database page. Sorting MUST be delegated
        # to the controller/store, never QTableView's page-local sort().
        if not 0 <= column < len(self.table_model.FIELDS):
            return
        new_sort = self.table_model.FIELDS[column]
        if new_sort == "group" and not self.grouping_checkbox.isChecked():
            self.group_status.setText("Enable temporal grouping before sorting by Group.")
            self.set_sort_indicator(self._sort_by, self._descending)
            return
        descending = (not self._descending) if new_sort == self._sort_by else (new_sort == "score")
        self.set_sort_indicator(new_sort, descending)
        self.sort_requested.emit(new_sort, descending)

    def set_sort_indicator(self, sort_by, descending):
        self._sort_by, self._descending = sort_by, bool(descending)
        try:
            column = self.table_model.FIELDS.index(sort_by)
        except ValueError:
            return
        self.table.horizontalHeader().setSortIndicator(
            column, Qt.SortOrder.DescendingOrder if descending else Qt.SortOrder.AscendingOrder
        )

    def set_classifiers(self, definitions, selected_id):
        self.classifier_combo.blockSignals(True)
        self.classifier_combo.clear()
        self.classifier_combo.addItem("Select classifier", "")
        for definition in definitions:
            self.classifier_combo.addItem(definition.name, definition.classifier_id)
        index = self.classifier_combo.findData(selected_id)
        self.classifier_combo.setCurrentIndex(max(0, index))
        self.classifier_combo.blockSignals(False)

    def set_scan_scopes(self, choices):
        previous = self.scan_scope.currentData()
        self.scan_scope.clear()
        for key, name in choices:
            self.scan_scope.addItem(name, key)
        self.scan_scope.setCurrentIndex(max(0, self.scan_scope.findData(previous)))

    def set_runs(self, runs, selected_id, *, current_model_id=None, model_state="unknown"):
        self.run_combo.blockSignals(True)
        self.run_combo.clear()
        for run in runs:
            if model_state == "ready":
                provenance = "Current model" if run.model_id == current_model_id else "Historical model"
            elif model_state == "missing":
                provenance = "No fitted model saved"
            elif model_state == "checking":
                provenance = "Checking model…"
            elif model_state == "error":
                provenance = "Model status unavailable"
            else:
                provenance = "Model not checked"
            name = (f"{run.created_at[:19]} · {run.detection_count:,} detected / {run.scored_count:,} scored "
                    f"· {run.scope} · ≥{run.threshold:.2f} · {provenance}")
            self.run_combo.addItem(name, run.run_id)
        index = self.run_combo.findData(selected_id)
        self.run_combo.setCurrentIndex(max(0, index)) if runs else None
        self.run_combo.blockSignals(False)

    def set_filters_enabled(self, enabled, minimum=0.0):
        self.min_score.setEnabled(enabled)
        self.recording_filter.setEnabled(enabled)
        self.apply_button.setEnabled(enabled)
        self.min_score.setMinimum(minimum)
        if self.min_score.value() < minimum:
            self.min_score.setValue(minimum)

    def show_page(self, rows, metadata, *, selected_row=None, groups=None,
                  selected_refs=()):
        # Model resets and programmatic selection must not look like a user's
        # row click. The controller explicitly updates the inspector after
        # populating the page and only requests audio on user navigation.
        with QSignalBlocker(self.table.selectionModel()):
            self.table_model.set_page(rows, metadata, groups)
            selected = set(selected_refs)
            selection = QItemSelection()
            for row_index, detection in enumerate(rows):
                if detection.ref in selected:
                    selection.select(
                        self.table_model.index(row_index, 0),
                        self.table_model.index(row_index, len(self.table_model.FIELDS) - 1),
                    )
            if not selection.isEmpty():
                self.table.selectionModel().select(
                    selection, QItemSelectionModel.SelectionFlag.Select
                )
            if selected_row is not None and 0 <= selected_row < len(rows):
                index = self.table_model.index(selected_row, 0)
                self.table.selectionModel().setCurrentIndex(
                    index, QItemSelectionModel.SelectionFlag.NoUpdate
                )
                self.table.scrollTo(index)

    def set_navigation(self, position, total, page, page_count):
        self.position_label.setText(f"Page {page + 1} / {max(1, page_count)}")
        self.position_label.setToolTip(f"Detection {position:,} of {total:,}")
        self.count_label.setText(f"{total:,} detection" + ("" if total == 1 else "s"))
        self.prev_button.setEnabled(position > 1)
        self.next_button.setEnabled(0 < position < total)
        self.prev_page_button.setEnabled(page > 0)
        self.next_page_button.setEnabled(page + 1 < page_count)
        self.open_button.setEnabled(position > 0)

    def show_details(self, run, detection, metadata, *, group=None):
        if run is None or detection is None or metadata is None:
            self.details.setPlainText("Select a result to see its metadata.")
            return
        lines = [
            f"Recording: {metadata['recording']}",
            f"Recording ID: {detection.ref.recording_id}",
            f"Chunk: {detection.ref.chunk_index}",
            f"Score: {detection.score:.4f}",
            f"Verification: {metadata['verification']}",
        ]
        for label, field in (
            ("Start (s)", "start_s"), ("End (s)", "end_s"),
            ("Duration (s)", "duration_s"), ("Device ID", "device_id"),
            ("Card ID", "card_id"), ("Location", "location"), ("Latitude", "latitude"),
            ("Longitude", "longitude"), ("Capture time (UTC)", "capture_start"),
            ("Partition", "partition_id"), ("Partition name", "partition_name"),
        ):
            value = metadata.get(field)
            lines.append(f"{label}: {value if value is not None else '—'}")
        if group is not None:
            lines.extend((
                "", f"Temporal group: {group.group_id}",
                f"Group detections: {group.detection_count:,}",
                f"Group interval (nominal): {group.start_s:.2f}–{group.end_s:.2f} s",
            ))
        lines.extend((
            "", "Prediction provenance:",
            f"Classifier: {run.classifier_id}",
            f"Model version: {run.model_id[:16]}…",
            f"Pipeline hash: {run.embedding_space.pipeline_hash}",
            f"Embedding: {run.embedding_space.embedding_name}",
            f"Scanned: {run.scored_count:,} embeddings",
            f"Scan cutoff: {run.threshold:.2f}",
            f"Scan date: {run.created_at}",
            f"Source: {metadata.get('source_status', 'Unknown')}",
        ))
        self.details.setPlainText("\n".join(lines))

    def set_page_loading(self, loading):
        self.page_activity.setVisible(loading)

    def set_action_progress(self, state):
        self.action_progress_label.setVisible(state is not None)
        self.action_progress_bar.setVisible(state is not None)
        if state is None:
            return
        self.action_progress_label.setText(state.status)
        if not state.total:
            self.action_progress_bar.setRange(0, 0)
        else:
            self.action_progress_bar.setRange(0, 1000)
            self.action_progress_bar.setValue(min(1000, 1000 * state.completed // state.total))
            self.action_progress_bar.setFormat('%p%')

    def start_scan_progress(self):
        self._scan_clock.reset()
        self.scan_progress_bar.setRange(0, 0)
        self.scan_progress_bar.show()

    def update_scan_progress(self, progress):
        # Reading cache files is often slower than inference. Display that work
        # as well, without pretending that loaded vectors have been scored.
        done = max(progress.scored_count, progress.loaded_count or 0)
        total = progress.total_count
        if not total or done > total:
            self.scan_progress_bar.setRange(0, 0)
            self._scan_clock.reset()
            return
        timing = self._scan_clock.update("scan", done, total)
        self.scan_progress_bar.setRange(0, 100)
        # Only the completed transaction can establish true completion.
        self.scan_progress_bar.setValue(min(99, 100 * done // total))
        text = "%p%"
        if timing.remaining is not None and done < total:
            text += " · Estimated time remaining: " + format_duration(timing.remaining)
        elif done >= total:
            text += " · Finishing scan…"
        self.scan_progress_bar.setFormat(text)

    def finish_scan_progress(self):
        self.scan_progress_bar.hide()
        self._scan_clock.reset()

    def show_status(self, message):
        self.status_label.setText(message)
        self.status_label.setVisible(bool(message))

    def choose_csv_export(self, run, matching_count, selected_count=0, *, filters_active=False):
        """Ask for export scope and destination on the Qt main thread."""
        dialog = QDialog(self)
        dialog.setWindowTitle("Export detections to CSV")
        contents = QVBoxLayout(dialog)
        contents.addWidget(QLabel(
            f"Saved scan: {run.created_at[:19]}\n"
            f"{run.detection_count:,} stored detections. "
            "Only scores retained by the scan can be exported."
        ))
        all_radio = QRadioButton("All detections in this saved scan")
        filtered_radio = QRadioButton(
            f"Currently applied filters ({matching_count:,} matching, all pages)"
        )
        selected_radio = QRadioButton(
            f"Selected detections ({selected_count:,}, across all pages)"
        )
        selected_radio.setEnabled(selected_count > 0)
        if selected_count > 0:
            selected_radio.setChecked(True)
        elif filters_active:
            filtered_radio.setChecked(True)
        else:
            all_radio.setChecked(True)
        contents.addWidget(all_radio)
        contents.addWidget(filtered_radio)
        contents.addWidget(selected_radio)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        contents.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return None
        suggested = f"detections-{run.run_id[:8]}.csv"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save detections as CSV", suggested, "CSV files (*.csv)"
        )
        if not filename:
            return None
        destination = Path(filename)
        if not destination.suffix:
            destination = destination.with_suffix(".csv")
        scope = ("selected" if selected_radio.isChecked() else
                 "filtered" if filtered_radio.isChecked() else "all")
        return destination, scope

    def set_export_state(self, *, available, running, cancelling=False):
        self.export_button.setEnabled(bool(available and not running))
        self.cancel_export_button.setEnabled(bool(running and not cancelling))
        self.cancel_export_button.setVisible(bool(running))
        if not running:
            self._export_clock.reset()
            self.export_progress_bar.hide()
        elif self.export_progress_bar.isHidden() or cancelling:
            self.export_progress_bar.setRange(0, 0)
            self.export_progress_bar.show()

    def update_export_progress(self, completed, total):
        timing = self._export_clock.update('CSV export', completed, total)
        if total:
            self.export_progress_bar.setRange(0, 1000)
            self.export_progress_bar.setValue(min(999, 1000 * completed // total))
            self.export_progress_bar.setFormat('%p%')
        status = f'Exporting CSV: {completed:,} / {total:,} detections'
        if completed >= total:
            status = 'Finalising CSV export…'
        elif timing.remaining is not None:
            status += ' · Estimated remaining: ' + format_duration(timing.remaining)
        self.show_export_status(status)

    def show_export_status(self, message):
        self.export_status_label.setText(message)
        self.export_status_label.setVisible(bool(message))

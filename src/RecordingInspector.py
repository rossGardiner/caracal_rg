"""Read-only recording tree and properties, populated by worker snapshots."""
from pathlib import Path

from PySide6.QtCore import QAbstractItemModel, QModelIndex, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QLabel, QPushButton, QHeaderView,
                               QScrollArea, QSplitter, QTreeView, QVBoxLayout, QWidget)

from src.ApplicationIcons import icon
from src.RecordingInspection import InventoryInspection, duration_text


class RecordingTreeModel(QAbstractItemModel):
    """Virtual child rows backed directly by immutable inventory records."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.snapshot = InventoryInspection()

    def replace(self, snapshot):
        self.beginResetModel()
        self.snapshot = snapshot
        self.endResetModel()

    def columnCount(self, parent=QModelIndex()):
        return 3

    def rowCount(self, parent=QModelIndex()):
        if not parent.isValid():
            return len(self.snapshot.recordings)
        if parent.column() != 0 or parent.internalId() != 0:
            return 0
        return len(self.snapshot.recordings[parent.row()].paths)

    def index(self, row, column, parent=QModelIndex()):
        if not self.hasIndex(row, column, parent):
            return QModelIndex()
        return self.createIndex(row, column, parent.row() + 1 if parent.isValid() else 0)

    def parent(self, index):
        if not index.isValid() or index.internalId() == 0:
            return QModelIndex()
        return self.createIndex(index.internalId() - 1, 0, 0)

    def recording(self, index):
        if not index.isValid():
            return None
        row = index.internalId() - 1 if index.internalId() else index.row()
        return self.snapshot.recordings[row]

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        record = self.recording(index)
        if index.internalId():
            path = record.paths[index.row()]
            if role == Qt.ItemDataRole.ToolTipRole:
                return path
            return Path(path).name if role == Qt.ItemDataRole.DisplayRole and index.column() == 0 else None
        if role == Qt.ItemDataRole.DisplayRole:
            return (record.name, duration_text(record.duration), f'{len(record.paths):,}')[index.column()]
        return None

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if (orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole
                and 0 <= section < 3):
            return ('Recording / audio file', 'Duration', 'Files')[section]
        return None


class RecordingInspector(QWidget):
    preview_requested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._preview_allowed = False
        self._allow_unidentified = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        split = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(split)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 10, 0)
        self.count = QLabel('No recordings selected.')
        left_layout.addWidget(self.count)
        self.tree = QTreeView()
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.model = RecordingTreeModel(self.tree)
        self.tree.setModel(self.model)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(1, 95)
        self.tree.setColumnWidth(2, 65)
        left_layout.addWidget(self.tree, 1)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(10, 0, 0, 0)
        heading = QLabel('Dataset overview')
        heading.setStyleSheet('font-weight: 600;')
        right_layout.addWidget(heading)
        metadata = QScrollArea()
        metadata.setFrameShape(QScrollArea.Shape.NoFrame)
        metadata.setWidgetResizable(True)
        metadata.setObjectName('recording_metadata')
        body = QWidget()
        body.setObjectName('recording_properties')
        properties = QVBoxLayout(body)
        properties.setContentsMargins(0, 0, 6, 0)
        metadata.setWidget(body)
        right_layout.addWidget(metadata, 1)
        self.summary = QLabel()
        self.details = QLabel()
        for label in (self.summary, self.details):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            properties.addWidget(label)
        properties.addStretch()
        self.listen = QPushButton(icon('listen'), 'Listen to start')
        self.listen.setToolTip('Preview the first processing chunk of the selected recording.')
        self.listen.clicked.connect(self._listen)
        right_layout.addWidget(self.listen)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([600, 360])
        self.setMinimumHeight(185)
        self.tree.selectionModel().currentChanged.connect(self._selection_changed)
        self.replace(InventoryInspection())

    def replace(self, snapshot):
        current = self.model.recording(self.tree.currentIndex())
        event = current.event_id if current else None
        self.model.replace(snapshot)
        n = len(snapshot.recordings)
        self.count.setText(f'{n:,} recordings · {snapshot.file_references:,} audio file references')
        self.summary.setText(f'Total duration: {duration_text(snapshot.total_duration)}\n'
                             f'Devices identified: {snapshot.devices:,} · '
                             f'Recordings with GPS: {snapshot.with_gps:,}\nDates: {snapshot.date_range}')
        if event is not None:
            row = next((i for i, r in enumerate(snapshot.recordings) if r.event_id == event), None)
            if row is not None:
                self.tree.setCurrentIndex(self.model.index(row, 0))
        self._selection_changed()

    def set_preview_allowed(self, allowed, *, allow_unidentified=False):
        if (self._preview_allowed, self._allow_unidentified) != (allowed, allow_unidentified):
            self._preview_allowed = allowed
            self._allow_unidentified = allow_unidentified
            self._selection_changed()

    def _selection_changed(self, *_):
        index = self.tree.currentIndex()
        record = self.model.recording(index)
        if record is None:
            self.details.setText('Select a recording to inspect its metadata.')
        elif index.internalId():
            self.details.setText(f'Audio file\n{record.paths[index.row()]}\n\nRecording: {record.name}')
        else:
            self.details.setText(f'{record.name}\nDuration: {duration_text(record.duration)} · '
                                 f'Audio files: {len(record.paths):,}\nDate: {record.date}\n'
                                 f'Device: {record.device} · Card: {record.card}\n'
                                 f'GPS: {record.coordinates}\nSample rate: {record.sample_rate} · '
                                 f'Channels: {record.channels}\nAudio: {record.availability}'
                                 + (f'\nSyslog: {record.syslog}' if record.syslog else ''))
        self.listen.setEnabled(bool(self._preview_allowed and record
                                    and (record.preview_id or self._allow_unidentified)
                                    and not index.internalId()))

    def _listen(self):
        record = self.model.recording(self.tree.currentIndex())
        if self.listen.isEnabled() and record:
            self.preview_requested.emit(record.preview_id or record.event_id)

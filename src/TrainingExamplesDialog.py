"""Inspect and correct the durable human labels, without a second label store."""
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QHeaderView,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from src.ApplicationIcons import icon
from src.ActiveLearner import BinaryLabel


class TrainingExamplesDialog(QDialog):
    PAGE_SIZE = 100

    def __init__(self, controller, *, positive, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.classifier_id = controller.model.selected_classifier_id
        self.preview_ref = None
        self.page = 0
        self.setWindowTitle('Training examples')
        self.resize(720, 450)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.filter = QComboBox()
        self.filter.addItem('All human labels', None)
        self.filter.addItem('Target sounds', BinaryLabel.POSITIVE)
        self.filter.addItem('Other sounds', BinaryLabel.NEGATIVE)
        self.filter.setCurrentIndex(1 if positive else 2)
        self.filter.currentIndexChanged.connect(self._reset_page)
        row.addWidget(self.filter)
        self.count = QLabel()
        row.addWidget(self.count)
        row.addStretch()
        layout.addLayout(row)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(('Recording', 'Chunk', 'Label'))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self.table)
        pages = QHBoxLayout()
        self.previous = QPushButton(icon('back'), 'Previous page')
        self.previous.clicked.connect(lambda: self._move(-1))
        self.next = QPushButton(icon('next'), 'Next page')
        self.next.clicked.connect(lambda: self._move(1))
        pages.addWidget(self.previous)
        pages.addWidget(self.next)
        pages.addStretch()
        layout.addLayout(pages)
        actions = QHBoxLayout()
        self.listen = QPushButton(icon('listen'), 'Listen')
        self.listen.clicked.connect(self._listen)
        self.target = QPushButton(icon('check'), 'Mark target')
        self.target.clicked.connect(lambda: self._edit(BinaryLabel.POSITIVE))
        self.other = QPushButton(icon('close'), 'Mark other')
        self.other.clicked.connect(lambda: self._edit(BinaryLabel.NEGATIVE))
        self.remove = QPushButton(icon('trash'), 'Remove label')
        self.remove.clicked.connect(lambda: self._edit(None))
        for button in (self.listen, self.target, self.other, self.remove):
            actions.addWidget(button)
        close = QPushButton(icon('close'), 'Close')
        close.clicked.connect(self.reject)
        actions.addWidget(close)
        layout.addLayout(actions)
        self.rows = []
        self.controller.label_edit_finished.connect(self._edit_finished)
        self.finished.connect(self._disconnect_edit)
        self._refresh()

    def _definition(self):
        model = self.controller.model
        definition = model.selected_classifier
        if (definition is None or definition.classifier_id != self.classifier_id
                or self.controller.is_busy):
            return None
        return definition

    def _reset_page(self, *_):
        self.page = 0
        self._refresh()

    def _move(self, delta):
        self.page += delta
        self._refresh()

    def _refresh(self):
        definition = self._definition()
        wanted = self.filter.currentData()
        matches = definition.labels_for(wanted) if definition else ()
        self.page = min(max(0, self.page), max(0, (len(matches) - 1) // self.PAGE_SIZE))
        start = self.page * self.PAGE_SIZE
        self.rows = matches[start:start + self.PAGE_SIZE]
        self.table.clearSelection()
        self.table.setRowCount(len(self.rows))
        for row, item in enumerate(self.rows):
            for col, value in enumerate((item.ref.recording_id, item.ref.chunk_index,
                                         'Target' if item.label == BinaryLabel.POSITIVE else 'Other')):
                self.table.setItem(row, col, QTableWidgetItem(str(value)))
        self.count.setText(f'{start + 1 if self.rows else 0}–{start + len(self.rows)} of {len(matches):,}')
        self.previous.setEnabled(start > 0)
        self.next.setEnabled(start + len(self.rows) < len(matches))
        self._update_buttons()

    def _selected(self):
        selected = self.table.selectionModel().selectedRows()
        row = selected[0].row() if selected else -1
        return self.rows[row] if 0 <= row < len(self.rows) else None

    def _update_buttons(self):
        # Selection changes can be emitted during construction/repopulation.
        if not hasattr(self, 'remove'):
            return
        item = self._selected()
        valid = item is not None and self._definition() is not None
        self.listen.setEnabled(valid)
        self.remove.setEnabled(valid)
        self.target.setEnabled(valid and item.label != BinaryLabel.POSITIVE)
        self.other.setEnabled(valid and item.label != BinaryLabel.NEGATIVE)

    def _listen(self):
        item = self._selected()
        if item is not None and self._definition() is not None:
            self.preview_ref = item.ref
            self.accept()  # Close modal before opening the shared audio player.

    def _edit(self, label):
        item, definition = self._selected(), self._definition()
        if item is None or definition is None:
            return
        ok, message = self.controller.set_labels(
            self.classifier_id, (item.ref,), definition.embedding_space, label)
        if not ok:
            QMessageBox.warning(self, 'Could not update label', message)
            return
        self.count.setText(message)
        self._update_buttons()
        self.previous.setEnabled(False)
        self.next.setEnabled(False)
        self.filter.setEnabled(False)

    def _disconnect_edit(self, _result):
        self.controller.label_edit_finished.disconnect(self._edit_finished)

    def _edit_finished(self, _success, _message):
        if self.isVisible():
            self.filter.setEnabled(True)
            self._refresh()

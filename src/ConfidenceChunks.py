"""Paged, reviewable chunks for a fixed confidence distribution."""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSizePolicy,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from src.ApplicationIcons import icon
from src.ConfidenceIndex import ConfidenceRows
from src.LearningMetrics import CONFIDENCE_BINS


class ConfidenceChunks(QWidget):
    selection_changed = Signal()
    browse = Signal(object, int)
    PAGE_SIZE = 100

    def __init__(self):
        super().__init__()
        self._scores = None
        self._bins = ()
        self._rows = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(('Score', 'Recording', 'Start (s)'))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.table.cellDoubleClicked.connect(self._browse)
        layout.addWidget(self.table, 1)
        footer = QHBoxLayout()
        self.position = QLabel()
        footer.addWidget(self.position, 1)
        self.previous = QPushButton(icon('back'), 'Previous')
        self.next = QPushButton(icon('next'), 'Next')
        self.previous.clicked.connect(lambda: self._show_page(self._offset - self.PAGE_SIZE))
        self.next.clicked.connect(lambda: self._show_page(self._offset + self.PAGE_SIZE))
        footer.addWidget(self.previous)
        footer.addWidget(self.next)
        layout.addLayout(footer)
        self.reset('No scores yet.')

    def reset(self, message=''):
        self._scores = self._metadata = self.selection = None
        self._rows = []
        self.table.setRowCount(0)
        self.previous.setEnabled(False)
        self.next.setEnabled(False)
        self.position.clear()
        self.status.setText(message)
        self.selection_changed.emit()

    def set_range(self, bins):
        self._bins = bins
        if self._scores is not None:
            self._filter()

    def set_scores(self, scores, metadata):
        self._scores = scores
        self._metadata = metadata
        self._filter()

    def _filter(self):
        self.selection = ConfidenceRows(self._scores, self._bins or range(CONFIDENCE_BINS))
        self._show_page(0)
        self.selection_changed.emit()

    def _show_page(self, offset):
        total = len(self.selection)
        try:
            self._rows = self.selection.page(offset, self.PAGE_SIZE)
        except OSError as exc:
            self.reset(f'Could not read scores: {exc}')
            return
        self._offset = offset
        end = offset + len(self._rows)
        self.previous.setEnabled(offset > 0)
        self.next.setEnabled(end < total)
        self.position.setText(f'{offset+1:,}–{end:,} of {total:,}' if total else '0 chunks')
        source = 'Rescored on open · ' if self._scores.rebuilt else ''
        self.status.setText(source + ('Double-click to review' if total else 'No chunks in this selection.'))
        self.table.setRowCount(0)
        self.table.setRowCount(len(self._rows))
        for row, (ref, score) in enumerate(self._rows):
            values = self._metadata.resolve_ref(self._metadata.space, ref)
            start = values['start_s']
            time = f'{start:,.2f}' if start is not None else f'#{ref.chunk_index}'
            for col, text in enumerate((f'{score:.4f}', values['recording'], time)):
                cell = QTableWidgetItem(text)
                cell.setToolTip(f"{values['recording']} · chunk {ref.chunk_index}\n{ref.recording_id}")
                if col != 1:
                    cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, cell)
        self.table.scrollToTop()

    def _browse(self, row, column):
        if 0 <= row < len(self._rows):
            self.browse.emit(self.selection, self._offset + row)

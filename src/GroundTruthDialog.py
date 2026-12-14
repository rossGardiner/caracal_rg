"""Select species from a label folder and create Test partitions in one operation."""
from collections import Counter
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from src.ApplicationIcons import icon
from src.GroundTruthImport import prepare_import, read_labels


class GroundTruthDialog(QDialog):
    def __init__(self, catalog, context, parent=None):
        super().__init__(parent)
        self.catalog, self.context = catalog, context
        self.files, self.result_catalog = (), None
        self.setWindowTitle('Import ground truth')
        self.resize(580, 400)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        source = QHBoxLayout()
        choose = QPushButton('Choose label folder…')
        choose.setIcon(icon('folder'))
        choose.clicked.connect(self._folder)
        source.addWidget(choose)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        source.addWidget(self.summary, 1)
        layout.addLayout(source)
        description = QLabel('Import positive chunks into one Test partition per selected species.')
        description.setWordWrap(True)
        layout.addWidget(description)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(['Species', 'Events'])
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 100)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.commit = buttons.addButton('Import', QDialogButtonBox.ButtonRole.AcceptRole)
        self.commit.setIcon(icon('import', light=True))
        self.commit.setProperty('primary', True)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self._import)
        layout.addWidget(buttons)
        self.table.itemChanged.connect(self._changed)
        self._changed()

    def _folder(self):
        self.load_source(QFileDialog.getExistingDirectory(self, 'Label folder'))

    def load_source(self, path):
        if not path:
            return
        self.files = ()
        self.table.setRowCount(0)
        self.summary.setText(Path(path).name)
        self._changed()
        try:
            self.files = read_labels(path, self.context)
        except (ValueError, OSError, RuntimeError) as exc:
            self.status.setText(str(exc))
            self.status.show()
            return
        counts = Counter(event[2] for f in self.files for event in f.events)
        self.summary.setText(f'{Path(path).name} · {len(self.files)} WAVs')
        self.table.blockSignals(True)
        self.table.setRowCount(len(counts))
        for row, name in enumerate(sorted(counts)):
            item = QTableWidgetItem(name)
            item.setCheckState(Qt.CheckState.Checked)
            self.table.setItem(row, 0, item)
            self.table.setItem(row, 1, QTableWidgetItem(str(counts[name])))
        self.table.blockSignals(False)
        self._changed()

    def _selected(self):
        return [self.table.item(i, 0).text() for i in range(self.table.rowCount())
                if self.table.item(i, 0).checkState() == Qt.CheckState.Checked]

    def _changed(self, *_):
        self.status.hide()
        self.commit.setEnabled(bool(self._selected()))

    def _import(self):
        try:
            self.result_catalog = prepare_import(self.catalog, self.context, self.files, self._selected())
        except ValueError as exc:
            self.status.setText(str(exc))
            self.status.show()
            return
        self.accept()

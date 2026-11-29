"""Shared model selection, used by both application modes."""
from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QLabel, QListWidget, QMessageBox, QPushButton, QVBoxLayout)
from src import ModelLibraryText as Text
from src.ErrorDialogs import show_error


class ModelLibraryDialog(QDialog):
    def __init__(self, library, signature, parent=None):
        super().__init__(parent)
        self.library, self.signature = library, signature
        self.selected_directory = None
        self.setWindowTitle(Text.LIBRARY)
        layout = QVBoxLayout(self)
        self.empty = QLabel(Text.EMPTY)
        layout.addWidget(self.empty)
        self.items = QListWidget()
        layout.addWidget(self.items)
        tools = QHBoxLayout()
        for label, callback in ((Text.IMPORT, self.import_model), (Text.OPEN_FOLDER, self.open_folder)):
            button = QPushButton(label)
            button.clicked.connect(callback)
            tools.addWidget(button)
        layout.addLayout(tools)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.add_button = buttons.addButton(Text.ADD_PROJECT, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.choose)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.items.currentRowChanged.connect(self.update_selection)
        self.reload()

    def reload(self):
        self.entries = self.library.entries()
        self.items.clear()
        for _, data in self.entries:
            compatible = data['pipeline'] == self.signature
            self.items.addItem(data['name'] + ' — ' + (Text.COMPATIBLE if compatible else Text.INCOMPATIBLE))
        self.empty.setVisible(not self.entries)
        self.items.setCurrentRow(0 if self.entries else -1)
        self.update_selection()

    def update_selection(self, *_):
        row = self.items.currentRow()
        self.add_button.setEnabled(0 <= row < len(self.entries) and self.entries[row][1]['pipeline'] == self.signature)

    def choose(self):
        if self.add_button.isEnabled():
            self.selected_directory = self.entries[self.items.currentRow()][0]
            self.accept()

    def import_model(self):
        directory = QFileDialog.getExistingDirectory(self, Text.SELECT, str(self.library.root))
        if not directory:
            return
        try:
            self.library.import_directory(directory)
        except FileExistsError:
            QMessageBox.warning(self, Text.LIBRARY, Text.DUPLICATE)
        except Exception as exc:
            show_error(self, Text.LIBRARY, Text.FAILED + '\n' + str(exc))
        self.reload()

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.library.root)))

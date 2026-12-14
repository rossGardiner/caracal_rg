"""Create an editable classifier from audio, a published model or a random start."""
from pathlib import Path
from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QPushButton,
                               QVBoxLayout, QWidget)

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ActiveLearningSettingsDialog import ActiveLearningSettingsDialog
from src.ApplicationIcons import icon
from src.ModelLibrary import FILTER


class NewClassifierDialog(ActiveLearningSettingsDialog):
    def __init__(self, *, importer, budget, existing_names, library_entries=(), parent=None):
        self._creation_ready = False
        super().__init__(ActiveLearningClassifierDefinition.create('New classifier'), parent,
                         importer=importer, budget=budget, show_imports=True)
        self.setWindowTitle('New classifier')
        self.resize(560, 460)
        self.existing_names = set(existing_names)
        self.result_name = None
        self.model_source = None
        self.random_start = False
        self._external_source = None
        self._library_entries = tuple(library_entries)
        self.tabs.removeTab(0)
        self.tabs.removeTab(0)
        self.tabs.setTabText(0, 'From audio')
        self.model_tab = QWidget()
        model_layout = QVBoxLayout(self.model_tab)
        model_layout.setContentsMargins(14, 14, 14, 14)
        heading = QLabel('Choose a trained model to use as a starting point.')
        heading.setWordWrap(True)
        model_layout.addWidget(heading)
        self.model_list = QListWidget()
        names = Counter()
        for entry in self._library_entries:
            name = entry.name
            names[name] += 1
            if names[name] > 1:
                name += f' ({names[name]})'
            self.model_list.addItem(name + (' — Ready' if entry.compatible else ' — Different pipeline'))
            if not entry.compatible:
                self.model_list.item(self.model_list.count() - 1).setFlags(Qt.ItemFlag.NoItemFlags)
        if not self._library_entries:
            model_layout.addWidget(QLabel('No saved models yet. Open a shared package below.'))
        model_layout.addWidget(self.model_list, 1)
        file_row = QHBoxLayout()
        open_package = QPushButton('Open model package…')
        open_package.setIcon(icon('folder'))
        open_package.clicked.connect(self._choose_external)
        file_row.addWidget(open_package)
        file_row.addStretch()
        model_layout.addLayout(file_row)
        self.model_status = QLabel()
        self.model_status.setTextFormat(Qt.TextFormat.PlainText)
        self.model_status.setWordWrap(True)
        model_layout.addWidget(self.model_status)
        self.tabs.addTab(self.model_tab, 'From model library')
        self.random_tab = QWidget()
        random_layout = QVBoxLayout(self.random_tab)
        random_layout.setContentsMargins(14, 14, 14, 14)
        instructions = QLabel('Start without a trained model or example audio. Use Find examples to '
                              'review random sounds until you identify a target, then train.')
        instructions.setWordWrap(True)
        random_layout.addWidget(instructions)
        random_layout.addStretch()
        self.tabs.addTab(self.random_tab, 'Random start')
        self.settings_note.hide()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText('e.g. Lion')
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel('Classifier name'))
        name_row.addWidget(self.name_edit, 1)
        self.layout().insertLayout(0, name_row)
        create = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        create.setText('Create classifier')
        create.setIcon(icon('plus', light=True))
        create.setProperty('primary', True)
        self._suggested_name = ''
        self._creation_ready = True
        self.name_edit.textChanged.connect(self._update_creation)
        self.tabs.currentChanged.connect(self._update_creation)
        self.model_list.currentRowChanged.connect(self._select_library_entry)
        self._update_creation()

    def _select_library_entry(self, _row):
        self._external_source = None
        self._update_creation()

    def _choose_external(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Choose model package', '', FILTER)
        if path:
            self.model_list.setCurrentRow(-1)
            self._external_source = Path(path)
            self._update_creation()

    def _selected_model(self):
        if self._external_source is not None:
            return self._external_source, self._external_source.stem
        row = self.model_list.currentRow()
        if 0 <= row < len(self._library_entries):
            entry = self._library_entries[row]
            if entry.compatible:
                return entry.source, entry.name
        return None, ''

    def _refresh_imports(self):
        super()._refresh_imports()
        if self._creation_ready:
            self._update_creation()

    def _update_creation(self, *_):
        from_model = self.tabs.currentWidget() is self.model_tab
        source, model_name = self._selected_model()
        from_random = self.tabs.currentWidget() is self.random_tab
        suggested = '' if from_random else model_name if from_model else (
            Path(self.imported_examples[0].filename).stem if self.imported_examples else '')
        current = self.name_edit.text().strip()
        if suggested and (not current or current == self._suggested_name):
            unique = suggested
            i = 2
            while unique in self.existing_names:
                unique = f'{suggested} ({i})'
                i += 1
            self._suggested_name = unique
            self.name_edit.blockSignals(True)
            self.name_edit.setText(unique)
            self.name_edit.blockSignals(False)
        self.model_status.setText('Selected: ' + model_name if source else 'Select a compatible model or open a package.')
        self.tabs.setTabEnabled(1, not self._importing)
        self.tabs.setTabEnabled(self.tabs.indexOf(self.random_tab), not self._importing)
        valid_source = from_random or (source is not None if from_model else bool(self.imported_examples))
        name = self.name_edit.text().strip()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            not self._importing and valid_source and bool(name) and name not in self.existing_names)

    def accept(self):
        if self._importing:
            return
        self._update_creation()
        if not self.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled():
            return
        self.result_name = self.name_edit.text().strip()
        self.random_start = self.tabs.currentWidget() is self.random_tab
        if self.tabs.currentWidget() is self.model_tab:
            self.model_source = self._selected_model()[0]
        if self._job is not None:
            self._job.shutdown()
        QDialog.accept(self)

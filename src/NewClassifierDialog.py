"""Two starting points for a guided classifier, with existing import tools."""
from pathlib import Path

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QLineEdit, QMessageBox

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ActiveLearningSettingsDialog import ActiveLearningSettingsDialog
from src.ModelLibraryDialog import ModelLibraryPicker


class NewClassifierDialog(ActiveLearningSettingsDialog):
    def __init__(self, *, library, signature, importer, budget, existing_names, library_error=None, parent=None):
        self._creation_ready = False
        super().__init__(ActiveLearningClassifierDefinition.create('New classifier'), parent,
                         importer=importer, budget=budget, show_imports=True)
        self.setWindowTitle('New classifier')
        self.existing_names = set(existing_names)
        self.result_name = None
        self.model_directory = None
        # Reuse the same asynchronous audio import, table and cancellation code
        # as Advanced Mode. Training settings remain in Advanced Mode.
        self.tabs.removeTab(0)
        self.tabs.removeTab(0)
        self.tabs.setTabText(0, 'From audio')
        self.library_picker = (ModelLibraryPicker(library, signature, self) if library is not None else None)
        if self.library_picker is not None:
            self.tabs.addTab(self.library_picker, 'From model')
        else:
            unavailable = QLabel('Model library unavailable: ' + (library_error or 'Unknown error'))
            unavailable.setWordWrap(True)
            self.tabs.addTab(unavailable, 'From model')
        self.settings_note.hide()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText('e.g. Lion')
        self.layout().insertWidget(0, QLabel('Classifier name'))
        self.layout().insertWidget(1, self.name_edit)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Create classifier')
        self._suggested_name = ''
        self._creation_ready = True
        self.name_edit.textChanged.connect(self._update_creation)
        self.tabs.currentChanged.connect(self._update_creation)
        if self.library_picker is not None:
            self.library_picker.selection_changed.connect(self._update_creation)
        self._update_creation()

    def _refresh_imports(self):
        super()._refresh_imports()
        if self._creation_ready:
            self._update_creation()

    def _update_creation(self, *_):
        from_model = self.tabs.currentIndex() == 1
        entry = self.library_picker.selected_entry if from_model and self.library_picker is not None else None
        suggested = entry[1]['name'] if entry else (
            Path(self.imported_examples[0].filename).stem
            if not from_model and self.imported_examples else '')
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
        self.tabs.setTabEnabled(1, not self._importing)
        valid_source = entry is not None if from_model else bool(self.imported_examples)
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
        if self.tabs.currentWidget() is self.library_picker:
            self.model_directory = self.library_picker.selected_entry[0]
        elif not self.imported_examples:
            QMessageBox.warning(self, 'New classifier', 'Import positive audio first.')
            return
        if self._job is not None:
            self._job.shutdown()
        QDialog.accept(self)

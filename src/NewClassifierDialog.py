"""Create a local training classifier from reference audio."""
from pathlib import Path

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QLineEdit

from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ActiveLearningSettingsDialog import ActiveLearningSettingsDialog


class NewClassifierDialog(ActiveLearningSettingsDialog):
    def __init__(self, *, importer, budget, existing_names, parent=None):
        self._creation_ready = False
        super().__init__(ActiveLearningClassifierDefinition.create('New classifier'), parent,
                         importer=importer, budget=budget, show_imports=True)
        self.setWindowTitle('New classifier')
        self.existing_names = set(existing_names)
        self.result_name = None
        self.tabs.removeTab(0)
        self.tabs.removeTab(0)
        self.tabs.setTabText(0, 'Target examples')
        self.settings_note.hide()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText('e.g. Lion')
        self.layout().insertWidget(0, QLabel('Classifier name'))
        self.layout().insertWidget(1, self.name_edit)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText('Create classifier')
        self._suggested_name = ''
        self._creation_ready = True
        self.name_edit.textChanged.connect(self._update_creation)
        self._update_creation()

    def _refresh_imports(self):
        super()._refresh_imports()
        if self._creation_ready:
            self._update_creation()

    def _update_creation(self, *_):
        suggested = Path(self.imported_examples[0].filename).stem if self.imported_examples else ''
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
        name = self.name_edit.text().strip()
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            not self._importing and bool(self.imported_examples) and bool(name) and name not in self.existing_names)

    def accept(self):
        if self._importing:
            return
        self._update_creation()
        if not self.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled():
            return
        self.result_name = self.name_edit.text().strip()
        if self._job is not None:
            self._job.shutdown()
        QDialog.accept(self)

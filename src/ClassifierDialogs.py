"""Modal classifier settings and confirmation prompts."""
from PySide6.QtWidgets import QMessageBox

def prompt_classifier_parameters(parent, definition, **options):
    """Return configured parameter objects, or None when dismissed."""
    from src.ActiveLearningSettingsDialog import ActiveLearningSettingsDialog

    dialog = ActiveLearningSettingsDialog(definition, parent, **options)
    if dialog.exec() == dialog.DialogCode.Accepted:
        return dialog.parameters
    return None

def confirm_delete_classifier(parent, name: str):
    result = QMessageBox.question(
        parent,
        "Delete classifier",
        f"Delete {name!r} and its training work from this project? "
        "Models saved to the model library are unaffected.",
        QMessageBox.Yes | QMessageBox.No,
        QMessageBox.No,
    )
    return result == QMessageBox.Yes

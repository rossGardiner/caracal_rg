"""Optional native Qt checks: pytest --run-gui test/gui/test_new_classifier_dialog.py."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('PySide6')
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.ImportedPositiveExamples import ImportedPositiveExamples
from src.NewClassifierDialog import NewClassifierDialog


def make_dialog(tmp_path):
    entries = (
        SimpleNamespace(name='Lion', compatible=True, source=Path('lion.audioclassifier')),
        SimpleNamespace(name='Wrong', compatible=False, source=Path('wrong.audioclassifier')),
    )
    return NewClassifierDialog(library_entries=entries, importer=None,
                               budget=1024, existing_names=('Lion',))


def test_two_creation_tabs_and_model_compatibility(qapp, tmp_path):
    dialog = make_dialog(tmp_path)
    try:
        assert [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())] == ['From audio', 'From model library']
        create = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
        assert not create.isEnabled()
        dialog.tabs.setCurrentIndex(1)
        dialog.model_list.setCurrentRow(0)
        assert create.isEnabled()
        assert dialog.name_edit.text() == 'Lion (2)'
        assert dialog.model_list.item(1).flags() == Qt.ItemFlag.NoItemFlags
        dialog.model_list.setCurrentRow(-1)
        assert not create.isEnabled()
        dialog.model_list.setCurrentRow(0)
        dialog.accept()
        assert dialog.model_source == Path('lion.audioclassifier')
        assert dialog.result_name == 'Lion (2)'
    finally:
        dialog.deleteLater()


def test_audio_requires_positive_embeddings(qapp, tmp_path):
    dialog = make_dialog(tmp_path)
    try:
        dialog.imported_examples.append(ImportedPositiveExamples.from_vectors(
            'bird.wav', 'a' * 64, EmbeddingSpaceKey('hash', 'perch'), np.ones((1, 3))))
        dialog._refresh_imports()
        assert dialog.name_edit.text() == 'bird'
        dialog._importing = True
        dialog._refresh_imports()
        assert not dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
        assert not dialog.tabs.isTabEnabled(1)
        dialog._importing = False
        dialog._refresh_imports()
        dialog.accept()
        assert dialog.model_source is None
        assert dialog.result_name == 'bird'
    finally:
        dialog.deleteLater()

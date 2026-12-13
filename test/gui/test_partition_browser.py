"""Main and held-out partitions share the detection browser's metadata and playback."""
from types import SimpleNamespace

from src.AudioPacket import AudioPacket
from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.DetectionsView import DetectionTableModel
from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
from src.PartitionDialog import PartitionPanel
from src.Partitions import PartitionCatalog


def test_main_browsing_and_merge(qapp):
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5), packets={
        'a': AudioPacket(recording_id='a', audio_content_id='audio', duration=3000, audio_paths=['/data/a.wav'])})
    catalog = PartitionCatalog().create(context, 'Validation', start=0, end=10)
    part = catalog.get(1).label([EmbeddingRef('a', 0)], 'Lion', 'present')
    catalog = catalog.replace_partition(part)
    previews, updates = [], []
    panel = PartitionPanel(catalog=catalog, context=context, selected=(), classifiers=(),
                           update=lambda old, new: updates.append((old, new)),
                           preview=lambda space, ref: previews.append((space, ref)), can_edit=lambda: True)
    try:
        assert panel.parts.item(0, 1).text() == 'Main'
        assert panel.parts.item(0, 2).text() == '598'
        assert not panel.delete.isEnabled() and not panel.merge.isEnabled()
        assert panel.chunk_model.rowCount() == 500
        for field, header in zip(panel.chunk_model.FIELDS[:-1], panel.chunk_model.HEADERS[:-1]):
            assert header == DetectionTableModel.HEADERS[DetectionTableModel.FIELDS.index(field)]
        panel.chunks.doubleClicked.emit(panel.chunk_model.index(3, 0))
        assert previews[-1] == (context.space, EmbeddingRef('a', 5))
        panel.next.click()
        assert panel.chunk_model.rowCount() == 98
        assert panel.chunk_model.rows[0] == EmbeddingRef('a', 502)
        panel.parts.setCurrentCell(1, 0)
        panel.target.setEditText('Lion')
        assert panel.chunk_model.rowCount() == 2
        assert panel.merge.isEnabled() and panel.delete.isEnabled()
        panel.all_chunks.click()
        assert set(panel._selected_refs()) == set(part.refs)
        panel._apply(catalog.merge(1), select=0)
        assert updates[-1][0] == catalog
        assert panel.parts.rowCount() == 1
        assert panel.chunk_model.metadata[0]['partition_name'] == 'Main'
        assert panel.chunk_model.metadata[0]['ground_truth'] == 'Present'
        assert not panel.merge.isEnabled()
    finally:
        panel.close()


def test_large_partition_pages_and_previews(qapp):
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5), packets={
        'a': AudioPacket(recording_id='a', audio_content_id='audio', duration=350001 * 5, audio_paths=['a.wav'])})
    catalog = PartitionCatalog().create(context, 'Large')
    previews = []
    panel = PartitionPanel(catalog=catalog, context=context, selected=(), classifiers=(),
                           update=lambda *_: None, preview=lambda _, ref: previews.append(ref), can_edit=lambda: True)
    try:
        panel.parts.setCurrentCell(1, 0)
        assert panel.chunk_model.rowCount() == 500
        panel.next.click()
        panel.all_chunks.click()
        assert len(panel._selected_refs()) == 500
        panel._listen_row(0)
        assert previews == [EmbeddingRef('a', 500)]
        panel._page = 699
        panel.next.click()
        assert not panel.next.isEnabled()
        assert panel.chunk_model.rowCount() == 1
        assert panel.chunk_model.rows[0] == EmbeddingRef('a', 350000)
        panel.prev.click()
        assert panel.chunk_model.rows[0] == EmbeddingRef('a', 349500)
    finally:
        panel.close()


def test_import_dialog_direct_commit(qapp, tmp_path):
    import numpy as np
    import soundfile as sf
    from src.GroundTruthDialog import GroundTruthDialog

    wav = tmp_path / 'file_1718416800.wav'
    sf.write(wav, np.zeros(6000), 100)
    wav.with_suffix('.txt').write_text('0\t4\tLion_1\n2\t6\tSpotty_1\n')
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5), packets={
        'a': AudioPacket(recording_id='a', audio_content_id='audio', duration=60, audio_paths=[str(wav)])})
    catalog = PartitionCatalog()
    dialog = GroundTruthDialog(catalog, context)
    try:
        dialog.load_source(tmp_path)
        assert dialog.commit.isEnabled() and dialog.result_catalog is None
        assert not catalog.partitions
        dialog.commit.click()
        assert len(dialog.result_catalog.partitions) == 2
        assert all(a.value == 'present' for p in dialog.result_catalog.partitions for a in p.annotations)
        assert dialog.result() == dialog.DialogCode.Accepted
        assert dialog.result_catalog.get(1).labels_for('Lion')[EmbeddingRef('a', 0)] == 'present'
    finally:
        dialog.close()


def test_panel_holds_shared_chunks_out_and_locks_species(qapp, tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from src.GroundTruthDialog import GroundTruthDialog

    wav = tmp_path / 'test.wav'
    sf.write(wav, np.zeros(1500), 100)
    wav.with_suffix('.txt').write_text('0\t4\tLion_1\n2\t6\tSpotty_1\n')
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5), packets={
        'a': AudioPacket(recording_id='a', audio_content_id='audio', duration=15, audio_paths=[str(wav)])})

    def import_folder(dialog):
        dialog.load_source(tmp_path)
        dialog.commit.click()
        return dialog.result()

    monkeypatch.setattr(GroundTruthDialog, 'exec', import_folder)
    panel = PartitionPanel(catalog=PartitionCatalog(), context=context, selected=(), classifiers=(),
                           update=lambda *_: None, preview=None, can_edit=lambda: True)
    try:
        panel.import_labels.click()
        assert panel.parts.item(0, 2).text() == '1'
        assert [panel.parts.item(i, 4).text() for i in range(3)] == ['Train', 'Test', 'Test']
        assert panel.parts.item(1, 1).text() == 'Lion'
        assert panel.target.currentText() == 'Lion' and not panel.target.isEnabled()
        panel.parts.setCurrentCell(2, 0)
        assert panel.target.currentText() == 'Spotty'
        assert panel.chunk_model.metadata[0]['ground_truth'] == 'Present'
        panel.parts.setCurrentCell(0, 0)
        assert panel.chunk_model.rows[0] == EmbeddingRef('a', 2)
    finally:
        panel.close()


def test_merge_imported_species_from_panel(qapp, tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    from PySide6.QtWidgets import QInputDialog, QMessageBox
    from src.GroundTruthImport import prepare_import, read_labels

    wav = tmp_path / 'audio.wav'
    sf.write(wav, np.zeros(1500), 100)
    wav.with_suffix('.txt').write_text('0\t4\tLion_1\n2\t6\tLIon_1\n')
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5), packets={
        'a': AudioPacket(recording_id='a', audio_content_id='audio', duration=15, audio_paths=[str(wav)])})
    catalog = prepare_import(PartitionCatalog(), context, read_labels(tmp_path, context), ['Lion', 'LIon'])
    panel = PartitionPanel(catalog=catalog, context=context, selected=(), classifiers=(),
                           update=lambda *_: None, preview=None, can_edit=lambda: True)
    monkeypatch.setattr(QInputDialog, 'getItem', lambda *args: (args[3][1], True))
    monkeypatch.setattr(QMessageBox, 'question', lambda *_: QMessageBox.StandardButton.Yes)
    try:
        panel.parts.setCurrentCell(2, 0)
        panel._merge()
        assert panel.parts.rowCount() == 2 and panel.parts.item(0, 2).text() == '1'
        assert panel.target.currentText() == 'Lion' and panel.target.count() == 1
        assert panel.chunk_model.rowCount() == 2
        assert panel.catalog.get(1).species == 'Lion'
    finally:
        panel.close()

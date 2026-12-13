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
        assert panel.parts.item(0, 2).text() == '600'
        assert not panel.delete.isEnabled() and not panel.merge.isEnabled()
        assert panel.chunk_model.rowCount() == 500
        for field, header in zip(panel.chunk_model.FIELDS[:-1], panel.chunk_model.HEADERS[:-1]):
            assert header == DetectionTableModel.HEADERS[DetectionTableModel.FIELDS.index(field)]
        panel.chunks.doubleClicked.emit(panel.chunk_model.index(3, 0))
        assert previews[-1] == (context.space, EmbeddingRef('a', 3))
        panel.next.click()
        assert panel.chunk_model.rowCount() == 100
        assert panel.chunk_model.rows[0] == EmbeddingRef('a', 500)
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

"""Partition creation exposes both percentage and integer sampling."""
from types import SimpleNamespace

from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.PartitionDialog import CreatePartitionDialog
from src.Partitions import PartitionCatalog


def test_partition_sampling_controls(qapp):
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'),
                              grid=CanonicalChunkGrid(5), packets={
        'a': SimpleNamespace(audio_content_id='audio', duration=1000, audio_paths=['/data/a.wav'])})
    dialog = CreatePartitionDialog(PartitionCatalog(), context, [])
    try:
        assert dialog.sample_unit.currentData() == 'percentage'
        assert dialog.percentage.value() == 5
        dialog.name.setText('Default')
        dialog._create()
        assert len(dialog.result_catalog.get(1).members) == 10
        dialog.sample_unit.setCurrentIndex(1)
        assert dialog.sample_size.currentWidget() is dialog.count
        dialog.count.setValue(3)
        dialog._create()
        assert len(dialog.result_catalog.get(1).members) == 3
        dialog.method.setCurrentIndex(1)
        assert not dialog.sample_unit.isEnabled()
        assert not dialog.sample_size.isEnabled()
        assert not dialog.seed.isEnabled()
        dialog._create()
        assert len(dialog.result_catalog.get(1).members) == 200
    finally:
        dialog.close()


def test_folder_is_an_independent_sampling_area(qapp):
    context = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'),
                              grid=CanonicalChunkGrid(5), packets={
        'a': SimpleNamespace(audio_content_id='a', duration=100, audio_paths=['/data/one/a.wav']),
        'b': SimpleNamespace(audio_content_id='b', duration=200, audio_paths=['/data/two/b.wav'])})
    dialog = CreatePartitionDialog(PartitionCatalog(), context, ['a'])
    try:
        assert dialog.scope.currentData() == 'selected'
        assert not dialog.folder.isEnabled()
        dialog.scope.setCurrentIndex(dialog.scope.findData('folder'))
        assert dialog.folder.isEnabled()
        dialog.folder.setCurrentIndex(dialog.folder.findData('/data/two'))
        dialog.name.setText('Folder selection')
        dialog.method.setCurrentIndex(1)
        dialog._create()
        assert {ref.recording_id for ref in dialog.result_catalog.get(1).refs} == {'b'}
        dialog.scope.setCurrentIndex(dialog.scope.findData('all'))
        assert not dialog.folder.isEnabled()
        dialog._create()
        assert len(dialog.result_catalog.get(1).refs) == 60
    finally:
        dialog.close()

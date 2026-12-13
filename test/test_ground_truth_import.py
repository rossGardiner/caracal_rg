import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from src.AudioPacket import AudioPacket
from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.DetectionMetadata import DetectionMetadata
from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
from src.GroundTruthImport import prepare_import, read_labels
from src.LearningMetrics import evaluate_partition, LearningRound
from src.Partitions import MainChunkIndex, PartitionCatalog


@pytest.fixture
def inventory(tmp_path):
    packets = {}
    for recorder in ('A', 'B'):
        folder = tmp_path / recorder
        folder.mkdir()
        paths = []
        for name, duration in [('intro', 7), ('calls', 43)]:
            path = folder / (name + '.wav')
            sf.write(path, np.zeros(100 * duration), 100)
            paths.append(str(path))
        packets[recorder] = AudioPacket(recording_id=recorder, audio_paths=paths, duration=50,
                                        audio_content_id=recorder, capture_start_time=1000)
    return SimpleNamespace(space=EmbeddingSpaceKey('p', 'e'), grid=CanonicalChunkGrid(5), packets=packets)


@pytest.fixture
def labels(tmp_path, inventory):
    path = tmp_path / 'labels'
    for device in ('A', 'B'):
        (path / device).mkdir(parents=True)
    (path / 'A/calls.txt').write_text('0\t3\tLion_1\n1\t2\tLIon_2\n2\t5\tSpotty_1\n')
    (path / 'B/calls.txt').write_text('3\t8\tLion_3\n')
    return read_labels(path, inventory)


def test_overlap_aliases_offsets_and_release(inventory, labels):
    inventory.packets['alias'] = inventory.packets['A']
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion', 'Spotty'])
    lion, spotty = catalog.partitions
    shared = EmbeddingRef('A', 1)
    assert lion.refs == (shared, EmbeddingRef('B', 2))
    assert spotty.refs == (shared, EmbeddingRef('A', 2))
    assert len(lion.events) == 2 and lion.events[0][2:] == (7., 0., 3., 'Lion_1')
    assert not lion.labels_for('Spotty')
    with pytest.raises(ValueError):
        lion.label([shared], 'Spotty', 'present')
    membership = catalog.membership(inventory)
    assert membership[shared] == membership[EmbeddingRef('alias', 1)] == (1, 2)
    assert len(membership) == len(set(membership)) == 5
    main = MainChunkIndex(inventory, catalog.partitions)
    assert main.count == 25 and not set(main.page(0, 30)).intersection(membership)
    metadata = DetectionMetadata()
    metadata.set_context(inventory)
    metadata.set_partitions(catalog)
    assert metadata.resolve_ref(inventory.space, shared)['partition_name'] == 'Lion, Spotty'
    assert PartitionCatalog.from_dict(json.loads(json.dumps(catalog.to_dict()))) == catalog
    assert catalog.merge(1).membership(inventory)[shared] == 2
    assert shared not in catalog.remove(1).remove(2).membership(inventory)
    assert len(catalog.merge(1, 2).get(2).members) == 3
    with pytest.raises(ValueError, match='already'):
        prepare_import(catalog, inventory, labels, ['Lion'])


def test_overlap_with_manual_partition_rejected(inventory, labels):
    with pytest.raises(ValueError, match='Duplicate'):
        existing = PartitionCatalog().create(inventory, 'Held', recording_ids=['A'], start=5, end=10)
        prepare_import(existing, inventory, labels, ['Lion'])


def test_positive_only_recall(inventory, labels):
    result = prepare_import(PartitionCatalog(), inventory, labels, ['Lion'])
    part = result.get(1)
    classifier = SimpleNamespace(is_fitted=True, embedding_dimension=1, predict_proba=lambda x: x)
    corpus = SimpleNamespace(load_refs=lambda refs: SimpleNamespace(vectors=np.ones(len(refs))))
    metric = evaluate_partition(corpus, classifier, part, 'Lion')
    assert metric.recall == 1
    assert metric.assumed_negatives == metric.negatives == 0
    assert metric.f1 is None
    row = LearningRound('now', 1, 1, 0, 1, evaluation=metric)
    assert LearningRound.from_dict(json.loads(json.dumps(row.to_dict()))) == row


def test_reject_missing_ambiguous_and_malformed(tmp_path, inventory):
    folder = tmp_path / 'labels'
    folder.mkdir()
    path = folder / 'calls.txt'
    path.write_text('0\t1\tLion')
    with pytest.raises(ValueError, match='ambiguous'):
        read_labels(folder, inventory)
    folder = folder / 'A'
    folder.mkdir()
    path = path.rename(folder / 'calls.txt')
    for invalid in ('-1\t3\tLion', '0\t44\tLion', '1\tnan\tLion', '2\t2\tLion', 'bad'):
        path.write_text(invalid)
        with pytest.raises(ValueError, match='line 1'):
            read_labels(folder.parent, inventory)
    path.rename(folder / 'unknown.txt')
    with pytest.raises(ValueError, match='missing'):
        read_labels(folder, inventory)


def test_manual_sampling_excludes_shared_audio_and_preserves_released_labels(inventory, labels):
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion', 'Spotty'])
    full = catalog.create(inventory, 'Remaining')
    assert len(full.get(3).members) == 17
    assert not set(full.get(3).refs).intersection(catalog.membership(inventory))
    returned = catalog.merge(1).merge(2).create(inventory, 'All')
    shared = EmbeddingRef('A', 1)
    assert returned.get(3).labels_for('Lion')[shared] == 'present'
    assert returned.get(3).labels_for('Spotty')[shared] == 'present'


def test_exact_species_persist_and_release(inventory, labels):
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion', 'LIon'])
    restored = PartitionCatalog.from_dict(json.loads(json.dumps(catalog.to_dict())))
    lion, variant = restored.partitions
    assert (lion.name, variant.name) == ('Lion', 'LIon')
    assert len(lion.events) == 2 and len(variant.events) == 1
    assert not lion.labels_for('LIon') and not variant.labels_for('Lion')
    assert variant.refs == (EmbeddingRef('A', 1),)
    assert all(p.usage == 'Test' for p in restored.partitions)
    released = restored.merge(1).merge(2)
    assert len(released.main_labels(inventory, 'Lion')) == 2
    again = released.create(inventory, 'Again').get(3)
    assert len(again.labels_for('Lion')) == 2 and len(again.labels_for('LIon')) == 1


def test_train_metadata_and_test_exclusion(inventory, labels):
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion'])
    catalog = catalog.create(inventory, 'Training', usage='Train')
    inventory.packets['copy'] = inventory.packets['A']
    restored = PartitionCatalog.from_dict(json.loads(json.dumps(catalog.to_dict())))
    assert restored == catalog
    assert restored.membership(inventory)[EmbeddingRef('copy', 0)] == 2
    assert EmbeddingRef('copy', 0) not in restored.held_out(inventory)
    assert EmbeddingRef('copy', 1) in restored.held_out(inventory)
    assert not set(restored.get(2).refs).intersection(restored.original_held_out())
    with pytest.raises(ValueError):
        restored.merge(2, 1)
    with pytest.raises(ValueError):
        restored.with_stability('model', 2)


def test_loader_alignment_across_files(inventory, labels):
    from src.AudioBufferLoader import AudioBufferLoader
    from src.ProcessingIdentity import file_stamp
    packet = inventory.packets["A"]
    packet.audio_file_stamps = tuple((path, file_stamp(path)) for path in packet.audio_paths)
    buffers = []
    loader = AudioBufferLoader(inventory.grid, is_caracal=False)
    loader.register_callback(SimpleNamespace(next_audio=buffers.append))
    loader.load_buffers(inventory.packets['A'])
    assert buffers[1].start_offset_s == 5 and buffers[2].start_offset_s == 10
    # File two starts at 7s. Lion ends exactly at the 10s boundary.
    parts = prepare_import(PartitionCatalog(), inventory, labels, ['Lion', 'Spotty'])
    for part, start, stop in zip(parts.partitions, (7, 9), (10, 12)):
        expected = [b.chunk_index for b in buffers if b.start_offset_s < stop
                    and b.start_offset_s + b.valid_samples / b.sample_rate > start]
        assert [r.chunk_index for r in part.refs if r.recording_id == 'A'] == expected


def test_import_rejects_archive(tmp_path, inventory):
    with pytest.raises(ValueError, match='folder'):
        read_labels(tmp_path / 'labels.zip', inventory)


def test_merge_species_retains_unique_audio_and_raw_events(inventory, labels):
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion', 'LIon', 'Spotty'])
    merged = catalog.merge(1, 2)
    assert [p.name for p in merged.partitions] == ['LIon', 'Spotty']
    assert merged.get(3) == catalog.get(3)
    part = merged.get(2)
    assert part.usage == 'Test' and part.species == 'LIon'
    assert part.labels_for('LIon') == {EmbeddingRef('A', 1): 'present', EmbeddingRef('B', 2): 'present'}
    assert not part.labels_for('Lion')
    assert sorted(e[-1] for e in part.events) == ['LIon_2', 'Lion_1', 'Lion_3']
    assert set(merged.held_out(inventory)) == set(catalog.held_out(inventory))
    assert PartitionCatalog.from_dict(json.loads(json.dumps(merged.to_dict()))) == merged


def test_merge_protects_assignments_and_manual_edits(inventory, labels):
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion', 'LIon'])
    with pytest.raises(ValueError, match='fixed reference'):
        catalog.with_stability('id', 1).merge(1, 2)
    source = catalog.get(2)
    conflict = catalog.replace_partition(source.label(source.refs, 'LIon', 'absent'))
    with pytest.raises(ValueError, match='Conflicting'):
        conflict.merge(2, 1)
    legacy = catalog.replace_partition(source.label(source.refs, 'LIon', 'assumed absent'))
    assert legacy.merge(1, 2).get(2).labels_for('LIon')[source.refs[0]] == 'present'


def test_merge_deduplicates_recording_aliases(inventory, labels):
    from dataclasses import replace

    inventory.packets['copy'] = inventory.packets['A']
    alias_labels = tuple(replace(f, recording='copy') if f.recording == 'A' else f for f in labels)
    catalog = prepare_import(PartitionCatalog(), inventory, labels, ['Lion'])
    catalog = prepare_import(catalog, inventory, alias_labels, ['LIon'])
    merged = catalog.merge(2, 1)
    assert merged.get(1).refs == catalog.get(1).refs
    assert merged.get(1).labels_for('Lion') == catalog.get(1).labels_for('Lion')
    assert merged.held_out(inventory)[EmbeddingRef('copy', 1)] == 1

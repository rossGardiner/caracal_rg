"""Partition membership, held-out learning and annotation regression tests."""
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.EmbeddingCorpus import EmbeddingBatch, EmbeddingCorpus, EmbeddingRef, EmbeddingSpaceKey
from src.Partitions import PartitionCatalog
from src.LearningMetrics import LearningRound, evaluate_partition
from src.ProjectSaveState import ProjectSaveState, encode_session_snapshot

SPACE = EmbeddingSpaceKey('pipeline', 'model')


def context():
    def packet(content, path, duration=53):
        return SimpleNamespace(audio_content_id=content, duration=duration, audio_paths=[path])
    return SimpleNamespace(space=SPACE, grid=CanonicalChunkGrid(5), packets={
        'a': packet('same', '/data/one/a.wav'),
        'alias': packet('same', '/data/two/a.wav'),
        'b': packet('different', '/data/two/b.wav', 100),
    })


def test_selection_nonoverlap_aliases_and_serialisation():
    ctx = context()
    catalog = PartitionCatalog().create(ctx, 'Window', folder='/data/one', start=3, end=16)
    assert catalog.get(1).refs == (EmbeddingRef('a', 1), EmbeddingRef('a', 2))
    assert catalog.membership(ctx) == {EmbeddingRef(rid, i): 1 for rid in ('a', 'alias') for i in (1, 2)}
    next_catalog = catalog.create(ctx, 'Random', random_count=5, seed=42)
    assert next_catalog == catalog.create(ctx, 'Random', random_count=5, seed=42)
    assert not set(catalog.membership(ctx)) & {ref for ref, n in next_catalog.membership(ctx).items() if n == 2}
    assert next_catalog == PartitionCatalog.from_dict(json.loads(json.dumps(next_catalog.to_dict())))
    assert next_catalog.remove(1).next_number == 3
    assert catalog.create(ctx, 'Tail', recording_ids=['a'], start=50, end=53).get(2).refs == (EmbeddingRef('a', 10),)
    with pytest.raises(ValueError, match='eligible'):
        catalog.create(ctx, 'Overlap', recording_ids=['alias'], start=5, end=15)


def test_changed_recording_or_grid_fails_closed():
    ctx = context()
    catalog = PartitionCatalog().create(ctx, 'Window', recording_ids=['a'], start=0, end=10)
    ctx.packets['a'].audio_content_id = 'changed'
    with pytest.raises(ValueError, match='missing or changed'):
        catalog.membership(ctx)
    ctx = context()
    ctx.grid = CanonicalChunkGrid(10)
    with pytest.raises(ValueError, match='original source'):
        catalog.membership(ctx)


def test_ground_truth_and_project_snapshot():
    catalog = PartitionCatalog().create(context(), 'Validation', recording_ids=['a'], start=0, end=15)
    part = catalog.get(1)
    with pytest.raises(ValueError, match='Annotate every'):
        catalog.with_evaluation('classifier', 1, 'Lion')
    a, b, c = part.refs
    part = part.label([a], 'Lion', 'present').label([b], 'lion', 'absent').label([c], 'LION', 'uncertain')
    part = part.label([a], 'Hyena', 'absent')
    assert part.labels_for('lion') == {a:'present', b:'absent', c:'uncertain'}
    catalog = catalog.replace_partition(part).with_stability('classifier', 1).with_evaluation('classifier', 1, 'Lion')
    encoded = encode_session_snapshot({'partitions': catalog, 'review_sessions': (), 'detections': {'selected_refs': ()}})
    assert PartitionCatalog.from_dict(json.loads(json.dumps(encoded))['partitions']) == catalog
    store = SimpleNamespace(cached_run_signature=())
    assert ProjectSaveState.capture(pipelines=(), detection_store=store, partitions=catalog) != ProjectSaveState.capture(pipelines=(), detection_store=store)


class Source:
    def __init__(self):
        self.refs = tuple(EmbeddingRef('a', i) for i in range(100))

    def iter_refs(self, space):
        yield from self.refs

    def load_refs(self, space, refs):
        refs = tuple(refs)
        if not set(refs) <= set(self.refs):
            raise KeyError('missing')
        values = np.array([[float(r.chunk_index % 2), .1] for r in refs], dtype=np.float32).reshape(-1, 2)
        return EmbeddingBatch(refs, values)

    def iter_batches(self, space, batch_size, progress_callback=None):
        for start in range(0, len(self.refs), batch_size):
            yield self.load_refs(space, self.refs[start:start+batch_size])


def test_random_review_bootstrap_and_fitted_review_exclude_partitions():
    from src.ActiveLearner import ActiveLearner, ActiveLearningParameters
    from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
    source = Source()
    learner = ActiveLearner(corpus=EmbeddingCorpus(space=SPACE, source=source),
        classifier=BinaryEmbeddingClassifier(BinaryClassifierParameters(epochs=1, negative_to_positive_ratio=2)),
        parameters=ActiveLearningParameters(review_queue_size=20))
    learner.excluded_refs = frozenset(source.refs[:20])
    learner.reference_partition = source.refs[:3]
    random_run = learner.run_round(train=False)
    assert random_run.probe_refs.global_refs == source.refs[:3]
    assert not {c.ref for c in random_run.review_queue} & learner.excluded_refs
    learner.label_positive(source.refs[99])
    trained = learner.run_round(probe_refs=random_run.probe_refs)
    assert trained.training is not None
    assert not set(trained.bootstrap_negative_refs) & learner.excluded_refs
    assert not {c.ref for c in trained.review_queue} & learner.excluded_refs
    assert trained.entropy is not None
    learner.label_negative(source.refs[1])
    with pytest.raises(ValueError, match='overlap'):
        learner.run_round(probe_refs=trained.probe_refs)


def test_automatic_reference_excludes_held_out_audio():
    from src.ActiveLearner import ActiveLearner
    from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier
    source = Source()
    learner = ActiveLearner(corpus=EmbeddingCorpus(space=SPACE, source=source), classifier=BinaryEmbeddingClassifier())
    learner.excluded_refs = frozenset(source.refs[:40])
    result = learner.run_round(train=False)
    assert result.probe_refs.global_refs
    assert not set(result.probe_refs.global_refs) & learner.excluded_refs
    assert not {c.ref for c in result.review_queue} & learner.excluded_refs


def test_validation_uses_only_binary_ground_truth_and_never_shrinks():
    source = Source()
    corpus = EmbeddingCorpus(space=SPACE, source=source)
    part = PartitionCatalog().create(context(), 'Validation', recording_ids=['a'], start=0, end=15).get(1)
    a,b,c = part.refs
    part = part.label([a], 'Lion', 'absent').label([b], 'Lion', 'present').label([c], 'Lion', 'uncertain')
    classifier = SimpleNamespace(is_fitted=True, embedding_dimension=2, predict_proba=lambda v: v[:,0])
    result = evaluate_partition(corpus, classifier, part, 'Lion')
    assert (result.positives, result.negatives, result.true_positive, result.true_negative, result.f1) == (1,1,1,1,1.)
    row = LearningRound('time', 1, 1, 0, 1, evaluation=result)
    assert LearningRound.from_dict(json.loads(json.dumps(row.to_dict()))) == row
    source.refs = (a, c)
    result = evaluate_partition(corpus, classifier, part, 'Lion')
    assert result.f1 is None and result.positives == 1 and result.negatives == 1


def test_random_percentage_uses_eligible_unique_unassigned_chunks():
    ctx = context()
    catalog = PartitionCatalog().create(ctx, 'Held out', recording_ids=['b'], start=0, end=10)
    # 10 chunks in the time window, minus the two already assigned.
    criteria = dict(folder='/data/two', recording_ids=['b'], start=0, end=50, seed=7)
    sampled = catalog.create(ctx, 'Quarter', random_percentage=25, **criteria)
    assert sampled == catalog.create(ctx, 'Quarter', random_count=2, **criteria)
    # 11 + 20 unique chunks (not 42 including the alias); 5% rounds up to 2.
    default = PartitionCatalog().create(ctx, 'Five percent', random_percentage=5)
    assert len(default.get(1).members) == 2
    assert default == PartitionCatalog().create(ctx, 'Five percent', random_count=2)
    assert len(PartitionCatalog().create(ctx, 'Tiny', random_percentage=0.01).get(1).members) == 1
    assert PartitionCatalog().create(ctx, 'Full', random_percentage=100) == PartitionCatalog().create(ctx, 'Full')


@pytest.mark.parametrize('percentage', [0, -1, 100.01, float('nan'), float('inf')])
def test_invalid_random_percentage(percentage):
    with pytest.raises(ValueError, match='percentage'):
        PartitionCatalog().create(context(), 'Invalid', random_percentage=percentage)


def test_percentage_respects_existing_partition_size_limit():
    ctx = context()
    ctx.packets['b'].duration = 2_000_000
    with pytest.raises(ValueError, match='10,000'):
        PartitionCatalog().create(ctx, 'Too large', random_percentage=5)
    with pytest.raises(ValueError, match='either'):
        PartitionCatalog().create(ctx, 'Ambiguous', random_percentage=5, random_count=10)
    with pytest.raises(ValueError, match='eligible'):
        PartitionCatalog().create(ctx, 'Empty', recording_ids=[], random_percentage=5)


def test_main_index_is_full_dataset_and_paged():
    from src.Partitions import MainChunkIndex
    ctx = context()
    index = MainChunkIndex(ctx)
    assert index.count == 42 and index.duration == 206
    assert index.page(10, 3) == (EmbeddingRef('a', 10), EmbeddingRef('alias', 0), EmbeddingRef('alias', 1))
    assert index.page(41, 500) == (EmbeddingRef('b', 19),)
    assert index.page(42, 500) == ()
    ctx.packets['b'].duration = 5_000_000_000
    huge = MainChunkIndex(ctx)
    assert huge.count == 1_000_000_022
    assert len(huge.ends) == 3
    assert huge.page(huge.count - 1, 500) == (EmbeddingRef('b', 999_999_999),)


def test_merge_validation_into_main_releases_audio_and_preserves_gt():
    ctx = context()
    original = PartitionCatalog().create(ctx, 'Validation', recording_ids=['a'], start=0, end=10)
    a, b = original.get(1).refs
    original = original.replace_partition(original.get(1).label([a], 'Lion', 'present').label([b], 'Lion', 'absent'))
    original = original.with_evaluation('id', 1, 'Lion')
    classifier = SimpleNamespace(classifier_id='id', name='Lion')
    released = original.merge(1)
    original.validate_update(released, [classifier])
    assert not released.partitions and not released.evaluation and not released.membership(ctx)
    assert released.main_labels(ctx, 'Lion') == {('same', 0): 'present', ('same', 1): 'absent'}
    assert PartitionCatalog.from_dict(json.loads(json.dumps(released.to_dict()))) == released
    reselected = released.create(ctx, 'Again', recording_ids=['alias'], start=0, end=10)
    assert reselected.get(2).labels_for('Lion') == {EmbeddingRef('alias', 0): 'present', EmbeddingRef('alias', 1): 'absent'}
    assert not reselected.released
    with pytest.raises(ValueError, match='locked'):
        released.validate_update(reselected, [classifier])
    ctx.packets['a'].audio_content_id = 'changed'
    assert ('changed', 0) not in released.main_labels(ctx, 'Lion')


def test_merge_other_partitions_and_protect_fixed_reference():
    ctx = context()
    catalog = PartitionCatalog().create(ctx, 'First', recording_ids=['a'], start=0, end=10)
    catalog = catalog.create(ctx, 'Second', recording_ids=['b'], start=0, end=10)
    catalog = catalog.replace_partition(catalog.get(1).label(catalog.get(1).refs, 'Lion', 'present'))
    catalog = catalog.replace_partition(catalog.get(2).label(catalog.get(2).refs, 'Lion', 'absent'))
    combined = catalog.merge(1, 2)
    assert combined.get(2).refs == catalog.get(2).refs + catalog.get(1).refs
    assert len(combined.get(2).labels_for('Lion')) == 4
    assert set(combined.membership(ctx).values()) == {2}
    assert set(combined.membership(ctx)) == set(catalog.membership(ctx))
    fixed = catalog.with_stability('id', 1)
    with pytest.raises(ValueError, match='fixed reference'):
        fixed.merge(1)
    with pytest.raises(ValueError, match='fixed reference'):
        fixed.merge(2, 1)
    with pytest.raises(ValueError, match='Main'):
        catalog.merge(0, 1)
    with pytest.raises(ValueError, match='Fixed reference'):
        fixed.validate_update(fixed.remove(1), [SimpleNamespace(classifier_id='id', name='Lion')])


def test_shared_chunk_metadata_main_and_held_out():
    from src.DetectionMetadata import DetectionMetadata
    from src.Detection import Detection
    ctx = context()
    for rid, packet in ctx.packets.items():
        packet.display_name = rid
        packet.misc_metadata = {'device_id': 'device', 'location': 'site'}
        packet.lat, packet.lon, packet.capture_start_time = 50., -3., 0.
    catalog = PartitionCatalog().create(ctx, 'Held out', recording_ids=['a'], start=0, end=10)
    metadata = DetectionMetadata()
    metadata.set_context(ctx)
    metadata.set_partitions(catalog)
    ref = EmbeddingRef('alias', 1)
    values = metadata.resolve_ref(SPACE, ref)
    assert values['partition_id'] == 1 and values['partition_name'] == 'Held out'
    assert values['start_s'] == 5 and values['end_s'] == 10 and values['device_id'] == 'device'
    run = SimpleNamespace(embedding_space=SPACE)
    detection = Detection('run', ref, .8)
    assert metadata.resolve(run, detection) == dict(values, score=.8, verification=detection.verification)
    metadata.set_partitions(catalog.merge(1))
    values = metadata.resolve_ref(SPACE, ref)
    assert values['partition_id'] == 0 and values['partition_name'] == 'Main'


def test_released_ground_truth_stays_bound_to_original_grid_and_does_not_lock_new_partitions():
    ctx = context()
    catalog = PartitionCatalog().create(ctx, 'Old', recording_ids=['a'], start=0, end=10)
    part = catalog.get(1).label(catalog.get(1).refs, 'Lion', 'present')
    released = catalog.replace_partition(part).merge(1)
    new_ctx = context()
    new_ctx.grid = CanonicalChunkGrid(10)
    new_ctx.space = EmbeddingSpaceKey('new-pipeline', 'model')
    assert released.main_labels(new_ctx, 'Lion') == {}
    new = released.create(new_ctx, 'New', recording_ids=['a'], start=0, end=10)
    assert new.get(2).labels_for('Lion') == {}
    assert new.main_labels(ctx, 'Lion') == {('same', 0): 'present', ('same', 1): 'present'}
    assert new.released == released.released
    assert PartitionCatalog.from_dict(json.loads(json.dumps(new.to_dict()))) == new


def test_deleted_classifier_releases_partition_role_assignments():
    ctx = context()
    catalog = PartitionCatalog().create(ctx, 'Reference', recording_ids=['a'], start=0, end=10)
    fixed = catalog.with_stability('deleted', 1).with_stability('remaining', 1)
    assert dict(fixed.without_classifier('deleted').stability) == {'remaining': 1}
    assert not fixed.without_classifier('deleted').without_classifier('remaining').merge(1).partitions


def test_partition_folder_choices_contain_whole_recordings():
    from src.Partitions import partition_folders
    ctx = context()
    ctx.packets['c'] = SimpleNamespace(audio_content_id='multi', duration=20,
        audio_paths=['/data/one/nested/a.wav', '/data/one/other/b.wav'])
    assert dict(partition_folders(ctx)) == {'/data': 4, '/data/one': 2, '/data/two': 2}
    part = PartitionCatalog().create(ctx, 'Folder', folder='/data/one').get(1)
    assert {ref.recording_id for ref in part.refs} == {'a', 'c'}
    assert partition_folders(SimpleNamespace(packets={})) == ()
    ctx.packets['d'] = SimpleNamespace(audio_content_id='nested', duration=10,
        audio_paths=['/data/one/nested/deep/d.wav'])
    assert dict(partition_folders(ctx)) == {
        '/data': 5, '/data/one': 3, '/data/one/nested': 1,
        '/data/one/nested/deep': 1, '/data/two': 2}

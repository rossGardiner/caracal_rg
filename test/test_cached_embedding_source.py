"""Real SQLite store prove selective loads and bounded one-pass streaming."""

from collections import Counter
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import numpy.testing as npt
import pytest

from src.CachedEmbeddingSource import CachedEmbeddingSource
from src.EmbeddingStore import EmbeddingStore
from embedding_fixtures import make_store
from src.ProcessingIdentity import identity
from src.EmbeddingCorpus import EmbeddingCorpus, EmbeddingRef, EmbeddingSpaceKey


SIGNATURE = [{"type": "fixture", "parameters": {}}]
SPACE = EmbeddingSpaceKey(identity(SIGNATURE), "model-a")


def save(cache, ref, values, space=SPACE):
    return cache.save(
        recording_id=ref.recording_id, chunk_index=ref.chunk_index,
        pipeline_hash=space.pipeline_hash, embedding_name=space.embedding_name,
        values=values,
    )


@pytest.fixture
def cached_corpus(tmp_path):
    cache, _ = make_store(tmp_path / "cache", ["a-rec", "z-rec", "foreign", "recording-a", "empty-recording", "a", "bad-recording"], signature=SIGNATURE, name=SPACE.embedding_name)
    # Write out of enumeration order and vary stored shape/dtype.
    entries = [
        (EmbeddingRef("z-rec", 1), np.array([[31, 32, 33]], dtype=np.float64)),
        (EmbeddingRef("a-rec", 10), np.array([10, 11, 12], dtype=np.int16)),
        (EmbeddingRef("z-rec", 0), np.array([[[21, 22, 23]]], dtype=np.float32)),
        (EmbeddingRef("a-rec", 2), np.array([[2], [3], [4]], dtype=np.float64)),
    ]
    for ref, values in entries:
        save(cache, ref, values)
    paths = {ref: (ref.recording_id, ref.chunk_index) for ref, _ in entries}
    expected = {
        EmbeddingRef("a-rec", 2): [2, 3, 4],
        EmbeddingRef("a-rec", 10): [10, 11, 12],
        EmbeddingRef("z-rec", 0): [21, 22, 23],
        EmbeddingRef("z-rec", 1): [31, 32, 33],
    }
    other = cache.register_pipeline([{"type": "other", "parameters": {}}])
    for foreign in [EmbeddingSpaceKey(other, "model-a"),
                    EmbeddingSpaceKey(SPACE.pipeline_hash, "other-model")]:
        save(cache, EmbeddingRef("foreign", 0), [99, 99, 99], space=foreign)
    source = CachedEmbeddingSource(cache)
    corpus = EmbeddingCorpus(space=SPACE, source=source)
    return cache, source, corpus, paths, expected


@pytest.fixture
def observe_vectors(monkeypatch):
    """Observe actual vector materialisation, not SQLite's internal page reads."""
    def install(*, allowed_value_paths=None):
        reads = []
        original = EmbeddingStore._result

        def result(store, recording_id, index, key, name, row, dimension):
            ref = (recording_id, index)
            if allowed_value_paths is not None:
                assert ref in allowed_value_paths, "Unrequested vector load"
            reads.append(ref)
            return original(store, recording_id, index, key, name, row, dimension)

        monkeypatch.setattr(EmbeddingStore, "_result", result)
        return reads
    return install


@pytest.mark.parametrize("cache", [None, object(), "cache"])
def test_source_requires_embedding_store(cache):
    with pytest.raises(TypeError, match="EmbeddingStore"):
        CachedEmbeddingSource(cache)


@pytest.mark.parametrize("operation", ["iter_refs", "load_refs", "iter_batches"])
@pytest.mark.parametrize("space", [None, "pipeline-a", ("pipeline-a", "model-a")])
def test_source_requires_space_key(cached_corpus, operation, space):
    _, source, _, _, _ = cached_corpus
    with pytest.raises(TypeError, match="EmbeddingSpaceKey"):
        if operation == "iter_refs":
            list(source.iter_refs(space))
        elif operation == "load_refs":
            source.load_refs(space, ())
        else:
            list(source.iter_batches(space, 2))


@pytest.mark.parametrize("operation", ["iter_refs", "count"])
def test_metadata_enumeration_never_loads_vectors(cached_corpus, observe_vectors, operation):
    _, _, corpus, paths, expected = cached_corpus
    values_read = observe_vectors(allowed_value_paths=set())
    if operation == "iter_refs":
        iterator = corpus.iter_refs()
        assert values_read == []
        assert next(iterator) == next(iter(expected))
        assert values_read == []
        assert list(iterator) == list(expected)[1:]
    else:
        assert corpus.count() == 4
    assert values_read == []


def test_requested_refs_are_loaded_once_in_exact_order(cached_corpus, observe_vectors):
    _, _, corpus, paths, expected = cached_corpus
    requested = (EmbeddingRef("z-rec", 1), EmbeddingRef("a-rec", 2), EmbeddingRef("z-rec", 0))
    selected_paths = [paths[ref] for ref in requested]
    values_read = observe_vectors(allowed_value_paths=set(selected_paths))

    batch = corpus.load_refs(ref for ref in requested)

    assert batch.refs == requested
    npt.assert_array_equal(batch.vectors, [expected[ref] for ref in requested])
    assert batch.vectors.dtype == np.float32
    assert batch.vectors.flags.c_contiguous
    assert not batch.vectors.flags.writeable
    assert values_read == selected_paths


def test_empty_request_performs_no_io(cached_corpus, observe_vectors):
    _, source, _, _, _ = cached_corpus
    values_read = observe_vectors(allowed_value_paths=set())
    batch = source.load_refs(SPACE, iter(()))
    assert batch.refs == ()
    assert batch.vectors.shape == (0, 0)
    assert batch.vectors.dtype == np.float32
    assert not batch.vectors.flags.writeable
    assert values_read == []


def test_missing_entry_stops_requested_load_and_identifies_missing_ref(cached_corpus, monkeypatch):
    cache, _, corpus, _, expected = cached_corpus
    first, later = list(expected)[:2]
    missing = EmbeddingRef("missing-recording", 17)
    load = Mock(wraps=cache.load_many)
    monkeypatch.setattr(cache, "load_many", load)

    with pytest.raises(FileNotFoundError, match="missing.*missing-recording.*17"):
        corpus.load_refs([first, missing, later])

    load.assert_called_once_with(SPACE.pipeline_hash, SPACE.embedding_name,
                                 [(r.recording_id, r.chunk_index) for r in (first, missing, later)])


@pytest.mark.parametrize(
    "values, expected",
    [(7, [7]), ([3, 4], [3, 4]), ([[1, 2, 3]], [1, 2, 3]),
     ([[1], [2], [3]], [1, 2, 3]),
     (np.arange(6).reshape(2, 3).T, [0, 3, 1, 4, 2, 5])],
    ids=["scalar", "preserve-magnitudes", "row", "column", "matrix-row-major"],
)
@pytest.mark.parametrize("operation", ["load_refs", "iter_batches"])
def test_stored_values_normalise_to_float32_feature_rows(tmp_path, values, expected, operation):
    cache, _ = make_store(tmp_path / "cache", ["a-rec", "z-rec", "foreign", "recording-a", "empty-recording", "a", "bad-recording"], signature=SIGNATURE, name=SPACE.embedding_name)
    ref = EmbeddingRef("recording-a", 0)
    save(cache, ref, values)
    source = CachedEmbeddingSource(cache)
    batch = source.load_refs(SPACE, [ref]) if operation == "load_refs" else next(source.iter_batches(SPACE, 2))
    assert batch.refs == (ref,)
    assert batch.vectors.shape == (1, len(expected))
    assert batch.vectors.dtype == np.float32
    assert batch.vectors.flags.c_contiguous
    assert not batch.vectors.flags.writeable
    npt.assert_array_equal(batch.vectors[0], expected)


@pytest.mark.parametrize("values", [[], [[]], np.empty((2, 0))])
def test_empty_cached_vectors_are_rejected_at_write(tmp_path, values):
    cache, _ = make_store(tmp_path, ["empty-recording"], signature=SIGNATURE, name=SPACE.embedding_name)
    with pytest.raises(ValueError, match="dimension"):
        save(cache, EmbeddingRef("empty-recording", 3), values)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 4, 10])
def test_streaming_is_lazy_bounded_and_decodes_each_vector_once(
    cached_corpus, observe_vectors, monkeypatch, batch_size
):
    cache, _, corpus, paths, expected = cached_corpus
    values_read = observe_vectors()
    # Streaming must use the store iterator, not enumerate then reload.
    monkeypatch.setattr(cache, "load_many", Mock(side_effect=AssertionError("random-access load")))
    monkeypatch.setattr(cache, "iter_embedding_refs", Mock(side_effect=AssertionError("second scan")))
    iterator = corpus.iter_batches(batch_size)
    assert values_read == []
    batches, snapshots = [], []
    yielded_rows = 0

    for batch in iterator:
        batches.append(batch)
        snapshots.append(batch.vectors.copy())
        assert 0 < len(batch) <= batch_size
        yielded_rows += len(batch)
        # No eager loading past the current yielded batch.
        assert len(values_read) == yielded_rows
        npt.assert_array_equal(batch.vectors, [expected[ref] for ref in batch.refs])

    assert [len(batch) for batch in batches] == [
        min(batch_size, 4 - start) for start in range(0, 4, batch_size)
    ]
    assert tuple(ref for batch in batches for ref in batch.refs) == tuple(expected)
    assert values_read == [paths[ref] for ref in expected]
    assert all(count == 1 for count in Counter(values_read).values())
    for batch, snapshot in zip(batches, snapshots):
        assert not batch.vectors.flags.writeable
        npt.assert_array_equal(batch.vectors, snapshot)


@pytest.mark.parametrize("size", [0, -1])
def test_source_rejects_nonpositive_batch_size_before_io(cached_corpus, observe_vectors, size):
    _, source, _, _, _ = cached_corpus
    values_read = observe_vectors()
    with pytest.raises(ValueError, match="batch_size"):
        list(source.iter_batches(SPACE, size))
    assert values_read == []


def test_dimension_mismatch_is_rejected_at_write(tmp_path):
    cache, _ = make_store(tmp_path, ["a"], signature=SIGNATURE, name=SPACE.embedding_name)
    save(cache, EmbeddingRef("a", 0), [1, 2])
    with pytest.raises(ValueError, match="dimension"):
        save(cache, EmbeddingRef("a", 1), [3, 4, 5])
    assert len(list(CachedEmbeddingSource(cache).iter_batches(SPACE, 2))) == 1


@pytest.mark.parametrize("count", [0, 128, 257])
def test_stream_progress_reports_actual_work_without_a_second_scan(tmp_path, observe_vectors, count):
    cache, _ = make_store(tmp_path / "cache", ["a-rec", "z-rec", "foreign", "recording-a", "empty-recording", "a", "bad-recording"], signature=SIGNATURE, name=SPACE.embedding_name)
    paths = [("recording-a", index) for index in range(count)]
    for _, index in paths:
        save(cache, EmbeddingRef("recording-a", index), [index, -index])
    values_read = observe_vectors()
    progress = []
    corpus = EmbeddingCorpus(space=SPACE, source=CachedEmbeddingSource(cache))

    batches = list(corpus.iter_batches(
        64, progress_callback=lambda scanned: progress.append((scanned, len(values_read)))
    ))

    assert sum(len(batch) for batch in batches) == count
    assert values_read == paths
    assert progress[-1] == (count, count)
    assert progress == sorted(progress)
    assert set(progress) == {(number, number) for number in range(128, count + 1, 128)} | {(count, count)}
    # A final callback may repeat the last periodic count; no rescan is needed.


def test_real_cache_sampling_scans_metadata_once_and_loads_only_selected_vectors(
    cached_corpus, observe_vectors
):
    _, _, corpus, paths, expected = cached_corpus
    values_read = observe_vectors()
    excluded = EmbeddingRef("a-rec", 2)
    progress = []

    batch = corpus.sample(2, seed=7, exclude_refs=[excluded], progress_interval=3,
                          progress_callback=progress.append)

    assert len(batch) == 2
    assert excluded not in batch.refs
    assert batch.refs == tuple(sorted(batch.refs))
    selected_paths = [paths[ref] for ref in batch.refs]
    assert values_read == selected_paths
    assert progress == [3, 4]
    npt.assert_array_equal(batch.vectors, [expected[ref] for ref in batch.refs])


def test_missing_space_is_empty_for_enumeration_count_sampling_and_streaming(cached_corpus):
    cache, _, _, _, _ = cached_corpus
    corpus = EmbeddingCorpus(
        space=EmbeddingSpaceKey("missing-pipeline", "missing-model"),
        source=CachedEmbeddingSource(cache),
    )
    assert list(corpus.iter_refs()) == []
    assert corpus.count() == 0
    assert corpus.sample(3, seed=1).refs == ()
    progress = []
    assert list(corpus.iter_batches(2, progress_callback=progress.append)) == []
    assert progress == [0]

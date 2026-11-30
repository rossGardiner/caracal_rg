"""SQLite reference catalogue integration with real legacy NPZ archives."""
from concurrent.futures import ThreadPoolExecutor
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.EmbeddingCache import EmbeddingCache
from src.CachedEmbeddingSource import CachedEmbeddingSource
from src.EmbeddingCorpus import EmbeddingCorpus, EmbeddingSpaceKey, EmbeddingRef
from src.EmbeddingWorkPlanner import cached_indices, inventory

SPACE = ('a' * 64, 'perch_v2')
RECORDING = 'b' * 64


def save(cache, chunk, recording=RECORDING, space=SPACE):
    return cache.save(recording, chunk, *space, values=np.array([chunk, 2], dtype=np.float32))


def corpus(cache, space=SPACE):
    return EmbeddingCorpus(space=EmbeddingSpaceKey(*space), source=CachedEmbeddingSource(cache))


def test_migration_is_metadata_only_and_persists_across_instances(tmp_path, monkeypatch):
    cache = EmbeddingCache(tmp_path)
    paths = [save(cache, i) for i in range(4)]
    assert not cache.index.path.exists()
    original = cache._read_embedding_ref
    opened = []
    def observe(path, *space):
        opened.append(path)
        return original(path, *space)
    monkeypatch.setattr(cache, '_read_embedding_ref', observe)
    assert corpus(cache).count() == 4
    assert opened == paths
    assert cache.index.path.is_file()
    with sqlite3.connect(cache.index.path) as db:
        assert db.execute('SELECT DISTINCT recording_id FROM refs').fetchall() == [(RECORDING,)]
        assert 'values' not in {row[1] for row in db.execute('PRAGMA table_info(refs)')}
    reopened = EmbeddingCache(tmp_path)
    def no_load(*args, **kwargs):
        raise AssertionError('Unchanged index must not open archives')
    monkeypatch.setattr(np, 'load', no_load)
    assert corpus(reopened).estimate_count() == 4
    assert corpus(reopened).count() == 4
    assert list(corpus(reopened).iter_refs()) == [EmbeddingRef(RECORDING, i) for i in range(4)]


def test_incremental_changes_only_open_new_or_replaced_archives(tmp_path, monkeypatch):
    cache = EmbeddingCache(tmp_path)
    first = save(cache, 0)
    second = save(cache, 1)
    save(cache, 2, 'other-recording')
    assert corpus(cache).count() == 3
    new = save(cache, 3)
    save(cache, 1)  # atomic replacement
    first.unlink()
    original = cache._read_embedding_ref
    opened = []
    def observe(path, *space):
        opened.append(path)
        return original(path, *space)
    monkeypatch.setattr(cache, '_read_embedding_ref', observe)
    assert corpus(cache).count() == 3
    assert opened == [second, new]
    assert set(corpus(cache).iter_refs()) == {
        EmbeddingRef(RECORDING, 1), EmbeddingRef(RECORDING, 3), EmbeddingRef('other-recording', 2)}
    assert opened == [second, new]
    import shutil
    shutil.rmtree(second.parent)
    assert corpus(cache).count() == 1


def test_sampling_after_migration_opens_only_selected_vectors(tmp_path, monkeypatch):
    cache = EmbeddingCache(tmp_path)
    for i in range(40):
        save(cache, i)
    c = corpus(cache)
    assert c.estimate_count() == 40
    real_load = np.load
    opened = []
    def observe(path, **kwargs):
        opened.append(Path(path))
        return real_load(path, **kwargs)
    monkeypatch.setattr(np, 'load', observe)
    progress = []
    result = c.sample(5, seed=8, exclude_refs=[EmbeddingRef(RECORDING, 1)],
                      progress_callback=progress.append, progress_interval=10)
    assert len(result) == 5
    assert EmbeddingRef(RECORDING, 1) not in result.refs
    assert opened == [cache._get_path(r.recording_id, r.chunk_index, *SPACE) for r in result.refs]
    assert progress[-1] == 40
    np.testing.assert_array_equal(result.vectors[:, 0], [r.chunk_index for r in result.refs])


def test_spaces_are_isolated_and_missing_database_is_rebuilt(tmp_path):
    cache = EmbeddingCache(tmp_path)
    save(cache, 0)
    save(cache, 1, space=('other', SPACE[1]))
    save(cache, 2, space=(SPACE[0], 'other-model'))
    assert corpus(cache).count() == 1
    assert corpus(cache, ('other', SPACE[1])).count() == 1
    assert corpus(cache, (SPACE[0], 'other-model')).count() == 1
    cache.index.path.unlink()
    assert corpus(EmbeddingCache(tmp_path)).count() == 1


def test_corrupt_index_falls_back_to_original_cache(tmp_path, caplog):
    cache = EmbeddingCache(tmp_path)
    save(cache, 0)
    cache.index.path.write_bytes(b'not sqlite')
    c = corpus(cache)
    assert c.estimate_count() == 1
    assert c.count() == 1
    assert list(c.iter_refs()) == [EmbeddingRef(RECORDING, 0)]
    assert 'Embedding index unavailable' in caplog.text
    with cache.coverage_index() as reader:
        assert cached_indices(cache, RECORDING, *SPACE, reader) == {0}


def test_coverage_uses_current_catalogue_and_falls_back_without_migrating(tmp_path, monkeypatch):
    cache = EmbeddingCache(tmp_path)
    save(cache, 0)
    with cache.coverage_index() as reader:
        assert cached_indices(cache, RECORDING, *SPACE, reader) == {0}
    assert not cache.index.path.exists()
    assert corpus(cache).count() == 1
    with cache.coverage_index() as reader:
        assert reader(RECORDING, *SPACE) == {0}
        assert cached_indices(cache, RECORDING, *SPACE, reader) == {0}
    save(cache, 2)
    with cache.coverage_index() as reader:
        assert reader(RECORDING, *SPACE) is None
        assert cached_indices(cache, RECORDING, *SPACE, reader) == {0, 2}


def test_independent_worker_connections_can_query_same_cache(tmp_path):
    cache = EmbeddingCache(tmp_path)
    for i in range(12):
        save(cache, i)
    def read(_):
        return corpus(EmbeddingCache(tmp_path)).count()
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(read, range(8))) == [12] * 8


def test_interrupted_reconciliation_rolls_back_and_can_retry(tmp_path, monkeypatch):
    cache = EmbeddingCache(tmp_path)
    save(cache, 0)
    assert corpus(cache).count() == 1
    save(cache, 1)
    original = cache.index._reconcile_directory
    def interrupted(*args):
        original(*args)
        raise RuntimeError('interrupted')
    monkeypatch.setattr(cache.index, '_reconcile_directory', interrupted)
    with pytest.raises(RuntimeError, match='interrupted'):
        corpus(cache).count()
    with sqlite3.connect(cache.index.path) as db:
        assert db.execute('SELECT COUNT(*) FROM refs').fetchone() == (1,)
    monkeypatch.setattr(cache.index, '_reconcile_directory', original)
    assert corpus(cache).count() == 2


def test_inventory_keeps_partial_chunk_coverage_and_detects_deletion(tmp_path):
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    cache = EmbeddingCache(tmp_path)
    save(cache, 0)
    last = save(cache, 2)
    assert corpus(cache).count() == 2
    packet = SimpleNamespace(recording_id=RECORDING, duration=12.0)
    links = (None, SimpleNamespace(chunk_grid=CanonicalChunkGrid(5)),
             None, None, None, SimpleNamespace(cache=cache),
             SimpleNamespace(get_config_hash=lambda: SPACE[0], embedding_name=SPACE[1]), None)
    assert inventory(None, links=links, packets=[packet]).prepared == 7.0
    last.unlink()
    assert inventory(None, links=links, packets=[packet]).prepared == 5.0

"""Index-only coverage and reference enumeration in SQLite."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest

from embedding_fixtures import make_store, packet
from src.CachedEmbeddingSource import open_embedding_corpus
from src.EmbeddingStore import EmbeddingStore


@pytest.fixture
def populated(tmp_path):
    store, space = make_store(tmp_path, ["a", "b"])
    for rec, index in [("a", 0), ("a", 2), ("a", 10), ("b", 0)]:
        store.save(rec, index, space.pipeline_hash, space.embedding_name, [index, 1])
    return store, space


def test_metadata_queries_never_decode_vectors(populated, monkeypatch):
    store, space = populated
    monkeypatch.setattr(store, "_decode", Mock(side_effect=AssertionError("decoded vector")))
    corpus = open_embedding_corpus(store, space)
    assert corpus.count() == 4
    assert len(list(corpus.iter_refs())) == 4
    with store.coverage_index() as indices:
        assert indices("a", space.pipeline_hash, space.embedding_name) == {0, 2, 10}
    with store.coverage_counts() as counts:
        assert counts("a", space.pipeline_hash, space.embedding_name, 3) == (2, True)
        assert counts("a", space.pipeline_hash, space.embedding_name, 4) == (2, False)
        assert counts("a", space.pipeline_hash, space.embedding_name, 0) == (0, False)


def test_independent_worker_connections_read_same_store(populated):
    store, space = populated
    def read(_):
        reader = EmbeddingStore(store.path)
        reader.bind_recordings([packet("a"), packet("b")])
        return reader.count_embeddings(space.pipeline_hash, space.embedding_name)
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(read, range(12))) == [4] * 12


def test_counts_and_indices_follow_committed_changes(populated):
    store, space = populated
    key, name = space.pipeline_hash, space.embedding_name
    assert store.count_embeddings(key, name) == 4
    store.save("a", 1, key, name, [1, 1])
    with store.coverage_counts() as counts:
        assert counts("a", key, name, 3) == (3, True)
    with store.coverage_index() as indices:
        assert indices("a", key, name) == {0, 1, 2, 10}
    assert store.count_embeddings(key, name) == 5


def test_event_aliases_share_storage_without_merging_references(tmp_path):
    store, space = make_store(tmp_path, [packet("a", "same"), packet("b", "same")])
    key, name = space.pipeline_hash, space.embedding_name
    assert store.save("a", 0, key, name, np.ones(2)) == 1
    assert store.save("b", 0, key, name, np.ones(2)) == 0
    assert store.count_embeddings(key, name) == 2
    assert [r.recording_id for r in open_embedding_corpus(store, space).iter_refs()] == ["a", "b"]

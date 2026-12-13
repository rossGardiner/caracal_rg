"""Regression tests for the authoritative SQLite embedding store."""
from contextlib import closing
import sqlite3

import numpy as np
import pytest

from embedding_fixtures import make_store, packet
from src.EmbeddingStore import EmbeddingStore


@pytest.fixture
def populated(tmp_path):
    store, space = make_store(tmp_path, ("a", "b"))
    return store, space.pipeline_hash, space.embedding_name


def test_default_store_reuses_existing_os_cache(monkeypatch, tmp_path):
    import sys
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    legacy = tmp_path / "audio-analysis/embeddings/embeddings.sqlite3"
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    assert EmbeddingStore().path == tmp_path / "audio-analysis/embeddings/embeddings.sqlite3"


@pytest.mark.parametrize("values", [[1, 2], np.array([[1, 2]], dtype=np.float64),
                                    np.array([1, 2], dtype=np.int16)])
def test_roundtrip_and_numeric_representation(populated, values):
    store, key, name = populated
    assert store.save("a", 0, key, name, values, {"site": "forest"}) == 1
    item = store.load("a", 0, key, name)
    assert item["recording_id"] == "a" and item["chunk_index"] == 0
    assert item["pipeline_hash"] == key and item["embedding_name"] == name
    assert item["metadata"] == {"site": "forest"}
    assert item["loaded_from_cache"]
    assert item["values"].dtype == np.float32
    np.testing.assert_array_equal(item["values"], [1, 2])
    assert store.has_embedding("a", 0, key, name)
    assert store.load("a", 1, key, name) is None


def test_space_recording_and_chunk_isolation(populated):
    store, key, name = populated
    other = store.register_pipeline([{"type": "other", "parameters": {}}])
    for rec, index, pipeline, output, value in [
        ("a", 0, key, name, 1), ("b", 0, key, name, 2),
        ("a", 1, key, name, 3), ("a", 0, other, name, 4),
        ("a", 0, key, "other", 5),
    ]:
        store.save(rec, index, pipeline, output, [value])
        assert store.load(rec, index, pipeline, output)["values"][0] == value
    assert store.count_embeddings(key, name) == 3
    assert store.count_embeddings(other, name) == 1
    assert store.count_embeddings(key, "other") == 1
    assert store.count_embeddings(key, name, ["b"]) == 1


@pytest.mark.parametrize("index", [-1, 1.5, True])
def test_invalid_chunk_indices_are_rejected(populated, index):
    store, key, name = populated
    with pytest.raises(ValueError, match="chunk index"):
        store.save("a", index, key, name, [1])
    assert store.count_embeddings(key, name) == 0


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")], np.zeros(65537)])
def test_invalid_vectors_are_rejected(populated, values):
    store, key, name = populated
    with pytest.raises(ValueError, match="dimension|non-finite"):
        store.save("a", 0, key, name, values)
    assert store.count_embeddings(key, name) == 0


def test_requires_registered_identity(populated):
    store, key, name = populated
    for rec, pipeline in [("unknown", key), ("a", "unknown")]:
        with pytest.raises(ValueError, match="Register pipeline"):
            store.save(rec, 0, pipeline, name, [1])


def test_identical_duplicates_and_conflicting_vectors(populated):
    store, key, name = populated
    assert store.save("a", 0, key, name, [1, 2]) == 1
    assert store.save("a", 0, key, name, [1, 2]) == 0
    with pytest.raises(ValueError, match="Conflicting vectors"):
        store.save("a", 0, key, name, [2, 3])
    np.testing.assert_array_equal(store.load("a", 0, key, name)["values"], [1, 2])
    assert store.count_embeddings(key, name) == 1


def test_batch_failure_rolls_back_every_new_row(populated):
    store, key, name = populated
    store.save("a", 0, key, name, [1, 2])
    with pytest.raises(ValueError, match="dimension"):
        store.save_batch([("a", 1, key, name, [3, 4], {}),
                          ("b", 0, key, name, [5], {})])
    assert store.count_embeddings(key, name) == 1
    assert store.load("a", 1, key, name) is None


@pytest.mark.parametrize("column,value", [("vector", b"x"), ("checksum", b"x" * 32)])
def test_corrupt_vectors_are_rejected_on_read(populated, column, value):
    store, key, name = populated
    store.save("a", 0, key, name, [1, 2])
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute(f"UPDATE embeddings SET {column}=?", (value,))
    # Metadata-only queries must not decode a vector.
    assert store.count_embeddings(key, name) == 1
    with pytest.raises(ValueError, match="Corrupt embedding"):
        store.load("a", 0, key, name)


def test_ordered_iteration_and_missing_space(populated):
    store, key, name = populated
    for rec, index in [("b", 2), ("a", 12), ("a", 2), ("a", 1)]:
        store.save(rec, index, key, name, [index])
    assert [(v["recording_id"], v["chunk_index"]) for v in store.iter_embeddings(key, name)] == [
        ("a", 1), ("a", 2), ("a", 12), ("b", 2)]
    assert list(store.iter_embeddings(key, "unknown")) == []
    assert store.count_embeddings(key, "unknown") == 0


def test_database_can_be_reopened_and_rebound_to_different_recording_event(tmp_path):
    store, space = make_store(tmp_path, [packet("original", "same")])
    store.save("original", 0, space.pipeline_hash, space.embedding_name, [1, 2])
    target = EmbeddingStore(store.path)
    target.bind_recordings([packet("relocated", "same")])
    item = target.load("relocated", 0, space.pipeline_hash, space.embedding_name)
    assert item["recording_id"] == "relocated"
    np.testing.assert_array_equal(item["values"], [1, 2])
    assert target.load("original", 0, space.pipeline_hash, space.embedding_name) is None

"""Portable database snapshot and transaction lifecycle."""
import pytest
import numpy as np

from embedding_fixtures import make_store


def test_export_and_merge_preserve_vectors_and_skip_duplicates(tmp_path):
    source, space = make_store(tmp_path / "source")
    destination, _ = make_store(tmp_path / "destination")
    key, name = space.pipeline_hash, space.embedding_name
    source.save("recording", 0, key, name, [1, 2])
    source.save("recording", 1, key, name, [3, 4])
    destination.save("recording", 0, key, name, [1, 2])
    snapshot = tmp_path / "shared.sqlite3"
    source.export_snapshot(snapshot)
    destination.merge(snapshot)
    assert destination.count_embeddings(key, name) == 2
    np.testing.assert_array_equal(destination.load("recording", 1, key, name)["values"], [3, 4])
    destination.merge(snapshot)
    assert destination.count_embeddings(key, name) == 2
    with pytest.raises(FileExistsError):
        source.export_snapshot(snapshot)


def test_conflicting_merge_rolls_back(tmp_path):
    source, space = make_store(tmp_path / "source")
    destination, _ = make_store(tmp_path / "destination")
    key, name = space.pipeline_hash, space.embedding_name
    source.save("recording", 0, key, name, [1, 2])
    source.save("recording", 1, key, name, [3, 4])
    destination.save("recording", 1, key, name, [8, 9])
    with pytest.raises(ValueError, match="Conflicting"):
        destination.merge(source.path)
    assert destination.load("recording", 0, key, name) is None
    np.testing.assert_array_equal(destination.load("recording", 1, key, name)["values"], [8, 9])


def test_cancelled_export_leaves_no_destination(tmp_path):
    store, space = make_store(tmp_path / "source")
    store.save("recording", 0, space.pipeline_hash, space.embedding_name, [1])
    target = tmp_path / "cancelled.sqlite3"
    calls = 0
    def check():
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        store.export_snapshot(target, check=check)
    assert not target.exists()
    assert not list(tmp_path.glob("*.sqlite3"))

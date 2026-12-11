"""Synthetic embeddings with the same identity contract as preparation."""
from types import SimpleNamespace

from src.EmbeddingStore import EmbeddingStore
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.ProcessingIdentity import identity


def packet(recording_id, content=None):
    manifest = {"test_audio": recording_id if content is None else content}
    return SimpleNamespace(recording_id=recording_id, audio_content_id=identity(manifest),
                           audio_manifest=manifest)


def make_store(path, recordings=("recording",), *, signature=None, name="embedding"):
    store = EmbeddingStore(path)
    signature = signature or [{"type": "fixture", "parameters": {}}]
    space = EmbeddingSpaceKey(store.register_pipeline(signature), name)
    store.bind_recordings([packet(r) if isinstance(r, str) else r for r in recordings])
    return store, space

import numpy as np

from src.EmbeddingStore import EmbeddingStore
from src.EmbeddingCorpus import (
    EmbeddingBatch,
    EmbeddingCorpus,
    EmbeddingRef,
    EmbeddingSpaceKey,
)


class CachedEmbeddingSource:
    """Adapt the portable SQLite store to the bounded EmbeddingCorpus API."""

    def __init__(
        self,
        cache: EmbeddingStore,
        *, recording_ids=None,
    ):
        if not isinstance(cache, EmbeddingStore):
            raise TypeError("cache must be an EmbeddingStore")

        self.cache = cache
        self.recording_ids = None if recording_ids is None else frozenset(recording_ids)

    def estimate_count(self, space):
        if self.recording_ids is not None:
            return self.count(space)
        return self.cache.estimate_embedding_count(
            space.pipeline_hash, space.embedding_name,
        )

    def count(self, space):
        return self.cache.count_embeddings(space.pipeline_hash, space.embedding_name, self.recording_ids)

    def iter_refs(
        self,
        space: EmbeddingSpaceKey,
    ):
        if not isinstance(space, EmbeddingSpaceKey):
            raise TypeError("space must be an EmbeddingSpaceKey")

        for identity in self.cache.indexed_embedding_refs(
            pipeline_hash=space.pipeline_hash,
            embedding_name=space.embedding_name, recording_ids=self.recording_ids,
        ):
            if self.recording_ids is not None and identity["recording_id"] not in self.recording_ids:
                continue
            yield EmbeddingRef(
                recording_id=identity["recording_id"],
                chunk_index=identity["chunk_index"],
            )

    def load_refs(
        self,
        space: EmbeddingSpaceKey,
        refs,
    ):
        if not isinstance(space, EmbeddingSpaceKey):
            raise TypeError("space must be an EmbeddingSpaceKey")

        refs = tuple(refs)

        if not refs:
            return self._empty_batch()

        if self.recording_ids is not None and any(ref.recording_id not in self.recording_ids for ref in refs):
            raise FileNotFoundError('Training recording is no longer in this project')
        rows = []
        for start in range(0, len(refs), self.cache.PAGE):
            group = refs[start:start + self.cache.PAGE]
            for ref, item in zip(group, self.cache.load_many(space.pipeline_hash, space.embedding_name,
                                                            [(r.recording_id, r.chunk_index) for r in group])):
                if item is None:
                    raise FileNotFoundError(f'Cached embedding missing: {ref}')
                rows.append(self._normalise_vector(ref, item['values']))
        vectors = np.stack(rows)

        return EmbeddingBatch(
            refs=refs,
            vectors=vectors,
        )

    def iter_batches(
        self,
        space: EmbeddingSpaceKey,
        batch_size,
        progress_callback=None,
    ):
        """Stream keyset-paged database rows into fixed-size matrices."""

        if not isinstance(space, EmbeddingSpaceKey):
            raise TypeError("space must be an EmbeddingSpaceKey")

        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than zero")

        refs = []
        vectors = None
        row_index = 0
        expected_dimension = None
        scanned_count = 0
        progress_interval = 128

        for embedding in self.cache.iter_embeddings(
            pipeline_hash=space.pipeline_hash,
            embedding_name=space.embedding_name,
            recording_ids=self.recording_ids,
        ):
            ref = EmbeddingRef(
                recording_id=embedding["recording_id"],
                chunk_index=embedding["chunk_index"],
            )
            vector = self._normalise_vector(
                ref,
                embedding["values"],
            )

            if expected_dimension is None:
                expected_dimension = vector.size
            else:
                self._require_dimension(
                    ref,
                    vector,
                    expected_dimension,
                )

            if vectors is None:
                vectors = np.empty(
                    (
                        batch_size,
                        expected_dimension,
                    ),
                    dtype=np.float32,
                )

            refs.append(ref)
            vectors[row_index] = vector
            row_index += 1
            scanned_count += 1

            if (
                progress_callback is not None
                and scanned_count % progress_interval == 0
            ):
                progress_callback(scanned_count)

            if row_index < batch_size:
                continue

            yield EmbeddingBatch(
                refs=tuple(refs),
                vectors=vectors,
            )

            refs = []
            vectors = None
            row_index = 0

        if row_index:
            yield EmbeddingBatch(
                refs=tuple(refs),
                vectors=vectors[:row_index],
            )

        if progress_callback is not None:
            progress_callback(scanned_count)

    @staticmethod
    def _normalise_vector(
        ref: EmbeddingRef,
        values,
    ):
        vector = np.asarray(
            values,
            dtype=np.float32,
        ).reshape(-1)

        if vector.size == 0:
            raise ValueError(
                f"Cached embedding {ref} contains no values"
            )

        return vector

    @staticmethod
    def _require_dimension(
        ref: EmbeddingRef,
        vector,
        expected_dimension,
    ):
        if vector.size != expected_dimension:
            raise ValueError(
                "Cached embeddings in one embedding space have different "
                f"dimensions: expected {expected_dimension}, but {ref} "
                f"has {vector.size}"
            )

    @staticmethod
    def _empty_batch():
        return EmbeddingBatch(
            refs=(),
            vectors=np.empty(
                (0, 0),
                dtype=np.float32,
            ),
        )


def open_embedding_corpus(store, space, *, recording_ids=None):
    """Construct a lazy corpus over a store without reading any vectors."""
    if not isinstance(space, EmbeddingSpaceKey):
        raise TypeError("space must be an EmbeddingSpaceKey")
    return EmbeddingCorpus(space=space, source=CachedEmbeddingSource(
        store, recording_ids=recording_ids))

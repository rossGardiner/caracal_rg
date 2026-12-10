# src/EmbeddingCacheSaver.py

from src.AudioBuffer import AudioBuffer
from src.EmbeddingsCreator import EmbeddingsCreator
from src.PipelineLink import PipelineLink


class EmbeddingCacheSaver(PipelineLink):
    """Pipeline link that persists newly-created embeddings to an EmbeddingStore.

    Works with an EmbeddingsCreator instance and an EmbeddingStore. When
    an AudioBuffer reaches this link, its named embedding is written to the
    cache if it was not already loaded from cache.
    """
    INCLUDE_IN_PIPELINE_CONFIG = False

    def __init__(
        self,
        cache,
        embeddings_creator,
    ):
        """Create an EmbeddingCacheSaver.

        Args:
            cache (EmbeddingStore): Cache object to write embeddings into.
            embeddings_creator (EmbeddingsCreator): Source of embedding metadata
                (used to resolve embedding_name).

        Raises:
            TypeError: If embeddings_creator is not an EmbeddingsCreator.
        """
        super().__init__()

        if not isinstance(
            embeddings_creator,
            EmbeddingsCreator,
        ):
            raise TypeError(
                "EmbeddingCacheSaver expects an "
                "EmbeddingsCreator"
            )

        self.cache = cache
        self.embeddings_creator = embeddings_creator
        self._pending = []
        self._packet = None
        self._bytes = 0

    def configuration_parameters(self):
        """Return configuration parameters for this link.

        Returns:
            dict: Empty dict (this link has no configurable parameters).
        """
        return {}

    def flush(self):
        """Commit completed chunks; failed batches are never retried silently."""
        if not self._pending:
            return
        rows, self._pending = self._pending, []
        self._bytes = 0
        # Source reads are validated by AudioBufferLoader / AudioReader.
        with self.measure_stage('sqlite_commit'):
            self.cache.save_batch(rows)

    def next_audio(self, audio):
        """Receive an AudioBuffer and save its embedding to cache if needed.

        Args:
            audio (AudioBuffer): Buffer containing embeddings.

        Raises:
            TypeError: If audio is not an AudioBuffer.
            ValueError: If the requested embedding is missing from audio.embeddings.
        """
        if not isinstance(audio, AudioBuffer):
            raise TypeError(
                "EmbeddingCacheSaver expects an AudioBuffer"
            )

        embedding_name = (
            self.embeddings_creator.embedding_name
        )

        embedding = audio.embeddings.get(
            embedding_name
        )

        if embedding is None:
            raise ValueError(
                f"AudioBuffer has no embedding named "
                f"{embedding_name!r}"
            )

        if not embedding.get(
            "loaded_from_cache",
            False,
        ):

            if audio.recording_id is None:
                raise ValueError(
                    "Cannot cache an embedding for an "
                    "AudioBuffer without recording_id"
                )

            if audio.chunk_index is None:
                raise ValueError(
                    "Cannot cache an embedding for an "
                    "AudioBuffer without chunk_index"
                )

            if self._packet is not audio.packet:
                self.flush()
                self._packet = audio.packet
            values = embedding['values'].copy()
            self._pending.append((audio.recording_id, audio.chunk_index,
                                  embedding['pipeline_hash'], embedding_name,
                                  values, embedding.get('metadata', {})))
            self._bytes += values.nbytes
            if len(self._pending) >= 64 or self._bytes >= 8 * 1024 * 1024:
                self.flush()

        if self.callback is not None:
            self.callback.next_audio(audio)

# src/EmbeddingCache.py

import json
import logging
import sqlite3
from contextlib import contextmanager
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.ApplicationIdentity import STORAGE_DIRECTORY
from src.EmbeddingIndex import EmbeddingIndex


_LOG = logging.getLogger(__name__)


class EmbeddingCache:
    """Simple persistent on-disk cache for numeric embeddings.

    Stores and retrieves embedding arrays and small JSON metadata using
    compressed NumPy (.npz) files under a configured root directory.

    Args:
        root_directory (str): Directory where embeddings are stored. Created
            automatically if it does not exist.

    Raises:
        OSError: If the root directory cannot be created.
    """
    def __init__(self, root_directory="cache/embeddings"):
        """Initialize the embedding cache.

        Args:
            root_directory (str): Path to the cache root directory. Expanded
                and resolved to an absolute path.
        """
        # Keep "cache/embeddings" as a portable default in saved pipelines.
        # Only resolve it to a machine-specific location when the cache opens.
        if str(root_directory) == "cache/embeddings":
            from PySide6.QtCore import QStandardPaths

            base = QStandardPaths.writableLocation(
                QStandardPaths.StandardLocation.GenericCacheLocation
            )
            if not base:
                raise OSError("Could not determine the system cache directory")
            root_directory = Path(base) / STORAGE_DIRECTORY / "embeddings"

        self.root_directory = Path(
            root_directory
        ).expanduser().resolve()

        self.root_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.index = EmbeddingIndex(self)

    def load(self, recording_id, chunk_index, pipeline_hash, embedding_name):
        """Load the cached embedding for one canonical recording chunk."""

        path = self._get_path(
            recording_id=recording_id,
            chunk_index=chunk_index,
            pipeline_hash=pipeline_hash,
            embedding_name=embedding_name,
        )

        if not path.is_file():
            return None

        with np.load(
            path,
            allow_pickle=False,
        ) as saved:

            values = saved["values"]

            metadata = json.loads(
                saved["metadata"].item()
            )

            stored_recording_id = (
                saved["recording_id"].item()
            )

            stored_chunk_index = int(
                saved["chunk_index"].item()
            )

            stored_pipeline_hash = (
                saved["pipeline_hash"].item()
            )

            stored_embedding_name = (
                saved["embedding_name"].item()
            )

        #
        # The path already identifies these values, but storing
        # them inside the file lets us detect misplaced/corrupt
        # cache entries.
        #
        if stored_recording_id != recording_id:
            raise ValueError(
                f"Cached recording_id mismatch at {path}"
            )

        if stored_chunk_index != chunk_index:
            raise ValueError(
                f"Cached chunk_index mismatch at {path}"
            )

        if stored_pipeline_hash != pipeline_hash:
            raise ValueError(
                f"Cached pipeline_hash mismatch at {path}"
            )

        if stored_embedding_name != embedding_name:
            raise ValueError(
                f"Cached embedding_name mismatch at {path}"
            )

        return {
            "values": values,
            "pipeline_hash": pipeline_hash,
            "metadata": metadata,
            "loaded_from_cache": True,
        }
        
    def save(self, recording_id, chunk_index, pipeline_hash, embedding_name, values, metadata=None):
        """Save the embedding for one canonical recording chunk."""

        path = self._get_path(
            recording_id=recording_id,
            chunk_index=chunk_index,
            pipeline_hash=pipeline_hash,
            embedding_name=embedding_name,
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = (
            path.parent
            / (
                f".{path.name}."
                f"{uuid4().hex}.tmp.npz"
            )
        )

        try:
            np.savez_compressed(
                temporary_path,

                values=np.asarray(
                    values
                ),

                recording_id=str(
                    recording_id
                ),

                chunk_index=np.int64(
                    chunk_index
                ),

                pipeline_hash=str(
                    pipeline_hash
                ),

                embedding_name=str(
                    embedding_name
                ),

                metadata=json.dumps(
                    metadata or {},
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )

            os.replace(
                temporary_path,
                path,
            )

        finally:
            temporary_path.unlink(missing_ok=True)

        return path
        
    def _get_path(
        self,
        recording_id,
        chunk_index,
        pipeline_hash,
        embedding_name,
    ):
        if recording_id is None:
            raise ValueError(
                "recording_id cannot be None"
            )

        if chunk_index is None:
            raise ValueError(
                "chunk_index cannot be None"
            )

        if chunk_index < 0:
            raise ValueError(
                "chunk_index cannot be negative"
            )

        safe_recording_id = self._cache_hash_directory_name(
            recording_id
        )

        safe_embedding_name = self._safe_filename(
            embedding_name
        )

        safe_pipeline_hash = self._cache_hash_directory_name(
            pipeline_hash
        )

        return (
            self.root_directory
            / safe_pipeline_hash
            / safe_embedding_name
            / safe_recording_id
            / f"{chunk_index:08d}.npz"
        )
    
    def list_embeddings(
        self,
        recording_id,
        pipeline_hash,
        embedding_name,
    ):
        """
        Return all cached embeddings for one recording.

        Results are ordered by chunk_index.
        """

        recording_directory = (
            self.root_directory
            / self._cache_hash_directory_name(pipeline_hash)
            / self._safe_filename(embedding_name)
            / self._cache_hash_directory_name(recording_id)
        )

        if not recording_directory.is_dir():
            return []

        results = []

        # Hidden archives are private in-progress writes, not cache entries.
        for path in recording_directory.glob("[!.]*.npz"):

            with np.load(
                path,
                allow_pickle=False,
            ) as saved:

                chunk_index = int(
                    saved["chunk_index"].item()
                )

                stored_recording_id = (
                    saved["recording_id"].item()
                )

                stored_pipeline_hash = (
                    saved["pipeline_hash"].item()
                )

                stored_embedding_name = (
                    saved["embedding_name"].item()
                )

                values = saved["values"]

                metadata = json.loads(
                    saved["metadata"].item()
                )

            #
            # Validate the cache file belongs where we found it.
            #
            if stored_recording_id != recording_id:
                raise ValueError(
                    f"Cached recording_id mismatch at {path}"
                )

            if stored_pipeline_hash != pipeline_hash:
                raise ValueError(
                    f"Cached pipeline_hash mismatch at {path}"
                )

            if stored_embedding_name != embedding_name:
                raise ValueError(
                    f"Cached embedding_name mismatch at {path}"
                )

            expected_path = self._get_path(
                recording_id=recording_id,
                chunk_index=chunk_index,
                pipeline_hash=pipeline_hash,
                embedding_name=embedding_name,
            )

            if path.resolve() != expected_path.resolve():
                raise ValueError(
                    f"Cached embedding is stored at the wrong path: {path}"
                )

            results.append(
                {
                    "recording_id": recording_id,
                    "chunk_index": chunk_index,
                    "values": values,
                    "pipeline_hash": pipeline_hash,
                    "embedding_name": embedding_name,
                    "metadata": metadata,
                }
            )

        results.sort(
            key=lambda item: item["chunk_index"]
        )

        return results
    
    def estimate_embedding_count(self, pipeline_hash, embedding_name):
        """Use the persistent catalogue, falling back to filename counting."""
        try:
            return self.index.count(pipeline_hash, embedding_name)
        except (sqlite3.Error, OSError) as error:
            _LOG.warning("Embedding index unavailable; counting files: %s", error)
            return self._count_embedding_files(pipeline_hash, embedding_name)

    def count_embeddings(self, pipeline_hash, embedding_name):
        try:
            return self.index.count(pipeline_hash, embedding_name)
        except (sqlite3.Error, OSError):
            return sum(1 for _ in self.iter_embedding_refs(pipeline_hash, embedding_name))

    def indexed_embedding_refs(self, pipeline_hash, embedding_name):
        """Enumerate indexed identities, retaining the raw scan as a fallback.

        Never restart after yielding rows: doing so could duplicate examples.
        """
        yielded = False
        try:
            for ref in self.index.iter_refs(pipeline_hash, embedding_name):
                yielded = True
                yield ref
            return
        except (sqlite3.Error, OSError) as error:
            if yielded:
                raise
            _LOG.warning("Embedding index unavailable; scanning archives: %s", error)
        yield from self.iter_embedding_refs(pipeline_hash, embedding_name)

    @contextmanager
    def coverage_index(self):
        """Optional indexed inventory reader; SQL failure must not block prepare."""
        from contextlib import ExitStack
        with ExitStack() as stack:
            try:
                reader = stack.enter_context(self.index.coverage_reader())
            except (sqlite3.Error, OSError):
                reader = None
            def indices(*args):
                try:
                    return reader(*args) if reader is not None else None
                except (sqlite3.Error, OSError):
                    return None
            yield indices

    def _count_embedding_files(self, pipeline_hash, embedding_name):
        """Count cache filenames for progress estimates, without opening NPZs.

        The regular corpus scan still validates identities and contents.
        External cache changes may make this estimate stale.
        """
        directory = (self.root_directory
                     / self._cache_hash_directory_name(pipeline_hash)
                     / self._safe_filename(embedding_name))
        if not directory.is_dir():
            return 0
        # Unsorted directory enumeration: no need to allocate or sort paths.
        # Match the same visible NPZ names as the real corpus iterator.
        count = 0
        with os.scandir(directory) as recordings:
            for recording in recordings:
                if not recording.is_dir():
                    continue
                with os.scandir(recording.path) as entries:
                    count += sum(1 for entry in entries
                                 if not entry.name.startswith('.')
                                 and entry.name.endswith('.npz'))
        return count

    def iter_embedding_refs(
        self,
        pipeline_hash,
        embedding_name,
    ):
        """Yield cached embedding identities without loading vector arrays.

        This is the cheap metadata scan used by disk-backed corpus consumers.
        Each cache file is opened only to read/validate its small identity
        fields; the potentially large ``values`` array remains untouched.
        """

        pipeline_hash = str(pipeline_hash)
        embedding_name = str(embedding_name)

        space_directory = (
            self.root_directory
            / self._cache_hash_directory_name(pipeline_hash)
            / self._safe_filename(embedding_name)
        )

        if not space_directory.is_dir():
            return

        for path in self._iter_space_embedding_paths(
            space_directory
        ):
            yield self._read_embedding_ref(path, pipeline_hash, embedding_name)

    def _read_embedding_ref(self, path, pipeline_hash, embedding_name):
        """Read and validate identity only, shared by raw scans and migration."""
        with np.load(path, allow_pickle=False) as saved:
            recording_id = str(saved["recording_id"].item())
            chunk_index = int(saved["chunk_index"].item())
            stored_pipeline_hash = str(saved["pipeline_hash"].item())
            stored_embedding_name = str(saved["embedding_name"].item())
        if stored_pipeline_hash != pipeline_hash:
            raise ValueError(f"Cached pipeline_hash mismatch at {path}")
        if stored_embedding_name != embedding_name:
            raise ValueError(f"Cached embedding_name mismatch at {path}")
        expected_path = self._get_path(recording_id, chunk_index, pipeline_hash, embedding_name)
        if path.resolve() != expected_path.resolve():
            raise ValueError(f"Cached embedding is stored at the wrong path: {path}")
        return {"recording_id": recording_id, "chunk_index": chunk_index}

    def iter_embeddings(
        self,
        pipeline_hash,
        embedding_name,
        *, recording_ids=None,
    ):
        """Yield every cached embedding in one compatible embedding space.

        Entries are read lazily from disk.  This is the repository boundary
        used by corpus-style consumers such as active learning, which need to
        scan across recordings rather than query one recording at a time.

        The existing per-recording load/list APIs remain unchanged.
        """

        pipeline_hash = str(pipeline_hash)
        embedding_name = str(embedding_name)

        space_directory = (
            self.root_directory
            / self._cache_hash_directory_name(pipeline_hash)
            / self._safe_filename(embedding_name)
        )

        if not space_directory.is_dir():
            return

        for path in self._iter_space_embedding_paths(
            space_directory, recording_ids=recording_ids
        ):
            with np.load(
                path,
                allow_pickle=False,
            ) as saved:
                recording_id = str(
                    saved["recording_id"].item()
                )
                chunk_index = int(
                    saved["chunk_index"].item()
                )
                stored_pipeline_hash = str(
                    saved["pipeline_hash"].item()
                )
                stored_embedding_name = str(
                    saved["embedding_name"].item()
                )
                values = saved["values"]
                metadata = json.loads(
                    saved["metadata"].item()
                )

            if recording_ids is not None and recording_id not in recording_ids:
                continue

            if stored_pipeline_hash != pipeline_hash:
                raise ValueError(
                    f"Cached pipeline_hash mismatch at {path}"
                )

            if stored_embedding_name != embedding_name:
                raise ValueError(
                    f"Cached embedding_name mismatch at {path}"
                )

            expected_path = self._get_path(
                recording_id=recording_id,
                chunk_index=chunk_index,
                pipeline_hash=pipeline_hash,
                embedding_name=embedding_name,
            )

            if path.resolve() != expected_path.resolve():
                raise ValueError(
                    f"Cached embedding is stored at the wrong path: {path}"
                )

            yield {
                "recording_id": recording_id,
                "chunk_index": chunk_index,
                "values": values,
                "pipeline_hash": pipeline_hash,
                "embedding_name": embedding_name,
                "metadata": metadata,
            }

    def has_embedding(
        self,
        recording_id,
        chunk_index,
        pipeline_hash,
        embedding_name,
    ):
        path = self._get_path(
            recording_id=recording_id,
            chunk_index=chunk_index,
            pipeline_hash=pipeline_hash,
            embedding_name=embedding_name,
        )

        return path.is_file()
    
    @classmethod
    def _iter_space_embedding_paths(cls, space_directory, *, recording_ids=None):
        """Yield cache files deterministically without listing the whole corpus.

        Sorting every ``*/*.npz`` path at once creates a potentially enormous
        temporary list before a large corpus scan can even begin.  Sorting the
        recording directories and then each recording's chunk files preserves
        the same deterministic path order while keeping path memory bounded to
        one recording at a time. Hidden temporary archives are excluded.
        """

        allowed = None if recording_ids is None else {cls._cache_hash_directory_name(item) for item in recording_ids}
        recording_directories = sorted(
            path for path in space_directory.iterdir()
            if path.is_dir() and (allowed is None or path.name in allowed)
        )
        for recording_directory in recording_directories:
            yield from sorted(
                recording_directory.glob("[!.]*.npz")
            )

    @staticmethod
    def _cache_hash_directory_name(value):
        """Use 24 hex characters for SHA-256 IDs in cache paths only.

        Keep non-SHA-256 identifiers unchanged for compatibility. The complete
        recording and pipeline IDs remain stored and validated in each NPZ.
        """
        value = str(value)
        if len(value) == 64 and all(
            character in "0123456789abcdefABCDEF" for character in value
        ):
            value = value[:24]
        return EmbeddingCache._safe_filename(value)

    @staticmethod
    def _safe_filename(value):
        allowed = {
            character
            for character in (
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789-_"
            )
        }

        return "".join(
            character if character in allowed else "_"
            for character in value
        )

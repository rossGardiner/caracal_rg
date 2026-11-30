"""Runtime-only incremental work planning for the canonical embedding pipeline.

The SQLite catalogue (when current) or cache filenames are the inventory.
No existing embedding archives are opened
here, and cached waveform ranges are not replayed.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Coverage:
    total: float
    prepared: float
    chunks: int
    recordings: int

    @property
    def complete(self):
        return self.total > 0 and self.prepared >= self.total - 1e-6


def cached_indices(cache, recording_id, pipeline_hash, embedding_name, index_reader=None):
    if index_reader is not None:
        indices = index_reader(recording_id, pipeline_hash, embedding_name)
        if indices is not None:
            return indices
    directory = cache._get_path(recording_id, 0, pipeline_hash, embedding_name).parent
    if not directory.is_dir():
        return set()
    result = set()
    for path in directory.iterdir():
        if path.suffix == '.npz' and path.stem.isascii() and path.stem.isdecimal():
            index = int(path.stem)
            if path.name == f'{index:08d}.npz' and path.is_file():
                result.add(index)
    return result


def canonical_links(pipeline):
    # Deliberately fail closed for edited/reordered pipelines: skipping stages
    # is safe only for this exact, known graph.
    from src.CaracalStreamer import CaracalStreamer
    from src.AudioBufferLoader import AudioBufferLoader
    from src.HighPassFilter import HighPassFilter
    from src.SpeedometerLink import SpeedometerLink
    from src.Resampler import Resampler
    from src.EmbeddingCacheLoader import EmbeddingCacheLoader
    from src.EmbeddingsCreator import EmbeddingsCreator
    from src.EmbeddingCacheSaver import EmbeddingCacheSaver
    expected = (CaracalStreamer, AudioBufferLoader, HighPassFilter, SpeedometerLink,
                Resampler, EmbeddingCacheLoader, EmbeddingsCreator, EmbeddingCacheSaver)
    links = pipeline.links
    if tuple(type(link) for link in links) != expected:
        raise ValueError('Incremental processing requires the canonical embedding pipeline')
    if links[5].cache.root_directory != links[7].cache.root_directory:
        raise ValueError('Incremental processing requires matching cache locations')
    return links


def inventory(pipeline, check=lambda: None, *, links=None, packets=None, indices_by_recording=None):
    source, loader, _, _, _, lookup, creator, _ = (canonical_links(pipeline) if links is None else links)
    if packets is None:
        packets = source.get_audio_packets(progress_callback=lambda _: check())
    total = prepared = 0.0
    chunks = 0
    seen = set()
    # Keep the original syslog-derived denominator, including unavailable audio.
    # Coverage is an estimate, not a claim that cached files are readable.
    grid = loader.chunk_grid
    # The graph is fixed for this inventory. Resolve the hash once, not once
    # for every recording; keep the canonical hash algorithm unchanged.
    pipeline_hash = creator.get_config_hash()
    embedding_name = creator.embedding_name
    with lookup.cache.coverage_index() as index_reader:
        for packet in packets:
            check()
            if packet.recording_id in seen:
                continue
            seen.add(packet.recording_id)
            duration = float(packet.duration)
            total += duration
            indices = cached_indices(lookup.cache, packet.recording_id,
                                     pipeline_hash, embedding_name, index_reader)
            if indices_by_recording is not None:
                indices_by_recording[packet.recording_id] = indices
            count = grid.chunk_count(duration)
            for index in indices:
                if index < count:
                    start, end = grid.chunk_bounds(index, duration)
                    prepared += end - start
                    chunks += 1
    return Coverage(total, min(total, prepared), chunks, len(seen))


class IncrementalWork:
    """Generate only missing chunks, resetting the filter across skipped audio.

    The cache is the resume state. Continuous new chunks retain normal causal
    filtering; a resume or gap starts with a fresh filter, deliberately allowing
    a small boundary transient instead of replaying previously processed audio.
    """
    def __init__(self, pipeline, check):
        self.links = canonical_links(pipeline)
        _, self.loader, self.filter, _, _, self.lookup, self.creator, _ = self.links
        self.check = check
        self.hash = self.creator.get_config_hash()
        self.name = self.creator.embedding_name
        self.cache = self.lookup.cache
        self.lookup.compute_only = True
        self.loader.reader.cache_recording_metadata = True
        self.indices_by_recording = {}
        self.indices = set()
        self.previous_index = None

    def prepare(self, pipeline):
        """Discover packets and cache filenames once for this computation run."""
        packets = self.links[0].get_audio_packets(progress_callback=lambda _: self.check())
        coverage = inventory(pipeline, self.check, links=self.links, packets=packets,
                             indices_by_recording=self.indices_by_recording)
        return packets, coverage

    def begin(self, packet, buffer_samples, requested_samples, first_index):
        self.check()
        if packet.recording_id not in self.indices_by_recording:
            self.indices_by_recording[packet.recording_id] = cached_indices(
                self.cache, packet.recording_id, self.hash, self.name)
        self.indices = self.indices_by_recording[packet.recording_id]
        self.previous_index = None
        count = (requested_samples + buffer_samples - 1) // buffer_samples
        first_missing = next((i for i in range(count)
                              if first_index + i not in self.indices), count)
        if first_missing == count:
            return requested_samples, first_index + count, requested_samples
        last_missing = next(i for i in range(count - 1, -1, -1)
                            if first_index + i not in self.indices)
        return (first_missing * buffer_samples, first_index + first_missing,
                min(requested_samples, (last_missing + 1) * buffer_samples))

    def is_cached(self, chunk_index):
        return chunk_index in self.indices

    def process(self, buffer):
        # Never carry filter state over a discontinuity in the input waveform.
        if self.previous_index is None or buffer.chunk_index != self.previous_index + 1:
            self.filter.filter_state = None
        self.loader.callback.next_audio(buffer)
        self.indices.add(buffer.chunk_index)
        self.previous_index = buffer.chunk_index

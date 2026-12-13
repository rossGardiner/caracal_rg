"""Runtime-only incremental work planning for the canonical embedding pipeline.

Coverage is queried from the authoritative embedding database.
Cached waveform ranges are not replayed.
"""
from dataclasses import dataclass
from time import perf_counter, sleep

from src.PreparationProgress import PreparationReporter
from src.EmbeddingCorpus import EmbeddingRef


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
        return index_reader(recording_id, pipeline_hash, embedding_name)
    with cache.coverage_index() as reader:
        return reader(recording_id, pipeline_hash, embedding_name)


def canonical_links(pipeline):
    # Deliberately fail closed for edited/reordered pipelines: skipping stages
    # is safe only for this exact, known graph.
    from src.GenericAudioSource import GenericAudioSource
    from src.AudioBufferLoader import AudioBufferLoader
    from src.HighPassFilter import HighPassFilter
    from src.SpeedometerLink import SpeedometerLink
    from src.Resampler import Resampler
    from src.EmbeddingCacheLoader import EmbeddingCacheLoader
    from src.EmbeddingsCreator import EmbeddingsCreator
    from src.EmbeddingCacheSaver import EmbeddingCacheSaver
    expected = (AudioBufferLoader, HighPassFilter, SpeedometerLink,
                Resampler, EmbeddingCacheLoader, EmbeddingsCreator, EmbeddingCacheSaver)
    links = pipeline.links
    # Import the specialised source only for CARACAL projects.
    if not links:
        raise ValueError('Empty embedding pipeline')
    source_type = GenericAudioSource
    if type(links[0]) is not GenericAudioSource:
        from src.CaracalStreamer import CaracalStreamer
        source_type = CaracalStreamer
    if type(links[0]) is not source_type or tuple(type(link) for link in links[1:]) != expected:
        raise ValueError('Incremental processing requires the canonical embedding pipeline')
    if links[5].cache.path != links[7].cache.path:
        raise ValueError('Incremental processing requires matching cache locations')
    return links


def discover_packets(source, check, reporter, *, refresh=False):
    reporter.update('Checking recording inventory')

    def progress(counts):
        check()
        reporter.update('Checking recording inventory', *counts)
        sleep(0)  # Yield between syslogs, including Python-heavy parsers.

    return source.get_audio_packets(progress_callback=progress, refresh=refresh)


def identify_and_bind(packets, source, stores_and_signatures, *, check=lambda: None,
                      refresh=False, reporter=None):
    """Identify a source inventory and bind its event references to each store."""
    from src.AudioContentIdentity import identify_recordings
    reporter = reporter or PreparationReporter()
    packets = identify_recordings(
        packets, check=check, refresh=refresh,
        catalogue_path=getattr(getattr(source, '_inventory_cache', None), 'path', None),
        progress=lambda done, total: reporter.update(
            'Checking audio fingerprints (file references)', done, total))
    from src.ProcessingIdentity import identity
    bound, registered = set(), set()
    for store, signature in stores_and_signatures:
        if id(store) not in bound:
            store.bind_recordings(packets)
            bound.add(id(store))
        key = (id(store), identity(signature))
        if key not in registered:
            store.register_pipeline(signature)
            registered.add(key)
    return packets


def inventory(pipeline, check=lambda: None, *, links=None, packets=None, indices_by_recording=None, refresh=False,
              reporter=None):
    reporter = reporter or PreparationReporter()
    links = canonical_links(pipeline) if links is None else links
    source, loader, _, _, _, lookup, creator, saver = links
    if packets is None:
        packets = discover_packets(source, check, reporter, refresh=refresh)
    stores = [(link.cache, creator.processing_signature) for link in (lookup, saver)]
    packets = identify_and_bind(packets, source, stores, check=check,
                                refresh=refresh, reporter=reporter)
    reporter.update('Checking embedding coverage')
    coverage_started = perf_counter()
    total = prepared = 0.0
    chunks = 0
    seen = set()
    # Keep the original syslog-derived denominator, including unavailable audio.
    # Coverage is an estimate, not a claim that cached files are readable.
    grid = loader.chunk_grid
    # The graph is fixed for this inventory. Resolve the hash once, not once
    # for every recording.
    pipeline_hash = creator.get_config_hash()
    embedding_name = creator.embedding_name
    by_content = {}
    total_packets = len(packets)
    reporter.update('Checking embedding coverage (recordings)', 0, total_packets)
    # Preparation needs exact missing indices; the display only needs counts.
    need_indices = indices_by_recording is not None
    reader = lookup.cache.coverage_index if need_indices else lookup.cache.coverage_counts
    with reader() as read_coverage:
        for number, packet in enumerate(packets, 1):
            check()
            if packet.recording_id in seen:
                reporter.update('Checking embedding coverage (recordings)', number, total_packets)
                continue
            seen.add(packet.recording_id)
            duration = float(packet.duration)
            total += duration
            content = packet.audio_content_id
            count = grid.chunk_count(duration)
            if content is not None and content in by_content:
                result = by_content[content]
            else:
                result = (read_coverage(packet.recording_id, pipeline_hash, embedding_name)
                          if need_indices else
                          read_coverage(packet.recording_id, pipeline_hash, embedding_name, count))
                if content is not None:
                    by_content[content] = result
            if need_indices:
                indices_by_recording[packet.recording_id] = result
                for index in result:
                    if index < count:
                        start, end = grid.chunk_bounds(index, duration)
                        prepared += end - start
                        chunks += 1
            else:
                found, final_present = result
                chunks += found
                # All but the final chunk are full-length. Use the same grid
                # clipping as the explicit index path for a partial final chunk.
                prepared += (found - int(final_present)) * grid.chunk_duration_s
                if final_present:
                    start, end = grid.chunk_bounds(count - 1, duration)
                    prepared += end - start
            reporter.update('Checking embedding coverage (recordings)', number, total_packets)
    print(f"Embedding coverage lookup: {perf_counter() - coverage_started:.3f}s "
          f"({len(seen)} recordings, {chunks:,} cached chunks)", flush=True)
    return Coverage(total, min(total, prepared), chunks, len(seen))


class IncrementalWork:
    """Generate only missing independently processed chunks."""
    def __init__(self, pipeline, check, selection_factory=None):
        self.selection_factory = selection_factory
        self.selection = None
        self.links = canonical_links(pipeline)
        pipeline.enable_preparation_timings()
        _, self.loader, self.filter, _, _, self.lookup, self.creator, _ = self.links
        self.check = check
        self.hash = self.creator.get_config_hash()
        self.name = self.creator.embedding_name
        self.cache = self.lookup.cache
        self.lookup.compute_only = True
        self.loader.reader.cache_recording_metadata = True
        self.indices_by_recording = {}
        self.indices = set()

    def prepare(self, pipeline, reporter=None):
        """Discover and identify recordings once for this computation run."""
        reporter = reporter or PreparationReporter()
        packets = discover_packets(self.links[0], self.check, reporter)
        coverage = inventory(pipeline, self.check, links=self.links, packets=packets,
                             indices_by_recording=self.indices_by_recording, reporter=reporter)
        available = [p for p in packets if p.audio_content_id is not None]
        if self.selection_factory is not None:
            # Resolve aliases and validate the fixed grid against this run's inventory.
            from src.RecordingContext import RecordingContext
            context = RecordingContext.from_pipeline(self.loader, self.creator, packets)
            self.selection = self.selection_factory(context)
            available = [p for p in available if self.selection.includes_recording(p.recording_id)]
        return available, coverage

    def begin(self, packet, buffer_samples, requested_samples, first_index):
        self.check()
        self.links[-1].flush()
        if packet.recording_id not in self.indices_by_recording:
            self.indices_by_recording[packet.recording_id] = cached_indices(
                self.cache, packet.recording_id, self.hash, self.name)
        self.recording_id = packet.recording_id
        self.indices = self.indices_by_recording[packet.recording_id]
        count = (requested_samples + buffer_samples - 1) // buffer_samples
        first_missing = next((i for i in range(count)
                              if self._required(first_index + i, i)), count)
        if first_missing == count:
            return requested_samples, first_index + count, requested_samples
        last_missing = next(i for i in range(count - 1, -1, -1)
                            if self._required(first_index + i, i))
        return (first_missing * buffer_samples, first_index + first_missing,
                min(requested_samples, (last_missing + 1) * buffer_samples))

    def _required(self, index, offset):
        if offset % 1024 == 0:
            self.check()
        return not self.should_skip(index)

    def should_skip(self, chunk_index):
        return chunk_index in self.indices or (
            self.selection is not None and
            EmbeddingRef(self.recording_id, chunk_index) not in self.selection)

    def process(self, buffer):
        self.loader.callback.next_audio(buffer)
        self.indices.add(buffer.chunk_index)

"""Small, portable reference-audio training sets, separate from the corpus."""
import base64
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from src.EmbeddingCorpus import EmbeddingSpaceKey

# Bound JSON payloads well below the 64 MiB project manifest limit.
MAX_CLASSIFIER_BYTES = 4 * 1024 * 1024
MAX_PROJECT_BYTES = 24 * 1024 * 1024


class ImportProblem(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class ImportedPositiveExamples:
    filename: str
    digest: str
    space: EmbeddingSpaceKey
    count: int
    dimension: int
    data: str

    def __post_init__(self):
        if not isinstance(self.space, EmbeddingSpaceKey):
            raise ValueError('Invalid imported embedding space')
        if not self.filename or len(self.digest) != 64 or any(c not in '0123456789abcdef' for c in self.digest):
            raise ValueError('Invalid imported audio identity')
        if self.count <= 0 or self.dimension <= 0 or len(self.data) > MAX_CLASSIFIER_BYTES:
            raise ValueError('Invalid imported embedding size')
        self.vectors()  # Validate shape, encoding and finite values at load time.

    def vectors(self):
        raw = base64.b64decode(self.data, validate=True)
        if len(raw) != self.count * self.dimension * 4:
            raise ValueError('Invalid imported embedding shape')
        matrix = np.frombuffer(raw, dtype='<f4').reshape(self.count, self.dimension)
        if not np.isfinite(matrix).all():
            raise ValueError('Non-finite imported embeddings')
        return matrix

    @classmethod
    def from_vectors(cls, filename, digest, space, vectors):
        matrix = np.asarray(vectors, dtype='<f4')
        if matrix.ndim != 2 or not matrix.size:
            raise ValueError('No imported embeddings')
        if 4 * ((matrix.nbytes + 2) // 3) > MAX_CLASSIFIER_BYTES:
            raise ImportProblem('size')
        return cls(filename, digest, space, *matrix.shape,
                   base64.b64encode(matrix.tobytes()).decode('ascii'))

    def to_dict(self):
        return dict(filename=self.filename, digest=self.digest,
                    space=dict(pipeline_hash=self.space.pipeline_hash, embedding_name=self.space.embedding_name),
                    count=self.count, dimension=self.dimension, data=self.data)

    @classmethod
    def from_dict(cls, value):
        return cls(str(value['filename']), str(value['digest']), EmbeddingSpaceKey(**value['space']),
                   int(value['count']), int(value['dimension']), str(value['data']))


def import_audio(factory, definition, bound_space, paths, existing, budget, cancelled):
    """Build the original graph for identity only, then reuse its signal stages.

    No cache lookup/save stages are present in the import graph. No survey
    waveforms or cached vectors are read. Results are returned together or
    discarded on failure.
    """
    from src.EmbeddingsCreator import EmbeddingsCreator
    from src.GenericAudioSource import GenericAudioSource
    from src.PipelineDefinition import PipelineDefinition
    from src.PipelineLink import PipelineLink

    def check_cancel():
        if cancelled():
            raise ImportProblem('cancel')

    check_cancel()
    if definition is None:
        raise ImportProblem('pipeline')
    kinds = [s.stage_type for s in definition.stages]
    transparent = {'speedometer', 'embedding_cache_loader', 'embedding_cache_saver'}
    signal = [k for k in kinds if k not in transparent]
    # Deliberately reject graphs with unknown signal transformations or ambiguous ordering.
    if (not signal or signal[0] not in {'caracal_streamer', 'generic_audio_source'}
            or signal[1:] not in [
                ['audio_buffer_loader', 'resampler', 'embeddings_creator'],
                ['audio_buffer_loader', 'high_pass_filter', 'resampler', 'embeddings_creator']]
            or kinds.count('embedding_cache_loader') != 1
            or kinds.count('embedding_cache_saver') != 1
            or not (kinds.index('embedding_cache_loader') < kinds.index('embeddings_creator') < kinds.index('embedding_cache_saver'))):
        raise ImportProblem('compatibility')
    canonical = factory.build(definition, metadata_only=True)
    creator = canonical.get_link(EmbeddingsCreator)
    space = EmbeddingSpaceKey(creator.get_config_hash(), creator.embedding_name)
    if canonical.get_config_hash() != space.pipeline_hash or (bound_space is not None and bound_space != space):
        raise ImportProblem('compatibility')
    if any(item.space != space for item in existing):
        raise ImportProblem('compatibility')

    class Collector(PipelineLink):
        def configuration_parameters(self):
            return {}

        def __init__(self, available):
            super().__init__()
            self.rows = []
            self.bytes = 0
            self.available = available

        def next_audio(self, audio):
            check_cancel()
            row = np.asarray(audio.embeddings[space.embedding_name]['values'], dtype='<f4').reshape(-1)
            if not row.size or not np.isfinite(row).all():
                raise ValueError('Invalid embedding vector')
            self.bytes += row.nbytes
            if 4 * ((self.bytes + 2) // 3) > self.available:
                raise ImportProblem('size')
            self.rows.append(row.copy())

    class CancelCheck(PipelineLink):
        INCLUDE_IN_PIPELINE_CONFIG = False

        def configuration_parameters(self):
            return {}

        def next_audio(self, audio):
            check_cancel()
            self.callback.next_audio(audio)

    seen = {item.digest for item in existing}
    results = []
    graph = None
    for filename in paths:
        check_cancel()
        path = Path(filename)
        hasher = sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                check_cancel()
                hasher.update(block)
        digest = hasher.hexdigest()
        if digest in seen:
            raise ImportProblem('duplicate')
        source = GenericAudioSource(str(path))
        packets = source.get_audio_packets()
        if graph is None:
            stage = factory.get_stage_type('generic_audio_source').default_stage()
            stage.parameters['path'] = str(path)
            stages = (stage,) + tuple(s for s in definition.copy().stages[1:] if s.stage_type not in transparent)
            graph = factory.build(PipelineDefinition(definition.name, '', stages))
            # Guard before inference, without changing the existing graph's hash.
            links = list(graph.links)
            from src.Pipeline import Pipeline
            graph = Pipeline(links[:-1] + [CancelCheck(), links[-1]])
        collector = Collector(budget)
        graph.tail.register_callback(collector)
        # Feed independent packets through the same loader and model session.
        for packet in packets:
            check_cancel()
            graph.next_audio(packet)
        check_cancel()
        item = ImportedPositiveExamples.from_vectors(path.name, digest, space, collector.rows)
        if ((existing and item.dimension != existing[0].dimension)
                or (results and item.dimension != results[0].dimension)):
            raise ImportProblem('compatibility')
        budget -= len(item.data)
        results.append(item)
        seen.add(digest)
    return tuple(results)

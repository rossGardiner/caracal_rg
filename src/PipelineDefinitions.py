"""Shared pipeline definitions used by the application and precompute entry points."""

from src.PipelineDefinition import PipelineDefinition, StageDefinition
from src.PipelineFactory import PipelineFactory


DEFAULT_DATA_ROOT = "/media/rossg/PortableSSD/BVC Sample Audio"
DEFAULT_MODEL_PATH = "assets/perch_v2.onnx"
DEFAULT_CACHE_DIRECTORY = "cache/embeddings"
DEFAULT_CHUNK_DURATION_S = 5.0


def _embedding_pipeline_definition(
    data_root=DEFAULT_DATA_ROOT,
    model_path=DEFAULT_MODEL_PATH,
    cache_directory=DEFAULT_CACHE_DIRECTORY,
    chunk_duration_s=DEFAULT_CHUNK_DURATION_S,
):
    return PipelineDefinition(
        name="Default embedding pipeline",
        description=(
            "Canonical CARACAL audio-to-Perch embedding pipeline. "
            "Embeddings are identified by processing configuration and audio content."
        ),
        stages=(
            StageDefinition(
                stage_type="caracal_streamer",
                label="CARACAL audio source",
                parameters={
                    "rootpath": data_root,
                },
            ),
            StageDefinition(
                stage_type="audio_buffer_loader",
                label="Canonical chunk loader",
                parameters={
                    "chunk_duration_s": chunk_duration_s,
                    "is_caracal": True,
                },
            ),
            StageDefinition(
                stage_type="high_pass_filter",
                label="High-pass filter",
                parameters={
                    "cutoff_hz": 60.0,
                    "order": 4,
                },
            ),
            StageDefinition(
                stage_type="speedometer",
                label="Speedometer",
                parameters={
                    "report_interval_s": 1.0,
                },
            ),
            StageDefinition(
                stage_type="resampler",
                label="Resampler",
                parameters={
                    "target_sample_rate": 32000,
                },
            ),
            StageDefinition(
                stage_type="embedding_cache_loader",
                label="Embedding cache lookup",
                parameters={
                    "cache_directory": cache_directory,
                },
            ),
            StageDefinition(
                stage_type="embeddings_creator",
                label="Perch v2 embeddings",
                parameters={
                    "model_path": model_path,
                    "use_cuda": True,
                    "embedding_name": "perch_v2",
                },
            ),
            StageDefinition(
                stage_type="embedding_cache_saver",
                label="Embedding cache save",
                parameters={
                    "cache_directory": cache_directory,
                },
            ),
        ),
    )


DEFAULT_EMBEDDING_PIPELINE = _embedding_pipeline_definition()


def canonical_stage_sequence(definition):
    expected = tuple(stage.stage_type for stage in DEFAULT_EMBEDDING_PIPELINE.stages)
    kinds = tuple(stage.stage_type for stage in definition.stages)
    return kinds[0] in {'caracal_streamer', 'generic_audio_source'} and kinds[1:] == expected[1:]


def with_recording_source(definition, path, source_kind, *, recursive=False):
    """Preserve processing settings; change only the source and matching decoder."""
    if not canonical_stage_sequence(definition):
        raise ValueError("Project preparation requires the canonical embedding stage sequence")
    replacement = definition.copy()
    stages = list(replacement.stages)
    if source_kind == 'caracal_streamer':
        stages[0] = StageDefinition(source_kind, 'CARACAL audio source', {'rootpath': path})
    elif source_kind == 'generic_audio_source':
        stages[0] = StageDefinition(source_kind, 'Generic audio source',
                                    {'path': path, 'recursive': recursive})
    else:
        raise ValueError('Unsupported recording source')
    if source_kind == 'generic_audio_source' or definition.stages[0].stage_type != source_kind:
        stages[1].parameters['is_caracal'] = source_kind == 'caracal_streamer'
    replacement.stages = tuple(stages)
    return replacement


def project_pipeline_from_template(template, current):
    """Copy processing settings without changing the selected recording source."""
    source = current.stages[0]
    path = source.parameters.get('rootpath' if source.stage_type == 'caracal_streamer' else 'path')
    if not path:
        raise ValueError("The project recording source is missing")
    return with_recording_source(template.copy(name=current.name), path, source.stage_type,
                                 recursive=source.parameters.get('recursive', False))


def build_embedding_pipeline(
    data_root=DEFAULT_DATA_ROOT,
    model_path=DEFAULT_MODEL_PATH,
    cache_directory=DEFAULT_CACHE_DIRECTORY,
    chunk_duration_s=DEFAULT_CHUNK_DURATION_S,
):
    """Build the canonical runtime pipeline from its editable definition.

    This compatibility helper preserves the old public construction function,
    but runtime links are now created solely by ``PipelineFactory`` from stage
    data rather than by a second hand-written callback graph.
    """

    definition = _embedding_pipeline_definition(
        data_root=data_root,
        model_path=model_path,
        cache_directory=cache_directory,
        chunk_duration_s=chunk_duration_s,
    )

    return PipelineFactory().build(definition)


def get_pipeline_definitions() -> tuple[PipelineDefinition, ...]:
    """Return the pipelines currently offered by the application."""

    return (
        DEFAULT_EMBEDDING_PIPELINE,
    )

"""Opt-in real ONNX imports with a fake session boundary, not model inference."""

import threading
import hashlib
from unittest.mock import Mock

import onnxruntime as ort
import pytest

from src.EmbeddingStore import EmbeddingStore
from src.EmbeddingCacheLoader import EmbeddingCacheLoader
from src.EmbeddingCacheSaver import EmbeddingCacheSaver
from src.EmbeddingsCreator import EmbeddingsCreator, _EmbeddingRuntime
from src.HighPassFilter import HighPassFilter
from src.Pipeline import Pipeline
from src.PipelineDefinition import PipelineDefinition, StageDefinition
from src.PipelineFactory import PipelineFactory, StageType
from src.PipelineLink import PipelineLink
from src.Resampler import Resampler
from src.SpeedometerLink import SpeedometerLink


@pytest.fixture
def runtime(monkeypatch):
    # Real application classes and the real ONNX package are imported above.
    # Guard against accidental model construction; no external model is needed.
    session_constructor = Mock(side_effect=AssertionError("Must not load a model session"))
    monkeypatch.setattr(ort, "InferenceSession", session_constructor)
    result = _EmbeddingRuntime(
        session=Mock(spec=["run"]), input_name="audio", input_shape=[1, 32],
        input_type="tensor(float)", inference_lock=threading.Lock(),
        model_digest=hashlib.sha256(b"fixture model").hexdigest(),
    )
    yield result
    session_constructor.assert_not_called()


def test_real_cache_and_telemetry_links_preserve_processing_hashes(tmp_path, runtime, monkeypatch):
    path = tmp_path / "fixture.onnx"
    path.write_bytes(b"fixture model")
    monkeypatch.setattr(EmbeddingsCreator, "_create_runtime", staticmethod(Mock(return_value=runtime)))
    stages = (
        StageDefinition("audio_buffer_loader", "Load", {"is_caracal": False}),
        StageDefinition("high_pass_filter", "Filter"),
        StageDefinition("resampler", "Resample"),
        StageDefinition("embeddings_creator", "Model", {"model_path": str(path), "use_cuda": False}),
    )
    factory = PipelineFactory()
    baseline = factory.build(PipelineDefinition("Baseline", "", stages))
    observed = factory.build(PipelineDefinition("Observed", "", (
        *stages[:2], StageDefinition("speedometer", "Speed"), stages[2],
        StageDefinition("embedding_cache_loader", "Lookup", {"cache_directory": str(tmp_path / "db")}),
        stages[3], StageDefinition("embedding_cache_saver", "Save", {"cache_directory": str(tmp_path / "db")}),
    )))
    assert observed.get_config_hash() == baseline.get_config_hash()
    assert observed.get_link(EmbeddingsCreator).get_config_hash() == baseline.get_config_hash()
    assert observed.get_link(EmbeddingCacheLoader).cache is observed.get_link(EmbeddingCacheSaver).cache


def test_builtin_factory_wires_shared_creator_and_cache_without_loading_models(
    tmp_path, monkeypatch, runtime
):
    create_runtime = Mock(return_value=runtime)
    monkeypatch.setattr(EmbeddingsCreator, "_create_runtime", staticmethod(create_runtime))
    factory = PipelineFactory()
    cache_root = str(tmp_path / "cache")
    model_path = tmp_path / "fixture.onnx"
    model_path.write_bytes(b"fixture model")
    candidate = PipelineDefinition("Built-in links", "", (
        StageDefinition("audio_buffer_loader", "Load", {"is_caracal": False}),
        StageDefinition("high_pass_filter", "Filter"),
        StageDefinition("resampler", "Resample"),
        StageDefinition("embedding_cache_loader", "Cache lookup", {"cache_directory": cache_root}),
        StageDefinition("embeddings_creator", "Model", {
            "model_path": str(model_path), "use_cuda": False, "embedding_name": "fixture-model"
        }),
        StageDefinition("embedding_cache_saver", "Cache save", {"cache_directory": cache_root}),
    ))

    first, second = factory.build(candidate), factory.build(candidate)

    assert create_runtime.call_count == 2
    create_runtime.assert_called_with(model_path=str(model_path), use_cuda=False)
    for pipeline in [first, second]:
        loader = pipeline.get_link(EmbeddingCacheLoader)
        saver = pipeline.get_link(EmbeddingCacheSaver)
        creator = pipeline.get_link(EmbeddingsCreator)
        assert loader.embeddings_creator is saver.embeddings_creator is creator
        assert loader.cache is saver.cache
        assert creator.embedding_name == "fixture-model"
        assert creator.get_config_hash() == pipeline.get_config_hash()
    assert first.get_link(EmbeddingsCreator) is not second.get_link(EmbeddingsCreator)
    assert first.get_link(EmbeddingCacheLoader).cache is not second.get_link(EmbeddingCacheLoader).cache
    assert first.get_config_hash() == second.get_config_hash()


@pytest.mark.parametrize("cache_stage", ["embedding_cache_loader", "embedding_cache_saver"])
@pytest.mark.parametrize("creator_count", [0, 2])
def test_builtin_cache_dependencies_must_be_present_and_unambiguous(
    cache_stage, creator_count, runtime, tmp_path
):
    factory = PipelineFactory()
    model_path = tmp_path / "fixture.onnx"
    model_path.write_bytes(b"fixture model")
    creator = StageDefinition("embeddings_creator", "Model", {"model_path": str(model_path)})
    stages = (factory.get_stage_type("audio_buffer_loader").default_stage(),
              factory.get_stage_type(cache_stage).default_stage()) + (creator,) * creator_count
    with pytest.raises(ValueError, match="requires|ambiguous|Expected one embedding model"):
        factory.build(PipelineDefinition("Invalid", "", stages), metadata_only=True)


class NonEmbeddingLink(PipelineLink):
    def configuration_parameters(self):
        return {}


@pytest.mark.parametrize("cache_stage", ["embedding_cache_loader", "embedding_cache_saver"])
def test_builtin_cache_builder_rejects_a_wrong_creator_type(cache_stage, runtime, tmp_path):
    builtin = PipelineFactory()
    cache_type = builtin.get_stage_type(cache_stage)
    creator_type = builtin.get_stage_type("embeddings_creator")
    loader_type = builtin.get_stage_type("audio_buffer_loader")
    wrong_creator = StageType(
        "embeddings_creator", "Wrong creator", creator_type.parameters,
        lambda parameters, context: NonEmbeddingLink()
    )
    factory = PipelineFactory((loader_type, cache_type, wrong_creator))
    model_path = tmp_path / "fixture.onnx"
    model_path.write_bytes(b"fixture model")
    with pytest.raises(TypeError, match="must build an EmbeddingsCreator"):
        factory.build(PipelineDefinition("Invalid", "", (
            loader_type.default_stage(), cache_type.default_stage(),
            StageDefinition("embeddings_creator", "Model", {"model_path": str(model_path)}),
        )), metadata_only=True)

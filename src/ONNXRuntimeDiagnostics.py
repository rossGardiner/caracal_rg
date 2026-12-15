"""Check the embedding model with a silent chunk, without reading recordings."""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from src.PipelineDefinitions import DEFAULT_EMBEDDING_PIPELINE
from src.PipelineFactory import PipelineFactory


@dataclass(frozen=True)
class EmbeddingCheck:
    model_path: str
    use_cuda: bool
    sample_rate: int
    samples: int

    @classmethod
    def from_pipeline(cls, definition=DEFAULT_EMBEDDING_PIPELINE, model_path=None):
        factory = PipelineFactory()
        stages = {
            stage.stage_type: factory.get_stage_type(stage.stage_type).validated_parameters(stage)
            for stage in definition.stages
            if stage.stage_type in ("embeddings_creator", "resampler", "audio_buffer_loader")
        }
        model = stages["embeddings_creator"]
        rate = int(stages["resampler"]["target_sample_rate"])
        duration = stages["audio_buffer_loader"]["chunk_duration_s"]
        return cls(model["model_path"] if model_path is None else model_path,
                   model["use_cuda"], rate, round(rate * duration))


def _executed_provider(events):
    """A registered CUDA provider can still leave every operation on CPU."""
    providers = set()
    for event in events:
        if event.get("cat") != "Node":
            continue
        args = event.get("args", {})
        if not args.get("op_name", "").startswith("Memcpy"):
            providers.add(args.get("provider"))
    if "CUDAExecutionProvider" in providers:
        return "Embeddings tested on NVIDIA GPU (CUDA)."
    if "CPUExecutionProvider" in providers:
        return "Embeddings tested on CPU."
    raise RuntimeError("No execution provider recorded for the embedding")


def _run_check(config, directory):
    import numpy as np
    from src.AudioBuffer import AudioBuffer
    from src.AudioPacket import AudioPacket
    from src.EmbeddingsCreator import EmbeddingsCreator

    creator = EmbeddingsCreator.profiled(
        config.model_path, config.use_cuda, Path(directory) / "embedding")
    try:
        audio = AudioBuffer(packet=AudioPacket(), waveform=np.zeros(config.samples, dtype=np.float32),
                            sample_rate=config.sample_rate, start_offset_s=0,
                            valid_samples=config.samples)
        creator.next_audio(audio)
    finally:
        profile = creator.session.end_profiling()

    # ONNX Runtime can silently retry on CPU after a CUDA failure.
    providers = creator.session.get_providers()
    if providers == ["CPUExecutionProvider"]:
        return "Embeddings tested on CPU."
    if not profile or not Path(profile).is_file():
        raise RuntimeError("Missing ONNX execution profile")
    with open(profile, encoding="utf-8") as stream:
        return _executed_provider(json.load(stream))


def check_onnx_runtime(config):
    try:
        with TemporaryDirectory() as directory:
            return _run_check(config, directory)
    except FileNotFoundError:
        return "Couldn’t verify embeddings. Check the model file."
    except Exception:
        logging.getLogger(__name__).exception("Embedding runtime check failed")
        return "Couldn’t verify embeddings. See the application log."

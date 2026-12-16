"""Exercise the real embedding link with a simulated ONNX session."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.ONNXRuntimeDiagnostics import EmbeddingCheck, check_onnx_runtime

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"


@pytest.mark.parametrize("advertised,enabled,active,executed,expected", [
    ([CPU], True, [CPU], CPU, "CPU"),
    (["CoreMLExecutionProvider", CPU], True, [CPU], CPU, "CPU"),
    ([CUDA, CPU], False, [CPU], CPU, "CPU"),
    ([CUDA, CPU], True, [CPU], CPU, "CPU"),
    ([CUDA, CPU], True, [CUDA, CPU], CPU, "CPU"),
    ([CUDA, CPU], True, [CUDA, CPU], CUDA, "NVIDIA GPU (CUDA)"),
    ([CUDA, CPU], True, [CUDA, CPU], None, None),
    ([CUDA, CPU], True, [CUDA, CPU], "failure", None),
])
def test_embedding_execution(monkeypatch, tmp_path, advertised, enabled, active, executed, expected):
    ort = pytest.importorskip("onnxruntime")
    path = tmp_path / "test.onnx"
    path.write_bytes(b"model")
    calls = []

    class Session:
        def __init__(self, model, providers, sess_options):
            calls.append((model, providers))
            self.profile = Path(sess_options.profile_file_prefix + ".json")

        def get_inputs(self):
            return [SimpleNamespace(name="audio", shape=[1, 32], type="tensor(float)")]

        def get_providers(self):
            return active

        def run(self, outputs, inputs):
            calls.append(inputs["audio"].shape)
            if executed == "failure":
                raise RuntimeError("inference failed")
            return [[1.0]]

        def end_profiling(self):
            self.profile.write_text(json.dumps([
                {"cat": "Node", "args": {"op_name": "MemcpyFromHost", "provider": CUDA}},
                {"cat": "Node", "args": {"op_name": "MatMul", "provider": executed}},
            ]), encoding="utf-8")
            calls.append(self.profile)
            return str(self.profile)

    monkeypatch.setattr(ort, "get_available_providers", lambda: advertised)
    monkeypatch.setattr(ort, "InferenceSession", Session)
    result = check_onnx_runtime(EmbeddingCheck(str(path), enabled, 32, 32))
    assert calls[0] == (b"model", [CUDA, CPU] if enabled and CUDA in advertised else [CPU])
    assert calls[1] == (1, 32)
    assert not calls[2].exists()
    if expected:
        assert result == f"Embeddings tested on {expected}."
    else:
        assert "Couldn’t verify" in result


def test_missing_model_is_not_cpu_fallback(tmp_path):
    pytest.importorskip("onnxruntime")
    config = EmbeddingCheck.from_pipeline(model_path=str(tmp_path / "missing.onnx"))
    assert "Check the model file" in check_onnx_runtime(config)


def test_project_parameters_override_defaults():
    from src.PipelineDefinitions import DEFAULT_EMBEDDING_PIPELINE

    definition = DEFAULT_EMBEDDING_PIPELINE.copy()
    stages = {stage.stage_type: stage.parameters for stage in definition.stages}
    stages["embeddings_creator"]["use_cuda"] = False
    stages["resampler"]["target_sample_rate"] = 16000
    stages["audio_buffer_loader"]["chunk_duration_s"] = 2.0
    assert EmbeddingCheck.from_pipeline(definition, "local.onnx") == (
        EmbeddingCheck("local.onnx", False, 16000, 32000))

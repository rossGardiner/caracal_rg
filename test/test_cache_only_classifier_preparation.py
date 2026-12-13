"""Verify cache-only preparation without requiring a GUI or ONNX installation."""
import ast
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.ActiveLearner import ActiveLearner, ActiveLearningStage
from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
from src.CanonicalChunkGrid import CanonicalChunkGrid
from src.EmbeddingStore import EmbeddingStore
from embedding_fixtures import packet
from src.ProcessingIdentity import signature_key
from src.ModelLibrary import compatible, training_compatible
from src.EmbeddingCorpus import EmbeddingSpaceKey, EmbeddingRef
from src.CachedEmbeddingSource import open_embedding_corpus
from src.EmbeddingWorkPlanner import inventory
from src.PipelineDefinition import PipelineDefinition, StageDefinition
from src.PipelineFactory import PipelineFactory


SRC = Path(__file__).resolve().parents[1] / 'src'


@pytest.fixture
def preparation(monkeypatch):
    # Import real pipeline links, with only the native ONNX boundary stubbed.
    ort = ModuleType('onnxruntime')
    ort.__spec__ = importlib.util.spec_from_loader('onnxruntime', loader=None)
    ort.preload_dlls = Mock()
    ort.InferenceSession = Mock(side_effect=AssertionError('Unexpected ONNX session'))
    monkeypatch.setitem(sys.modules, 'onnxruntime', ort)
    classes = {}
    for name in ('EmbeddingsCreator', 'EmbeddingCacheLoader', 'EmbeddingCacheSaver'):
        spec = importlib.util.spec_from_file_location('src.' + name, SRC / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        classes[name] = getattr(module, name)
    creator = classes['EmbeddingsCreator']
    runtime = SimpleNamespace(session=object(), input_name='audio', input_shape=[1, 32], input_type='float')
    build_runtime = Mock(return_value=runtime)
    monkeypatch.setattr(creator, '_create_runtime', staticmethod(build_runtime))
    # Extract the actual controller method and result type; Qt is not needed
    # by either, and this avoids mocking the entire controller/view graph.
    tree = ast.parse((SRC / 'ActiveLearningController.py').read_text(encoding="utf-8"))
    result = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == '_PreparedContext')
    controller = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'ActiveLearningController')
    methods = [node for node in controller.body if isinstance(node, ast.FunctionDef) and node.name in ('_prepare_definition', '_resolve_classifier_corpus', 'scan_corpus_job')]
    namespace = {**globals(), **classes, '__name__': __name__}
    exec(compile(ast.Module(body=[result, *methods], type_ignores=[]), str(SRC / 'ActiveLearningController.py'), 'exec'), namespace)
    return namespace, build_runtime, creator


@pytest.mark.parametrize('restore', [False, True])
def test_classifier_preparation_reuses_existing_hash_without_runtime(tmp_path, preparation, restore, capsys):
    methods, build_runtime, creator = preparation
    factory = PipelineFactory()
    model_path = tmp_path / 'fixture.onnx'
    model_path.write_bytes(b'fixture')
    definition = PipelineDefinition('Test', '', (
        StageDefinition('audio_buffer_loader', 'Audio'),
        StageDefinition('high_pass_filter', 'Filter'),
        StageDefinition('embedding_cache_loader', 'Lookup', {'cache_directory': str(tmp_path)}),
        StageDefinition('embeddings_creator', 'Model', {'model_path': str(model_path)}),
        StageDefinition('embedding_cache_saver', 'Save', {'cache_directory': str(tmp_path)}),
    ))
    executable = factory.build(definition, metadata_only=True)
    embeddings = executable.get_link(creator)
    assert embeddings._runtime is None
    expected = EmbeddingSpaceKey(embeddings.get_config_hash(), embeddings.embedding_name)
    signature = signature_key(embeddings.processing_signature)
    build_runtime.side_effect = AssertionError('Cache preparation must not create an ONNX runtime')
    cache = EmbeddingStore(tmp_path)
    cache.register_pipeline(embeddings.processing_signature)
    recording = packet('recording')
    cache.bind_recordings([recording])
    for i in range(4):
        cache.save('recording', i, expected.pipeline_hash, expected.embedding_name, np.array([i, 1], dtype=np.float32))
    parameters = BinaryClassifierParameters(epochs=1)
    saved = None
    if restore:
        classifier = BinaryEmbeddingClassifier(parameters)
        classifier.fit(np.array([[1, 1]], dtype=np.float32), np.array([[0, 1]], dtype=np.float32))
        saved = classifier.export_state()
    classifier_definition = ActiveLearningClassifierDefinition('id', 'Classifier', embedding_space=expected, classifier_parameters=parameters, pipeline_signature=signature)
    owner = SimpleNamespace(pipeline_factory=factory, classifier_store=SimpleNamespace(load_model_state=lambda _: saved))
    owner._resolve_classifier_corpus = lambda *args, **kwargs: methods['_resolve_classifier_corpus'](owner, *args, **kwargs)
    context = SimpleNamespace(space=expected, signature=signature, packets={'recording': recording})
    resolved = methods['_prepare_definition'](owner, definition, classifier_definition, context)
    with pytest.raises(ValueError, match='inventory or model has changed'):
        owner._resolve_classifier_corpus(definition, classifier_definition, context=None)
    from dataclasses import replace
    wrong = replace(classifier_definition, embedding_space=EmbeddingSpaceKey('wrong', expected.embedding_name))
    with pytest.raises(ValueError, match='incompatible'):
        owner._resolve_classifier_corpus(definition, wrong, context=context)
    _, _, inference = owner._resolve_classifier_corpus(definition, classifier_definition, context=context, inference=True)
    assert inference.count() == 4
    context = resolved
    build_runtime.assert_not_called()
    assert context.embedding_space == expected
    assert context.corpus.count() == 4
    assert context.learner.classifier.is_fitted == restore
    context.learner.label_positive(EmbeddingRef('recording', 3))
    context.learner.label_negative(EmbeddingRef('recording', 0))
    progress = []
    context.learner.run_round(progress_callback=progress.append)
    assert any(event.stage is ActiveLearningStage.COUNTING for event in progress)
    assert context.learner.classifier.is_fitted
    output = capsys.readouterr().out
    assert 'Classifier metadata graph:' in output
    assert 'Classifier processing hash:' in output
    assert 'Checking existing embeddings: counting cached references' in output
    assert '(count: 4)' in output
    assert ('Classifier cache dimension check:' in output) == restore
    build_runtime.assert_not_called()


def test_inventory_hash_is_resolved_once_per_run(tmp_path, monkeypatch):
    from embedding_fixtures import make_store
    import src.EmbeddingWorkPlanner as planner
    packets = [packet(rec) for rec in ("a", "b", "c")]
    for p in packets:
        p.duration = 10
    signature = [{"type": "fixture", "parameters": {}}]
    cache, space = make_store(tmp_path, packets, signature=signature)
    for p in packets:
        cache.save(p.recording_id, 0, space.pipeline_hash, space.embedding_name, np.ones(2))
    creator = SimpleNamespace(get_config_hash=Mock(return_value=space.pipeline_hash),
                              embedding_name=space.embedding_name, processing_signature=signature)
    link = SimpleNamespace(cache=cache)
    links = (None, SimpleNamespace(chunk_grid=CanonicalChunkGrid(5)), None, None,
             None, link, creator, link)
    # The inventory is already identified; test coverage and hash resolution.
    monkeypatch.setattr(planner, "identify_and_bind", lambda packets, *a, **kw: packets)
    coverage = inventory(None, links=links, packets=packets)
    creator.get_config_hash.assert_called_once_with()
    assert (coverage.total, coverage.prepared, coverage.chunks, coverage.recordings) == (30, 15, 3, 3)
    creator.get_config_hash.return_value = 'different-hash'
    assert inventory(None, links=links, packets=packets).prepared == 0
    assert creator.get_config_hash.call_count == 2

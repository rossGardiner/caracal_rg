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
from src.EmbeddingCache import EmbeddingCache
from src.EmbeddingCorpus import EmbeddingSpaceKey, EmbeddingRef
from src.EmbeddingCorpusLoader import EmbeddingCorpusLoader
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
    tree = ast.parse((SRC / 'ActiveLearningController.py').read_text())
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
    definition = PipelineDefinition('Test', '', (
        StageDefinition('high_pass_filter', 'Filter'),
        StageDefinition('embedding_cache_loader', 'Lookup', {'cache_directory': str(tmp_path)}),
        StageDefinition('embeddings_creator', 'Model', {'model_path': 'not-needed.onnx'}),
        StageDefinition('embedding_cache_saver', 'Save', {'cache_directory': str(tmp_path)}),
    ))
    # The existing full-graph hash is the contract for already-cached vectors.
    executable = factory.build(definition)
    assert executable.get_link(creator)._runtime is not None
    build_runtime.assert_called_once()
    expected = EmbeddingSpaceKey(executable.get_config_hash(), executable.get_link(creator).embedding_name)
    build_runtime.reset_mock(side_effect=True)
    build_runtime.side_effect = AssertionError('Cache preparation must not create an ONNX runtime')
    cache = EmbeddingCache(tmp_path)
    for i in range(4):
        cache.save('recording', i, expected.pipeline_hash, expected.embedding_name, np.array([i, 1], dtype=np.float32))
    parameters = BinaryClassifierParameters(epochs=1)
    saved = None
    if restore:
        classifier = BinaryEmbeddingClassifier(parameters)
        classifier.fit(np.array([[1, 1]], dtype=np.float32), np.array([[0, 1]], dtype=np.float32))
        saved = classifier.export_state()
    classifier_definition = ActiveLearningClassifierDefinition('id', 'Classifier', embedding_space=expected, classifier_parameters=parameters)
    owner = SimpleNamespace(pipeline_factory=factory, classifier_store=SimpleNamespace(load_model_state=lambda _: saved))
    owner._resolve_classifier_corpus = lambda *args: methods['_resolve_classifier_corpus'](owner, *args)
    context = methods['_prepare_definition'](owner, definition, classifier_definition)
    owner._definitions = {definition.name: definition}
    from dataclasses import replace
    bound = replace(classifier_definition, pipeline_name=definition.name)
    job = methods['scan_corpus_job'](owner, bound)
    assert job().space == expected
    assert job().count() == 4
    with pytest.raises(ValueError, match='unavailable'):
        methods['scan_corpus_job'](owner, replace(bound, pipeline_name='missing'))
    wrong = replace(bound, embedding_space=EmbeddingSpaceKey('wrong', expected.embedding_name))
    with pytest.raises(ValueError, match='bound to'):
        methods['scan_corpus_job'](owner, wrong)()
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
    assert 'Classifier cache hash:' in output
    assert 'Checking existing embeddings: counting cached references' in output
    assert '(count: 4)' in output
    assert ('Classifier cache dimension check:' in output) == restore
    build_runtime.assert_not_called()


def test_inventory_hash_is_resolved_once_per_run(tmp_path):
    cache = EmbeddingCache(tmp_path)
    space = ('hash', 'embedding')
    for recording in ('a', 'b', 'c'):
        cache.save(recording, 0, *space, np.ones(2))
    assert cache.count_embeddings(*space) == 3
    creator = SimpleNamespace(get_config_hash=Mock(return_value=space[0]), embedding_name=space[1])
    links = (None, SimpleNamespace(chunk_grid=CanonicalChunkGrid(5)), None, None,
             None, SimpleNamespace(cache=cache), creator, None)
    packets = [SimpleNamespace(recording_id=recording, duration=10) for recording in ('a', 'b', 'c')]
    coverage = inventory(None, links=links, packets=packets)
    creator.get_config_hash.assert_called_once_with()
    assert (coverage.total, coverage.prepared, coverage.chunks, coverage.recordings) == (30, 15, 3, 3)
    # A new inventory must recalculate the hash, so an edit cannot reuse an old one.
    creator.get_config_hash.return_value = 'different-hash'
    assert inventory(None, links=links, packets=packets).prepared == 0
    assert creator.get_config_hash.call_count == 2

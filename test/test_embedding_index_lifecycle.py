"""Exercise the real runner and saver without Qt or an ONNX model."""
import importlib.util
from pathlib import Path
import sqlite3
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from src.AudioBuffer import AudioBuffer
from src.EmbeddingCache import EmbeddingCache
from src.Pipeline import Pipeline
from src.PipelineLink import PipelineLink


class Signal:
    def __init__(self, *args):
        pass

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, obj, owner):
        if obj is None:
            return self
        return obj.__dict__.setdefault(self.name, SimpleNamespace(emit=lambda *args: None))


class Creator:
    embedding_name = 'perch_v2'

    def get_config_hash(self):
        return 'test-space'


@pytest.fixture
def components(monkeypatch):
    qt = ModuleType('PySide6.QtCore')
    qt.QObject = type('QObject', (), {'__init__': lambda self, parent=None: None})
    qt.Signal = Signal
    creator = ModuleType('src.EmbeddingsCreator')
    creator.EmbeddingsCreator = Creator
    monkeypatch.setitem(sys.modules, 'PySide6.QtCore', qt)
    monkeypatch.setitem(sys.modules, 'src.EmbeddingsCreator', creator)
    modules = []
    for name in ('PipelineRunner', 'EmbeddingCacheSaver'):
        path = Path(__file__).resolve().parents[1] / 'src' / (name + '.py')
        spec = importlib.util.spec_from_file_location('_test_' + name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(getattr(module, name))
    return modules


@pytest.mark.parametrize('outcome,expected', [('finished', 3), ('stopped', 1), ('failed', 1), ('already_prepared', 0)])
def test_run_synchronises_before_terminal_signal(tmp_path, components, outcome, expected, capsys):
    Runner, Saver = components
    cache = EmbeddingCache(tmp_path)
    runner = Runner()
    # An old NPZ file must be migrated even if the run writes no new files.
    cache.save('recording', 10, 'test-space', 'perch_v2', np.ones(2))
    assert not cache.index.path.exists()

    class Source(PipelineLink):
        def configuration_parameters(self):
            return {}

        def stream(self):
            for index in range(0 if outcome == 'already_prepared' else 3):
                audio = AudioBuffer(SimpleNamespace(recording_id='recording'),
                                    np.ones(2), 1, 0, 2, chunk_index=index)
                audio.embeddings['perch_v2'] = {
                    'pipeline_hash': 'test-space', 'values': np.ones(2)}
                self.next_audio(audio)
                if outcome == 'failed':
                    raise RuntimeError('test processing failure')

    if outcome == 'stopped':
        runner.progress.emit = lambda *args: runner._gate.stop()

    terminal = []
    def report(name):
        def emit(*args):
            with sqlite3.connect(cache.index.path) as db:
                count = db.execute('SELECT COUNT(*) FROM refs').fetchone()[0]
            terminal.append((name, count))
        return emit

    for name in ('finished', 'stopped', 'failed'):
        getattr(runner, name).emit = report(name)
    runner._run(lambda: Pipeline([Source(), Saver(cache, Creator())]))
    assert terminal == [('finished' if outcome == 'already_prepared' else outcome, expected + 1)]
    assert str(cache.index.path) in capsys.readouterr().out


def test_index_error_does_not_discard_embeddings_or_mask_terminal(tmp_path, components, caplog):
    Runner, Saver = components
    cache = EmbeddingCache(tmp_path)
    cache.save('recording', 0, 'test-space', 'perch_v2', np.ones(2))
    cache.index.path.write_bytes(b'not sqlite')

    class Source(PipelineLink):
        def configuration_parameters(self):
            return {}

        def stream(self):
            pass

    runner = Runner()
    terminal = []
    runner.finished.emit = lambda: terminal.append('finished')
    runner._run(lambda: Pipeline([Source(), Saver(cache, Creator())]))
    assert terminal == ['finished']
    assert 'Could not update embedding index' in caplog.text
    assert cache.load('recording', 0, 'test-space', 'perch_v2') is not None

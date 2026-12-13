"""Headless regression tests for the guided detection audio bridge."""
import ast
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from src.EmbeddingCorpus import EmbeddingRef
from src.Partitions import PartitionCatalog

ROOT = Path(__file__).resolve().parents[1] / 'src'


@dataclass
class ReviewChunk:
    ref: object


def extract(filename, name, **namespace):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    node = next(n for n in ast.walk(tree)
                if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, 'exec'), namespace)
    return namespace[name]


def make_controller():
    load = Mock()
    controller_type = extract('QuickReviewController.py', 'QuickReviewController',
                              QObject=object, Slot=lambda *a: lambda f: f,
                              ReviewChunk=ReviewChunk, load_review_chunk=load,
                              partial=partial)
    c = controller_type.__new__(controller_type)
    c.view = Mock()
    c.view.isVisible.return_value = True
    c.active_learning = Mock()
    c.active_learning.model.partitions = PartitionCatalog()
    c.context = SimpleNamespace(space='space', load_chunk=load)
    c.jobs = Mock()
    c._request_id = 0
    c._selection_key = c._detection = None
    return c, load


def test_listening_and_training_examples_use_same_read_only_player():
    c, _ = make_controller()
    ref = EmbeddingRef('recording', 1)
    c.show_training_example('space', ref)
    assert c._detection == ('space', ref)
    c.view.set_detection_mode.assert_called_once_with(True)
    c.view.setWindowTitle.assert_called_once_with("Training example audio")
    c.view.finish_button.hide.assert_called_once()
    c.jobs.submit.assert_called_once()


def test_loads_exact_detection_and_blocks_training_actions():
    c, load = make_controller()
    ref = EmbeddingRef('recording', 2)
    c.show_detection('space', ref)
    c.view.set_detection_mode.assert_called_once_with(True)
    c.view.show.assert_called_once()
    request_id, job = c.jobs.submit.call_args.args
    job()
    load.assert_called_once_with(ref)
    c._chunk_ready(request_id, ReviewChunk(ref))
    c.view.set_chunk.assert_called_once()
    c.refresh()  # An unrelated active-learning update must not replace this audio.
    assert c.jobs.submit.call_count == 1
    for action in (c.label_positive, c.label_negative, c.skip, c.back):
        action()
    assert not c.active_learning.method_calls


def test_rapid_open_and_close_discard_old_audio():
    c, _ = make_controller()
    first, second = (EmbeddingRef('recording', i) for i in (1, 2))
    c.show_detection('space', first)
    old_id = c._request_id
    c.show_detection('space', second)
    c._chunk_ready(old_id, ReviewChunk(first))
    c._chunk_ready(c._request_id, ReviewChunk(first))
    c.view.set_chunk.assert_not_called()
    c._chunk_ready(c._request_id, ReviewChunk(second))
    c.view.set_chunk.assert_called_once()
    c.view.set_chunk.reset_mock()
    latest = c._request_id
    c.view.isVisible.return_value = False
    c._window_closed()
    c._chunk_ready(latest, ReviewChunk(second))
    c.view.set_chunk.assert_not_called()


def test_pipeline_change_invalidates_audio_and_review_can_resume():
    c, _ = make_controller()
    ref = EmbeddingRef('recording', 1)
    c.show_detection('space', ref)
    old_id = c._request_id
    c.set_recording_context(None)
    c._chunk_ready(old_id, ReviewChunk(ref))
    c.view.set_chunk.assert_not_called()
    c.set_recording_context(SimpleNamespace(space='other', load_chunk=Mock()))
    assert 'matching recording inventory' in c.view.clear_chunk.call_args.args[0]
    assert c.jobs.submit.call_count == 1
    c.set_recording_context(SimpleNamespace(space='space', load_chunk=Mock()))
    assert c.jobs.submit.call_count == 2

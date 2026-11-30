"""Headless regression tests for the guided detection audio bridge."""
import ast
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from src.EmbeddingCorpus import EmbeddingRef

ROOT = Path(__file__).resolve().parents[1] / 'src'


@dataclass
class ReviewChunk:
    ref: object


def extract(filename, name, **namespace):
    tree = ast.parse((ROOT / filename).read_text())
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
    c.explorer = Mock()
    c.explorer.current_embedding_selection.return_value = ('space', None)
    c.explorer.model = SimpleNamespace(
        audio_packets=(SimpleNamespace(recording_id='recording'),),
        audio_reader=object(), chunk_grid=object(),
    )
    c.pipeline = SimpleNamespace(model=SimpleNamespace(activation_pending=False))
    c.jobs = Mock()
    c._request_id = 0
    c._selection_key = c._recording_snapshot_id = c._detection = None
    c._recordings = {}
    return c, load


def test_explicit_guided_open_uses_player_but_single_click_does_not():
    explorer, window, player, detections = Mock(), Mock(), Mock(), Mock()
    explorer.current_embedding_selection.return_value = ('space', None)
    explorer.navigate_to_embedding.return_value = True
    window._guided_mode = True
    open_detection = extract('explorer.py', 'open_detection', explorer_controller=explorer,
                             window=window, quick_review_controller=player,
                             detections_view=detections)
    open_detection('space', 'ref', False)
    player.show_detection.assert_not_called()
    open_detection('space', 'ref', True)
    player.show_detection.assert_called_once_with('space', 'ref')
    window.set_guided_mode.assert_not_called()
    window.explorer_dock.show.assert_not_called()
    window._guided_mode = False
    open_detection('space', 'ref', True)
    window.explorer_dock.show.assert_called_once()
    assert player.show_detection.call_count == 1
    explorer.navigate_to_embedding.reset_mock()
    open_detection('other-space', 'ref', True)
    explorer.navigate_to_embedding.assert_not_called()
    detections.show_status.assert_called_once()


def test_loads_exact_detection_and_blocks_training_actions():
    c, load = make_controller()
    ref = EmbeddingRef('recording', 2)
    c.show_detection('space', ref)
    c.view.set_detection_mode.assert_called_once_with(True)
    c.view.show.assert_called_once()
    request_id, job = c.jobs.submit.call_args.args
    job()
    assert load.call_args.kwargs['ref'] == ref
    assert load.call_args.kwargs['packet'] is c.explorer.model.audio_packets[0]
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
    c._window_closed()
    c._chunk_ready(latest, ReviewChunk(second))
    c.view.set_chunk.assert_not_called()


def test_pipeline_change_invalidates_audio_and_review_can_resume():
    c, _ = make_controller()
    ref = EmbeddingRef('recording', 1)
    c.show_detection('space', ref)
    old_id = c._request_id
    c.pipeline.model.activation_pending = True
    c.refresh(force=True)
    c._chunk_ready(old_id, ReviewChunk(ref))
    c.view.set_chunk.assert_not_called()
    c.pipeline.model.activation_pending = False
    c.explorer.current_embedding_selection.return_value = ('other', None)
    c.refresh(force=True)
    assert 'matching pipeline' in c.view.clear_chunk.call_args.args[0]
    assert c.jobs.submit.call_count == 1
    c.explorer.current_embedding_selection.return_value = ('space', None)
    c.active_learning.model = SimpleNamespace(is_ready=False, round_running=False,
                                               current_candidate=None, review_queue=())
    c.show()
    assert c._detection is None
    c.view.set_detection_mode.assert_called_with(False)
    assert 'Prepare a classifier' in c.view.clear_chunk.call_args.args[0]

"""Button identity stays stable as availability and status change."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytest.importorskip('PySide6')
from PySide6.QtWidgets import QLabel, QPushButton, QStackedWidget, QWidget
from src.LearningActions import LearningActions
from src.LearningControls import LearningControls


def test_next_round_keeps_its_name_and_highlights_pending_labels(qapp):
    next_round = Mock()
    controls = LearningControls(next_round=next_round, review=lambda: None)
    try:
        button = controls.next_round_button
        seed = LearningActions('find', False, 0, '')
        for state, hint in (
            (seed, 'current weights'),
            (replace(seed, next_round='random'), 'random'),
            (replace(seed, review=True, remaining=25), 'current weights'),
            (replace(seed, next_round='train', label_changes=3, new_examples=3), '7 epochs'),
            (replace(seed, next_round='train'), '7 epochs'),
            (replace(seed, next_round=None, round_reason='Wait'), 'Wait'),
        ):
            controls.render(state, epochs=7)
            assert button.text() == 'Next round' and button.menu() is None
            assert button.isEnabled() == bool(state.next_round)
            assert button.property('primary') == bool(state.label_changes)
            assert controls.label_status.property('pending') == bool(state.label_changes)
            assert controls.label_status.text() == f'{state.new_examples} newly labelled examples'
            controls.render_review(selected=False, enabled=state.review)
            assert controls.review_button.isEnabled() == state.review
            assert controls.review_status.text() == 'Random sample'
            assert controls.review_button.text() == 'Review'
            assert hint in button.toolTip()
            button.click()
        assert next_round.call_count == 5
    finally:
        controls.close()


def test_next_does_not_stop_preparation(qapp):
    pytest.importorskip('pyqtgraph')
    pytest.importorskip('onnxruntime')
    from src.ProjectWorkspace import ProjectWorkspace
    from src.PipelineRunModel import PipelineRunStatus
    pages = QStackedWidget()
    for _ in range(4):
        pages.addWidget(QWidget())
    pages.setCurrentIndex(1)
    pipeline = NS(model=NS(status=PipelineRunStatus.RUNNING), stop=Mock())
    workspace = NS(pages=pages, pipeline=pipeline, step_progress=QLabel(),
                   back_button=QPushButton('Back'), next_button=QPushButton('Next'),
                   step_buttons=[QPushButton(str(i)) for i in range(4)],
                   _setup_committed=lambda: True, _coverage_now=lambda: NS(chunks=1),
                   _learning=None, _analysis_busy=lambda: False, _coverage_pending=False,
                   _restore_step=None, go_to=Mock())
    try:
        ProjectWorkspace._refresh_navigation(workspace)
        assert not workspace.next_button.isEnabled()
        ProjectWorkspace._advance(workspace)
        pipeline.stop.assert_not_called()
        workspace.go_to.assert_not_called()
        pipeline.model.status = PipelineRunStatus.STOPPED
        workspace._coverage_pending = True
        ProjectWorkspace._refresh_navigation(workspace)
        assert not workspace.next_button.isEnabled()
        workspace._coverage_pending = False
        ProjectWorkspace._refresh_navigation(workspace)
        assert workspace.next_button.isEnabled()
        assert workspace.next_button.text() == 'Next'
        ProjectWorkspace._advance(workspace)
        workspace.go_to.assert_called_once_with(2)
        pipeline.stop.assert_not_called()
    finally:
        pages.close()


def test_playback_button_remains_fixed(qapp, monkeypatch):
    pytest.importorskip('pyqtgraph')
    import src.QuickReviewView as review_module
    view = review_module.QuickReviewView()
    try:
        device = Mock()
        device.isFormatSupported.return_value = True
        sink = Mock()
        sink.processedUSecs.return_value = 0
        monkeypatch.setattr(review_module, 'QMediaDevices', NS(defaultAudioOutput=lambda: device))
        monkeypatch.setattr(review_module, 'QAudioSink', lambda *args: sink)
        view._audio_chunk = NS(playback_pcm=b'\0' * 32, playback_peak_limited=False,
                               audio_buffer=NS(sample_rate=32000), start_s=0, end_s=5)
        view._sample_rate = 32000
        view._frame_count = 4
        text = view.play_button.text()
        assert text == "Play / Pause  [Space]"
        view.toggle_playback()
        assert view.play_button.text() == text
        assert view.playback_status.text() == 'Playing'
        view.toggle_playback()
        assert view.play_button.text() == text
        assert view.playback_status.text() == 'Not playing'
        assert view.finish_button.text() == 'Close review'
        sink.reset.assert_called_once()
    finally:
        view.close()

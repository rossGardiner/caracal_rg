"""Real widget test for playback-only mode; run with --run-gui."""
from types import SimpleNamespace

import pytest

pytest.importorskip('PySide6')
pytest.importorskip('pyqtgraph')

from src.QuickReviewView import QuickReviewView


def test_detection_player_hides_training_actions(qapp):
    view = QuickReviewView()
    try:
        view.set_detection_mode(True)
        view.show()
        qapp.processEvents()
        view.spectrogram.set_result = lambda result: None
        view.set_chunk(SimpleNamespace(ref='ref', spectrogram=None, start_s=0, end_s=5,
                                       audio_buffer=SimpleNamespace(sample_rate=32000),
                                       playback_pcm=b"\x00\x00" * 32, playback_error=None))
        assert view.isVisible() and view.spectrogram.isVisible()
        assert view.play_button.isVisible() and view.play_button.isEnabled()
        for button in (view.positive_button, view.negative_button,
                       view.skip_button, view.back_button):
            assert button.isHidden() and not button.isEnabled()
        assert all(not shortcut.isEnabled() for shortcut in view._shortcuts[1:])
        view.set_detection_mode(False)
        view.set_chunk(SimpleNamespace(ref='ref', spectrogram=None, start_s=0, end_s=5,
                                       audio_buffer=SimpleNamespace(sample_rate=32000),
                                       playback_pcm=b"\x00\x00" * 32, playback_error=None))
        assert view.positive_button.isVisible() and view.positive_button.isEnabled()
        assert view._shortcuts[1].isEnabled()
    finally:
        view.close()
        view.deleteLater()

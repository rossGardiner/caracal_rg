"""Exercise the shared player without opening an audio device."""
from types import SimpleNamespace
from src.PlaybackAudio import PLAYBACK_FRAME_BYTES

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from src.QuickReviewView import QuickReviewView
from src.SpectrogramData import calculate_spectrogram


def _chunk(rate, ref=None):
    samples = np.sin(2 * np.pi * 1000 * np.arange(rate * 2) / rate)
    return SimpleNamespace(
        audio_buffer=SimpleNamespace(sample_rate=rate, waveform=samples),
        spectrogram=calculate_spectrogram(samples, rate), ref=ref,
        start_s=0, end_s=2, playback_pcm=bytes(rate * 2 * PLAYBACK_FRAME_BYTES), playback_error=None)


@pytest.fixture
def player(qapp):
    view = QuickReviewView()
    yield view
    view.close()
    view.deleteLater()


def test_frequency_axis_and_resolution(qapp, player):
    from PySide6.QtCore import QPointF

    player.set_chunk(_chunk(32000))
    player.show()
    qapp.processEvents()
    chart = player.spectrogram
    view = chart.plot.getViewBox()
    assert chart.image.image.shape == (513, 251)
    peak_bin = chart.image.image[:, 8].argmax()
    assert peak_bin * 32000 / 1024 == pytest.approx(1000)
    assert view.viewRange() == [[0, 2], [0, 16000]]
    view.wheelEvent(SimpleNamespace(delta=lambda: 120, accept=lambda: None,
                    pos=lambda: QPointF(view.width()/2, view.height()/2)))
    time_range, band = view.viewRange()
    assert time_range == [0, 2]
    assert 0 < band[0] < band[1] < 16000
    player.clear_chunk("Loading", can_skip=False)
    player.set_chunk(_chunk(32000))
    assert view.viewRange()[1] == pytest.approx(band)
    chart.set_playback_position(.7)
    player.reset_view_button.click()
    assert chart.playhead.value() == pytest.approx(.7)
    assert view.viewRange() == [[0, 2], [0, 16000]]
    player.set_chunk(_chunk(16000))
    assert view.viewRange() == [[0, 2], [0, 8000]]


def test_long_window_covers_short_clip():
    result = calculate_spectrogram(np.ones(128), 32000, n_fft=32768, hop_length=8192)
    assert result.image[0, 0] > 30
    assert result.duration_s == 128 / 32000


def test_partition_review(qapp, player, monkeypatch):
    from src.AudioPacket import AudioPacket
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
    from src.PartitionDialog import PartitionPanel, QMessageBox
    from src.Partitions import PartitionCatalog

    monkeypatch.setattr(PartitionPanel, "PAGE_SIZE", 2)
    context = SimpleNamespace(space=EmbeddingSpaceKey("pipeline", "model"), grid=CanonicalChunkGrid(5),
        packets={"a": AudioPacket(recording_id="a", audio_content_id="audio",
                                  duration=30, audio_paths=["/data/a.wav"])})
    catalog = PartitionCatalog().create(context, "Test", start=0, end=20)
    updates = []

    def preview(space, ref):
        player.set_detection_mode(True)
        player.show()
        player.set_chunk(_chunk(32000, ref))

    def reject(old, new):
        raise ValueError("Cannot save")

    panel = PartitionPanel(catalog=catalog, context=context, selected=(), classifiers=(),
                           update=reject, preview=preview, can_edit=lambda: True, player=player)
    panel._listen_row(0)
    assert player.partition_bar.isHidden()
    panel.parts.setCurrentCell(1, 0)
    panel.target.setEditText("Elephant")
    panel._listen_row(0)
    buttons = player.partition_buttons
    assert not buttons["back"].isEnabled()
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    buttons["present"].click()
    assert player.loaded_ref == EmbeddingRef("a", 0)
    panel.update_catalog = lambda old, new: updates.append(new)
    player.clear_chunk("Loading", can_skip=False)
    assert not buttons["present"].isEnabled()
    player.set_chunk(_chunk(32000, EmbeddingRef("a", 2)))
    assert not buttons["present"].isEnabled()
    panel._listen_row(0)
    buttons["present"].click()
    assert updates[-1].get(1).labels_for("Elephant") == {EmbeddingRef("a", 0): "present"}
    assert player.loaded_ref == EmbeddingRef("a", 1)
    buttons["absent"].click()
    assert player.loaded_ref == EmbeddingRef("a", 2)
    buttons["back"].click()
    assert player.loaded_ref == EmbeddingRef("a", 1)
    buttons["clear"].click()
    buttons["skip"].click()
    buttons["uncertain"].click()
    assert not player.isVisible()
    assert len(updates) == 4
    assert updates[-1].get(1).labels_for("Elephant") == {
        EmbeddingRef("a", 0): "present", EmbeddingRef("a", 3): "uncertain"}
    panel._listen_row(0)
    panel.target.setEditText("Lion")
    assert not player.isVisible()
    player.set_detection_mode(False)
    assert player.partition_bar.isHidden()
    panel.deleteLater()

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


@pytest.mark.parametrize('include_png', [True, False])
def test_save_observation(player, qapp, tmp_path, monkeypatch, include_png):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from PySide6.QtGui import QImage
    import soundfile as sf

    assert not player.save_audio_button.isEnabled()
    chunk = _chunk(16000, SimpleNamespace(recording_id='AB05'))
    player.set_chunk(chunk)
    player.show()
    qapp.processEvents()
    player.spectrogram.plot.setYRange(0, 500, padding=0)
    player.include_png.setChecked(include_png)
    target = tmp_path / 'example'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: (str(target), ''))
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda *a: warnings.append(a[-1]))
    player.save_audio_button.click()
    assert not warnings
    samples, rate = sf.read(target.with_suffix('.wav'))
    assert rate == 16000
    np.testing.assert_allclose(samples, chunk.audio_buffer.waveform, atol=1e-7)
    assert target.with_suffix('.png').exists() == include_png
    if include_png:
        assert not QImage(str(target.with_suffix('.png'))).isNull()
    assert player.loaded_ref == chunk.ref
    assert player.spectrogram.plot.viewRange()[1] == pytest.approx([0, 500])
    assert player.spectrogram.playhead.isVisible()
    player.clear_chunk('Loading', can_skip=False)
    assert not player.save_audio_button.isEnabled()


def test_declining_png_overwrite_leaves_both_paths_untouched(player, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    player.set_chunk(_chunk(16000, SimpleNamespace(recording_id='AB05')))
    player.include_png.setChecked(True)
    wav = tmp_path / 'example.wav'
    png = wav.with_suffix('.png')
    png.write_bytes(b'keep')
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a, **kw: (str(wav), ''))
    monkeypatch.setattr(QMessageBox, 'question', lambda *a: QMessageBox.StandardButton.No)
    player.save_audio_button.click()
    assert not wav.exists()
    assert png.read_bytes() == b'keep'


def test_extra_options_adjust_display_and_export_only(player, qapp, tmp_path):
    from PySide6.QtGui import QImage
    import soundfile as sf

    chunk = _chunk(16000)
    samples = chunk.audio_buffer.waveform.copy()
    player.set_chunk(chunk)
    player.show()
    qapp.processEvents()
    chart = player.spectrogram
    chart.plot.setYRange(0, 2500, padding=0)
    low, high = chart.image.getLevels()
    wav = tmp_path / 'clip.wav'
    player._write_observation(chunk, wav, tmp_path / 'before.png')
    menu = player.options_button.menu()
    menu.popup(player.mapToGlobal(player.rect().center()))
    qapp.processEvents()
    assert player.exposure.isVisible() and player.contrast.isVisible()
    player.exposure.setValue(8)
    player.contrast.setValue(200)
    menu.hide()
    centre = (low + high) / 2 - 8
    radius = (high - low) / 4
    expected = [centre - radius, centre + radius]
    assert chart.image.getLevels() == pytest.approx(expected)
    player._write_observation(chunk, wav, tmp_path / 'after.png')
    assert QImage(str(tmp_path / 'before.png')) != QImage(str(tmp_path / 'after.png'))
    np.testing.assert_allclose(sf.read(wav)[0], samples, atol=1e-7)
    player.clear_chunk('Loading', can_skip=False)
    player.set_chunk(chunk)
    assert chart.image.getLevels() == pytest.approx(expected)
    player.reset_levels.click()
    assert chart.image.getLevels() == pytest.approx([low, high])

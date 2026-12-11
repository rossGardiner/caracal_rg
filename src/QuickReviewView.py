"""Non-modal, keyboard-first pop-out for rapid active-learning review."""

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget

from src.Spectrogram import Spectrogram


class QuickReviewView(QWidget):
    """Only the spectrogram, playback, and three disposition actions.

    All shortcuts are local to the pop-out, never application-global.  The
    existing ActiveLearningController remains the single owner of labels.
    """

    positive_requested = Signal()
    negative_requested = Signal()
    skip_requested = Signal()
    back_requested = Signal()
    closed = Signal()
    finish_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("Active Learning — Review sounds")
        self.resize(920, 530)
        self.setMinimumSize(580, 340)

        self._detection_mode = False
        self._audio_chunk = None
        self._audio_sink = None
        self._audio_buffer = None
        self.loaded_ref = None

        self.position_label = QLabel("No review queue")
        self.position_label.setWordWrap(True)
        self.spectrogram = Spectrogram(self)
        self.status_label = QLabel("Open a review queue to begin.")
        self.status_label.setWordWrap(True)
        self.volume_label = QLabel("Volume: 80%")
        self.volume_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(80)
        # Keep P/N/S/Space/Left review shortcuts active after using the slider.
        self.volume_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.volume_slider.setToolTip("Adjust playback volume while listening; automatic levelling is always on")
        self.volume_slider.valueChanged.connect(self._volume_changed)

        self.play_button = QPushButton("▶ Play / Stop  [Space]")
        self.positive_button = QPushButton("✓ Target  [P]")
        self.negative_button = QPushButton("✗ Other  [N]")
        self.skip_button = QPushButton("Skip  [S]")
        self.back_button = QPushButton("← Back  [B / ←]")
        self.back_button.setToolTip("Revisit the previous item without changing its label")
        self.skip_button.setToolTip(
            "Move on without changing an existing label"
        )

        self.play_button.clicked.connect(self.toggle_playback)
        self.positive_button.clicked.connect(self.positive_requested.emit)
        self.negative_button.clicked.connect(self.negative_requested.emit)
        self.skip_button.clicked.connect(self.skip_requested.emit)
        self.back_button.clicked.connect(self.back_requested.emit)

        self._shortcuts = []
        for sequence, callback in (
            ("Space", self.toggle_playback),
            ("P", self.positive_requested.emit),
            ("N", self.negative_requested.emit),
            ("S", self.skip_requested.emit),
            ("B", self.back_requested.emit),
            ("Left", self.back_requested.emit),
        ):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

        # Ensure Space only activates its shortcut, not a focused push button.
        for button in (
            self.play_button, self.positive_button,
            self.negative_button, self.skip_button, self.back_button,
        ):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        action_row = QHBoxLayout()
        for button in (
            self.play_button, self.positive_button,
            self.negative_button, self.skip_button, self.back_button,
        ):
            action_row.addWidget(button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.position_label)
        self.review_progress = QProgressBar()
        self.review_progress.hide()
        layout.addWidget(self.review_progress)
        self.audio_activity = QProgressBar()
        self.audio_activity.setRange(0, 0)
        self.audio_activity.hide()
        layout.addWidget(self.audio_activity)
        layout.addWidget(self.spectrogram, 1)
        layout.addWidget(self.status_label)
        volume_row = QHBoxLayout()
        volume_row.addWidget(self.volume_label)
        volume_row.addWidget(self.volume_slider, 1)
        layout.addLayout(volume_row)
        layout.addLayout(action_row)
        self.finish_button = QPushButton("Finish learning")
        self.finish_button.clicked.connect(self.finish_requested.emit)
        layout.addWidget(self.finish_button)
        self.finish_button.hide()
        self.clear_chunk("No review candidate", can_skip=False)
        self.set_back_enabled(False)

    def set_detection_mode(self, enabled: bool):
        """Reuse the same player, but never expose training actions for detections."""
        self._detection_mode = bool(enabled)
        self.review_progress.hide()
        self.setWindowTitle(
            "Detection audio" if enabled else "Active Learning — Review sounds"
        )
        for button in (self.positive_button, self.negative_button,
                       self.skip_button, self.back_button):
            button.setVisible(not enabled)
        self.clear_chunk("Loading spectrogram and audio…", can_skip=False)
        self.set_back_enabled(False)

    def set_review_progress(self, total, positive, negative, skipped):
        self.review_progress.setVisible(bool(total) and not self._detection_mode)
        self.review_progress.setRange(0, max(1, total))
        self.review_progress.setValue(positive + negative + skipped)
        self.review_progress.setFormat(f'%v / %m  ·  +{positive}  /  −{negative}  /  {skipped} skipped')

    def set_candidate_summary(self, text: str):
        self.position_label.setText(text)

    def clear_chunk(self, status: str, *, can_skip: bool, busy=False):
        self.audio_activity.setVisible(busy)
        self.stop_audio()
        self._audio_chunk = None
        self.loaded_ref = None
        self.spectrogram.clear()
        self.status_label.setText(status)
        self.play_button.setEnabled(False)
        self.positive_button.setEnabled(False)
        self.negative_button.setEnabled(False)
        self.skip_button.setEnabled(can_skip and not self._detection_mode)
        self._set_shortcut_enabled(can_play=False, can_label=False, can_skip=can_skip)

    def set_chunk(self, chunk):
        self.audio_activity.hide()
        self.stop_audio()
        self._audio_chunk = chunk
        self.loaded_ref = chunk.ref
        self.spectrogram.set_result(chunk.spectrogram)
        self.status_label.setText(
            f"{chunk.start_s:.2f}–{chunk.end_s:.2f} s · "
            f"{chunk.audio_buffer.sample_rate:,} Hz · Space to play"
        )
        can_play = chunk.playback_pcm is not None
        if not can_play:
            self.status_label.setText(f"Cannot play audio: {chunk.playback_error}")
        self.play_button.setEnabled(can_play)
        self.positive_button.setEnabled(not self._detection_mode)
        self.negative_button.setEnabled(not self._detection_mode)
        self.skip_button.setEnabled(not self._detection_mode)
        self._set_shortcut_enabled(can_play=can_play, can_label=True, can_skip=True)

    def set_back_enabled(self, enabled: bool):
        """Allow Back from the end-of-queue state, even with no audio loaded."""
        enabled = enabled and not self._detection_mode
        self.back_button.setEnabled(enabled)
        # The final two shortcuts are B and Left; both navigate backwards.
        for shortcut in self._shortcuts[-2:]:
            shortcut.setEnabled(enabled)

    def _set_shortcut_enabled(self, *, can_play, can_label, can_skip):
        can_label = can_label and not self._detection_mode
        can_skip = can_skip and not self._detection_mode
        # Only audio and disposition actions depend on whether audio is loaded.
        # Back is controlled separately so it works at the end of the queue.
        for shortcut, enabled in zip(
            self._shortcuts[:4], (can_play, can_label, can_label, can_skip)
        ):
            shortcut.setEnabled(enabled)

    def toggle_playback(self):
        if self._audio_sink is not None:
            self.stop_audio()
            return
        if self._audio_chunk is None:
            return

        chunk = self._audio_chunk
        if chunk.playback_pcm is None:
            self.status_label.setText(f"Cannot play audio: {chunk.playback_error}")
            return
        audio_format = QAudioFormat()
        audio_format.setSampleRate(int(chunk.audio_buffer.sample_rate))
        audio_format.setChannelCount(2)
        audio_format.setSampleFormat(QAudioFormat.SampleFormat.Float)
        device = QMediaDevices.defaultAudioOutput()
        if not device.isFormatSupported(audio_format):
            self.status_label.setText("Audio output does not support this format")
            return

        self._audio_buffer = QBuffer(self)
        self._audio_buffer.setData(QByteArray(chunk.playback_pcm))
        self._audio_buffer.open(QIODevice.OpenModeFlag.ReadOnly)
        self._audio_sink = QAudioSink(device, audio_format, self)
        self._audio_sink.setVolume(self.volume_slider.value() / 100.0)
        self._audio_sink.stateChanged.connect(self._audio_state_changed)
        self._audio_sink.start(self._audio_buffer)
        self.play_button.setText("■ Stop  [Space]")
        if chunk.playback_peak_limited:
            self.status_label.setText("Playing · listening gain reduced to prevent clipping")

    def _volume_changed(self, value: int):
        self.volume_label.setText(f"Volume: {value}%")
        if self._audio_sink is not None:
            self._audio_sink.setVolume(value / 100.0)

    def _audio_state_changed(self, state):
        if state == QAudio.State.IdleState:
            self.stop_audio()

    def stop_audio(self):
        if self._audio_sink is not None:
            sink = self._audio_sink
            self._audio_sink = None
            sink.reset()
            sink.deleteLater()
        if self._audio_buffer is not None:
            buffer = self._audio_buffer
            self._audio_buffer = None
            buffer.close()
            buffer.deleteLater()
        self.play_button.setText("▶ Play / Stop  [Space]")

    def closeEvent(self, event):
        self.stop_audio()
        self.closed.emit()
        super().closeEvent(event)

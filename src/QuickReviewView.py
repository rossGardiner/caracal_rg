"""Non-modal, keyboard-first pop-out for rapid active-learning review."""

from io import BytesIO
from pathlib import Path
import re

from PySide6.QtCore import QSaveFile, QByteArray, QBuffer, QIODevice, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices
from PySide6.QtWidgets import QCheckBox, QFileDialog, QMessageBox, QMenu, QWidgetAction, QGridLayout
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QSlider, QVBoxLayout, QWidget

from src.ApplicationIcons import icon
from src.PlaybackAudio import PLAYBACK_FRAME_BYTES, playback_frame_at
from src.Spectrogram import Spectrogram


class QuickReviewView(QWidget):
    """Only the spectrogram, playback, and three disposition actions.

    All shortcuts are local to the pop-out, never application-global.  The
    existing ActiveLearningController remains the single owner of labels.
    """

    partition_action = Signal(str)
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
        self._playback_frame = 0
        self._playback_start_frame = 0
        self._frame_count = 0
        self._sample_rate = 0
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(33)
        self._playback_timer.timeout.connect(self._update_playhead)

        self.position_label = QLabel("No review queue")
        self.position_label.setWordWrap(True)
        self.spectrogram = Spectrogram(self)
        self.spectrogram.seek_requested.connect(self.seek_playback)
        self.playback_time = QLabel("0.00 / 0.00 s")
        self.playback_time.hide()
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

        self.play_button = QPushButton("Play / Pause  [Space]")
        self.play_button.setIcon(icon("play"))
        self.playback_status = QLabel("Not playing")
        self.playback_status.setMinimumWidth(self.playback_status.sizeHint().width())
        self.positive_button = QPushButton(icon("check"), "Target  [P]")
        self.negative_button = QPushButton(icon("close"), "Other  [N]")
        self.skip_button = QPushButton("Skip  [S]")
        self.skip_button.setIcon(icon("skip"))
        self.back_button = QPushButton(icon("back"), "Back  [B / ←]")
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

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        layout.addWidget(self.position_label)
        self.review_progress = QProgressBar()
        self.review_progress.hide()
        layout.addWidget(self.review_progress)
        self.audio_activity = QProgressBar()
        self.audio_activity.setRange(0, 0)
        self.audio_activity.hide()
        layout.addWidget(self.audio_activity)
        zoom = QHBoxLayout()
        zoom.addWidget(QLabel("Scroll to zoom frequency · Drag to pan"), 1)
        self.reset_view_button = QPushButton(icon("refresh"), "Reset view")
        self.reset_view_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_view_button.clicked.connect(self.spectrogram.reset_view)
        zoom.addWidget(self.reset_view_button)
        self.options_button = QPushButton(icon("settings"), "Extra options")
        self.options_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.options_button.setMenu(self._display_menu())
        zoom.addWidget(self.options_button)
        self.include_png = QCheckBox("Include PNG")
        self.include_png.setToolTip("Save the visible spectrogram beside the WAV file.")
        self.save_audio_button = QPushButton(icon("save"), "Save audio…")
        for widget in (self.include_png, self.save_audio_button):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            zoom.addWidget(widget)
        self.save_audio_button.clicked.connect(self._save_audio)
        self._export_directory = Path()
        layout.addLayout(zoom)
        layout.addWidget(self.spectrogram, 1)
        layout.addWidget(self.status_label)
        playback = QHBoxLayout()
        playback.addWidget(self.play_button)
        playback.addWidget(self.playback_status)
        playback.addWidget(self.playback_time)
        playback.addStretch(1)
        playback.addWidget(self.volume_label)
        self.volume_slider.setMaximumWidth(180)
        playback.addWidget(self.volume_slider, 1)
        layout.addLayout(playback)
        actions = QHBoxLayout()
        for button in (self.positive_button, self.negative_button, self.skip_button, self.back_button):
            actions.addWidget(button, 1)
        layout.addLayout(actions)

        # These shortcuts belong only to the visible partition toolbar.
        self.partition_bar = QWidget()
        review = QVBoxLayout(self.partition_bar)
        review.setContentsMargins(0, 0, 0, 0)
        self.partition_info = QLabel()
        self.partition_info.setWordWrap(True)
        self.partition_info.setTextFormat(Qt.TextFormat.PlainText)
        review.addWidget(self.partition_info)
        bar = QHBoxLayout()
        review.addLayout(bar)
        self.partition_buttons = {}
        for action, label, symbol, key in (
            ("present", "Present", "check", "P"), ("absent", "Absent", "close", "N"),
            ("uncertain", "Uncertain", "uncertain", "U"), ("clear", "Clear", "minus", ""),
            ("skip", "Skip", "skip", "S"), ("back", "Back", "back", "B"),
        ):
            button = QPushButton(icon(symbol), label)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            if key:
                button.setShortcut(QKeySequence(key))
                button.setToolTip(f"{label} [{key}]")
            button.clicked.connect(lambda checked=False, value=action: self.partition_action.emit(value))
            bar.addWidget(button)
            self.partition_buttons[action] = button
        layout.addWidget(self.partition_bar)
        self.partition_bar.hide()
        self.partition_ref = None
        self.finish_button = QPushButton("Close review")
        self.finish_button.setIcon(icon("close"))
        self.finish_button.clicked.connect(self.finish_requested.emit)
        layout.addWidget(self.finish_button, 0, Qt.AlignmentFlag.AlignRight)
        self.finish_button.hide()
        self.clear_chunk("No review candidate", can_skip=False)
        self.set_back_enabled(False)

    def set_detection_mode(self, enabled: bool):
        """Reuse the same player, but never expose training actions for detections."""
        self.partition_bar.hide()
        self.partition_ref = None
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

    def show_partition_actions(self, ref, description, *, can_back):
        self.partition_ref = ref
        self.setWindowTitle("Partition review")
        self.partition_info.setText(description)
        self.partition_buttons["back"].setEnabled(can_back)
        self.partition_bar.setEnabled(self.loaded_ref == ref)
        self.partition_bar.show()

    def set_review_progress(self, total, positive, negative, skipped):
        self.review_progress.setVisible(bool(total) and not self._detection_mode)
        self.review_progress.setRange(0, max(1, total))
        self.review_progress.setValue(positive + negative + skipped)
        self.review_progress.setFormat(f'%v / %m  ·  +{positive}  /  −{negative}  /  {skipped} skipped')

    def set_candidate_summary(self, text: str):
        self.position_label.setText(text)

    def clear_chunk(self, status: str, *, can_skip: bool, busy=False):
        self.partition_bar.setEnabled(False)
        self.audio_activity.setVisible(busy)
        self.stop_audio()
        self._audio_chunk = None
        self.loaded_ref = None
        self._frame_count = 0
        self._sample_rate = 0
        self.playback_time.hide()
        self.reset_view_button.setEnabled(False)
        self.save_audio_button.setEnabled(False)
        self.include_png.setEnabled(False)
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
        self.partition_bar.setEnabled(self.partition_ref == chunk.ref)
        self.spectrogram.set_result(chunk.spectrogram)
        self.reset_view_button.setEnabled(True)
        self.save_audio_button.setEnabled(True)
        self.include_png.setEnabled(True)
        self._sample_rate = int(chunk.audio_buffer.sample_rate)
        self._frame_count = len(chunk.playback_pcm or b"") // PLAYBACK_FRAME_BYTES
        can_play = self._frame_count > 0 and self._sample_rate > 0
        self.spectrogram.set_playback_duration(
            self._frame_count / self._sample_rate if can_play else None
        )
        self.playback_time.setVisible(can_play)
        self._set_playback_frame(0)
        self._show_chunk_status(chunk)
        if not can_play:
            self.status_label.setText(f"Cannot play audio: {chunk.playback_error}")
        self.play_button.setEnabled(can_play)
        self.positive_button.setEnabled(not self._detection_mode)
        self.negative_button.setEnabled(not self._detection_mode)
        self.skip_button.setEnabled(not self._detection_mode)
        self._set_shortcut_enabled(can_play=can_play, can_label=True, can_skip=True)

    def _display_menu(self):
        menu = QMenu(self.options_button)
        action = QWidgetAction(menu)
        panel = QWidget()
        layout = QGridLayout(panel)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setVerticalSpacing(10)

        def slider(row, title, minimum, maximum, initial):
            control = QSlider(Qt.Orientation.Horizontal)
            control.setAccessibleName(title)
            control.setMinimumWidth(155)
            control.setRange(minimum, maximum)
            control.setValue(initial)
            value = QLabel()
            value.setMinimumWidth(value.fontMetrics().horizontalAdvance("+30 dB"))
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(QLabel(title), row, 0)
            layout.addWidget(control, row, 1)
            layout.addWidget(value, row, 2)
            return control, value

        self.exposure, exposure_text = slider(0, "Exposure", -30, 30, 0)
        self.contrast, contrast_text = slider(1, "Contrast", 25, 300, 100)

        def update_levels():
            exposure = self.exposure.value()
            contrast = self.contrast.value()
            exposure_text.setText(f"{exposure:+d} dB" if exposure else "0 dB")
            contrast_text.setText(f"{contrast}%")
            self.spectrogram.set_display_levels(exposure, contrast / 100)

        def reset_levels():
            self.exposure.setValue(0)
            self.contrast.setValue(100)

        self.exposure.valueChanged.connect(update_levels)
        self.contrast.valueChanged.connect(update_levels)
        update_levels()
        self.reset_levels = QPushButton("Reset colours")
        self.reset_levels.clicked.connect(reset_levels)
        layout.addWidget(self.reset_levels, 2, 0, 1, 3, Qt.AlignmentFlag.AlignRight)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        return menu

    def _save_audio(self):
        chunk = self._audio_chunk
        if chunk is None:
            return
        packet = getattr(chunk.audio_buffer, 'packet', None)
        name = getattr(packet, 'display_name', None) or chunk.ref.recording_id
        stem = re.sub(r'[^\w.-]+', '_', name.strip())[:80].strip('.') or 'recording'
        suggestion = self._export_directory / f'{stem}_{chunk.start_s:.3f}s.wav'
        filename, _ = QFileDialog.getSaveFileName(
            self, 'Save observation', str(suggestion), 'WAV audio (*.wav)',
            options=QFileDialog.Option.DontConfirmOverwrite)
        if not filename or chunk is not self._audio_chunk:
            return
        wav = Path(filename if filename.lower().endswith('.wav') else filename + '.wav')
        png = wav.with_suffix('.png') if self.include_png.isChecked() else None
        paths = (wav, png) if png else (wav,)
        try:
            if any(wav.resolve() == Path(source).resolve() for source in getattr(packet, 'audio_paths', ())):
                raise ValueError('Choose a different name to protect the source recording.')
            existing = [path.name for path in paths if path.exists()]
            if existing and QMessageBox.question(
                    self, 'Replace files?', 'Replace ' + ', '.join(existing) + '?',
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            if chunk is not self._audio_chunk:
                return
            self._write_observation(chunk, wav, png)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.warning(self, 'Could not save observation', str(exc))
            return
        self._export_directory = wav.parent
        self.status_label.setText('Saved ' + ' and '.join(path.name for path in paths))

    def _write_observation(self, chunk, wav, png):
        import soundfile as sf

        audio = chunk.audio_buffer
        data = BytesIO()
        sf.write(data, audio.waveform, audio.sample_rate, format='WAV', subtype='FLOAT')
        # Stage both outputs before replacing any existing files.
        files = []
        for path in (wav, png):
            if path is None:
                continue
            output = QSaveFile(str(path))
            if not output.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(f'{path.name}: {output.errorString()}')
            files.append(output)
        payload = data.getvalue()
        if files[0].write(payload) != len(payload):
            raise OSError('Could not write WAV audio.')
        if png:
            playhead = self.spectrogram.playhead
            visible = playhead.isVisible()
            try:
                playhead.hide()
                image = self.spectrogram.plot.grab()
            finally:
                playhead.setVisible(visible)
            if not image.save(files[1], 'PNG'):
                raise OSError('Could not write the spectrogram.')
        for output in files:
            if not output.commit():
                raise OSError(f'{output.fileName()}: {output.errorString()}')

    def _show_chunk_status(self, chunk):
        self.status_label.setText(
            f"{chunk.start_s:.2f}–{chunk.end_s:.2f} s · "
            f"{chunk.audio_buffer.sample_rate:,} Hz · Space to play/pause · Click or drag to seek"
        )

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

    def _set_playback_frame(self, frame):
        self._playback_frame = max(0, min(int(frame), self._frame_count))
        if self._sample_rate > 0:
            seconds = self._playback_frame / self._sample_rate
            duration = self._frame_count / self._sample_rate
            self.spectrogram.set_playback_position(seconds)
            self.playback_time.setText(f"{seconds:.2f} / {duration:.2f} s")

    def _update_playhead(self):
        sink = self._audio_sink
        if sink is not None:
            # QBuffer.pos() is read-ahead, not the audible position. Use the
            # output clock, measured from the most recent start/seek instead.
            elapsed = max(0, sink.processedUSecs()) / 1_000_000
            frames = playback_frame_at(elapsed, self._sample_rate, self._frame_count)
            self._set_playback_frame(self._playback_start_frame + frames)

    def seek_playback(self, seconds):
        """Select a clip-relative position, restarting output only if playing."""
        if not self._frame_count or not self._sample_rate:
            return
        was_playing = self._audio_sink is not None
        self._release_audio()
        self._set_playback_frame(
            playback_frame_at(seconds, self._sample_rate, self._frame_count)
        )
        if was_playing and self._playback_frame < self._frame_count:
            self._start_audio()

    def toggle_playback(self):
        if self._audio_sink is not None:
            self._update_playhead()
            self._release_audio()
            return
        if not self._frame_count or not self._sample_rate:
            return
        if self._playback_frame == self._frame_count:
            self._set_playback_frame(0)
        self._start_audio()

    def _start_audio(self):
        chunk = self._audio_chunk
        audio_format = QAudioFormat()
        audio_format.setSampleRate(self._sample_rate)
        audio_format.setChannelCount(2)
        audio_format.setSampleFormat(QAudioFormat.SampleFormat.Float)
        device = QMediaDevices.defaultAudioOutput()
        if not device.isFormatSupported(audio_format):
            self.status_label.setText("Audio output does not support this format")
            return

        buffer = QBuffer(self)
        self._audio_buffer = buffer
        buffer.setData(QByteArray(chunk.playback_pcm))
        if (not buffer.open(QIODevice.OpenModeFlag.ReadOnly)
                or not buffer.seek(self._playback_frame * PLAYBACK_FRAME_BYTES)):
            self._release_audio()
            self.status_label.setText("Could not seek playback audio")
            return
        self._playback_start_frame = self._playback_frame
        sink = QAudioSink(device, audio_format, self)
        self._audio_sink = sink
        sink.setVolume(self.volume_slider.value() / 100.0)
        # A delayed state signal from an old sink must not stop a newer seek.
        sink.stateChanged.connect(
            lambda state, current=sink: self._audio_state_changed(current, state),
            Qt.ConnectionType.QueuedConnection,
        )
        sink.start(buffer)
        self._playback_timer.start()
        self.playback_status.setText("Playing")
        if chunk.playback_peak_limited:
            self.status_label.setText("Playing · listening gain reduced to prevent clipping")

    def _volume_changed(self, value: int):
        self.volume_label.setText(f"Volume: {value}%")
        if self._audio_sink is not None:
            self._audio_sink.setVolume(value / 100.0)

    def _audio_state_changed(self, sink, state):
        if sink is not self._audio_sink or sink.state() != state:
            return
        if state == QAudio.State.IdleState:
            self._release_audio()
            self._set_playback_frame(self._frame_count)
        elif state == QAudio.State.StoppedState and sink.error() != QAudio.Error.NoError:
            self._update_playhead()
            self._release_audio()
            self.status_label.setText("Audio playback failed")

    def _release_audio(self):
        was_playing = self._audio_sink is not None
        self._playback_timer.stop()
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
        self.playback_status.setText("Not playing")
        if was_playing and self._audio_chunk is not None:
            self._show_chunk_status(self._audio_chunk)

    def stop_audio(self):
        """Stop and reset when switching candidate, mode or project."""
        self._release_audio()
        self._set_playback_frame(0)

    def closeEvent(self, event):
        self.stop_audio()
        self.partition_ref = None
        self.partition_bar.hide()
        self.closed.emit()
        super().closeEvent(event)

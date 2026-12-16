import numpy as np
import pyqtgraph as pg

from PySide6.QtCore import QRectF, Qt, Signal

from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
)

from src import PlotStyle
from src.SpectrogramData import calculate_spectrogram


class Spectrogram(QWidget):
    """
    Render display-ready spectrogram data.

    Browsing code should calculate spectrograms away from the GUI thread
    and call set_result() on the Qt GUI thread.

    set_buffers() remains as a synchronous compatibility helper for
    older callers, but it should not be used by latency-sensitive GUI
    paths because it performs the FFT in the calling thread.
    """

    seek_requested = Signal(float)

    def __init__(
        self,
        parent=None,
    ):
        super().__init__(parent)

        # ==================================================
        # Plot
        # ==================================================

        self.plot = pg.PlotWidget(background=PlotStyle.PAPER)
        self._band = None
        self._nyquist = None
        self._exposure_db = 0
        self._contrast = 1.0
        self.plot.setMouseEnabled(x=False, y=True)
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.plot.getViewBox().sigRangeChangedManually.connect(self._remember_band)
        PlotStyle.style_axes(self.plot.getPlotItem())
        self.plot.setLabel("bottom", "Time", units="s", color=PlotStyle.TEXT)
        self.plot.setLabel("left", "Frequency", units="Hz", color=PlotStyle.TEXT)

        self.image = pg.ImageItem(
            axisOrder="row-major"
        )

        colourmap = pg.colormap.get(
            "viridis"
        )

        self.image.setLookupTable(
            colourmap.getLookupTable()
        )

        self.plot.addItem(
            self.image
        )

        # Playback is optional: the spectrogram still works without audio.
        self._playback_duration = None
        self._dragging_playhead = False
        self.playhead = pg.InfiniteLine(
            pos=0, angle=90, movable=True,
            pen=pg.mkPen("#ff5555", width=2),
            hoverPen=pg.mkPen("#ffffff", width=3),
        )
        self.playhead.setZValue(10)
        self.plot.addItem(self.playhead, ignoreBounds=True)
        self.playhead.hide()
        self.playhead.sigDragged.connect(self._playhead_dragged)
        self.playhead.sigPositionChangeFinished.connect(self._playhead_released)
        self.plot.scene().sigMouseClicked.connect(self._plot_clicked)

        # ==================================================
        # Layout
        # ==================================================

        layout = QVBoxLayout()

        layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        layout.addWidget(
            self.plot
        )

        self.setLayout(
            layout
        )

    # ======================================================
    # Preferred public interface
    # ======================================================

    def set_result(
        self,
        result,
    ):
        """
        Render an already-calculated SpectrogramResult.

        This method performs only GUI work and is intended to run on
        the Qt GUI thread.
        """

        self.plot.setTitle("Spectrogram", color=PlotStyle.TEXT, size="10pt", bold=True)
        self.image.setImage(
            result.image,
            autoLevels=True,
        )

        self._auto_levels = tuple(map(float, self.image.getLevels()))
        self._apply_levels()

        # ImageItem takes pixel edges. Put DC and the first frame at zero.
        rows, frames = result.image.shape
        bin_hz = result.max_frequency_hz / (rows - 1)
        step = result.frame_step_s
        x = -step / 2 if step else 0
        width = frames * step if step else result.duration_s
        self.image.setRect(QRectF(x, -bin_hz / 2, width, rows * bin_hz))
        if self._nyquist != result.max_frequency_hz:
            self._band = None
        self._nyquist = result.max_frequency_hz
        self._duration = result.duration_s
        self.plot.setLimits(xMin=0, xMax=self._duration, yMin=0, yMax=self._nyquist,
                            minYRange=bin_hz)
        self.plot.setXRange(0, self._duration, padding=0)
        self.plot.setYRange(*(self._band or (0, self._nyquist)), padding=0)

    def set_display_levels(self, exposure_db, contrast):
        self._exposure_db = exposure_db
        self._contrast = contrast
        self._apply_levels()

    def _apply_levels(self):
        if self.image.image is None:
            return
        # Always start from this clip's original dB range, never the last slider position.
        low, high = self._auto_levels
        centre = (low + high) / 2 - self._exposure_db
        radius = (high - low) / (2 * self._contrast)
        self.image.setLevels((centre - radius, centre + radius))

    def _remember_band(self, *_):
        # Keep the same frequency band while stepping through similar clips.
        self._band = tuple(self.plot.viewRange()[1])

    def reset_view(self):
        self._band = None
        if self.image.image is not None:
            self.plot.setRange(xRange=(0, self._duration), yRange=(0, self._nyquist), padding=0)

    def set_playback_duration(self, duration_s):
        """Enable seeking for a playable clip, or disable it with None."""
        self._playback_duration = duration_s if duration_s and duration_s > 0 else None
        self._dragging_playhead = False
        if self._playback_duration is None:
            self.playhead.hide()
            return
        self.playhead.setBounds((0, self._playback_duration))
        self.playhead.setValue(0)
        self.playhead.show()

    def set_playback_position(self, seconds):
        # Do not fight the user's mouse while they are dragging the cursor.
        if self._playback_duration is not None and not self._dragging_playhead:
            self.playhead.setValue(max(0, min(seconds, self._playback_duration)))

    def _playhead_dragged(self, line):
        if self._playback_duration is not None:
            self._dragging_playhead = True

    def _playhead_released(self, line):
        self._dragging_playhead = False
        if self._playback_duration is not None:
            self.seek_requested.emit(float(line.value()))

    def _plot_clicked(self, event):
        if (self._playback_duration is None or event.isAccepted()
                or event.button() != Qt.MouseButton.LeftButton):
            return
        view = self.plot.getViewBox()
        if not view.sceneBoundingRect().contains(event.scenePos()):
            return
        seconds = view.mapSceneToView(event.scenePos()).x()
        self.seek_requested.emit(max(0, min(seconds, self._playback_duration)))
        event.accept()

    # ======================================================
    # Compatibility interface
    # ======================================================

    def set_buffers(
        self,
        buffers,
    ):
        """
        Synchronously calculate and display AudioBuffers.

        Kept for older visualiser code. New interactive browsing code
        should calculate asynchronously and call set_result() instead.
        """

        buffers = list(
            buffers
        )

        if not buffers:
            self.clear()
            return

        waveform, sample_rate = (
            self._combined_waveform(
                buffers
            )
        )

        result = calculate_spectrogram(
            waveform=waveform,
            sample_rate=sample_rate,
        )

        self.set_result(
            result
        )

    @staticmethod
    def _combined_waveform(
        buffers,
    ):
        sample_rate = (
            buffers[0].sample_rate
        )

        for buffer in buffers:

            if buffer.sample_rate != sample_rate:
                raise ValueError(
                    "Spectrogram received buffers "
                    "with different sample rates"
                )

        waveform = np.concatenate(
            [
                buffer.waveform
                for buffer in buffers
            ],
            axis=0,
        )

        return (
            waveform,
            sample_rate,
        )

    # ======================================================
    # Clear
    # ======================================================

    def clear(
        self,
    ):
        self.set_playback_duration(None)
        self.image.clear()
        self.plot.setTitle("Spectrogram", color=PlotStyle.TEXT, size="10pt", bold=True)

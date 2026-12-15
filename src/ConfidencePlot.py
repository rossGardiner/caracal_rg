"""Per-run score distributions and a one-batch review preference."""
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from src import PlotStyle
from src.LearningMetrics import CONFIDENCE_EDGES, confidence_bin


class _RangeView(pg.ViewBox):
    """Select whole histogram bins instead of zooming or panning."""
    selected = Signal(int, int)

    def __init__(self):
        super().__init__(enableMouse=False, enableMenu=False)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _bin(self, point):
        x = self.mapSceneToView(point).x()
        return confidence_bin(max(0., min(1., x)))

    def mouseDragEvent(self, event, axis=None):
        if event.button() == Qt.MouseButton.LeftButton and axis is None:
            event.accept()
            self.selected.emit(self._bin(event.buttonDownScenePos()), self._bin(event.scenePos()))

    def mouseClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            index = self._bin(event.scenePos())
            self.selected.emit(index, index)


class ConfidencePlot(QWidget):
    def __init__(self):
        super().__init__()
        self._classifier_id = None
        self._runs = ()
        self._drawn = ()
        self._selection = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(3)
        bar = QHBoxLayout()
        self.summary = QLabel()
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.clear_button = QPushButton('Clear range')
        self.clear_button.clicked.connect(self.clear_range)
        bar.addWidget(self.summary)
        self.hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        bar.addWidget(self.hint, 1)
        bar.addWidget(self.clear_button)
        layout.addLayout(bar)

        view = _RangeView()
        view.selected.connect(self._select)
        self.plot = pg.PlotWidget(background=PlotStyle.PAPER, viewBox=view)
        self.plot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.plot.setMinimumHeight(135)
        item = self.plot.getPlotItem()
        item.hideButtons()
        item.setMenuEnabled(False)
        item.showGrid(x=True, y=True, alpha=.18)
        PlotStyle.style_axes(item)
        item.setLabel('bottom', 'Target confidence', color=PlotStyle.TEXT)
        item.setLabel('left', 'Eligible chunks (%)', color=PlotStyle.TEXT)
        item.setXRange(0, 1, padding=.021)
        self.plot.setToolTip(
            'Each line shows unlabelled Train chunks eligible for review in that run. '
            'Entropy uses a separate fixed sample.\n'
            'Click or drag to sample randomly from a range first. Find uses current scores. '
            'Train & find uses the new scores. Remaining places use the usual settings.\n'
            'The range includes the lower limit and excludes the upper limit, except at 1.00. '
            'Leaving the tab clears the selection.')
        layout.addWidget(self.plot, 1)
        self.empty = QLabel('Use Find examples with a fitted classifier to see the first distribution.')
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        layout.addWidget(self.empty, 1)
        self.region = pg.LinearRegionItem(movable=False, brush=(233, 153, 35, 45), pen=PlotStyle.AMBER)
        self.region.setZValue(1)
        self.plot.addItem(self.region, ignoreBounds=True)
        self.plot.hide()
        self.clear_range()

    def set_history(self, classifier_id, numbered_history):
        runs = tuple((i, row.confidence_counts) for i, row in numbered_history
                     if any(row.confidence_counts))
        if self._classifier_id != classifier_id or self._runs != runs:
            self._classifier_id = classifier_id
            self._runs = runs
            self.clear_range()
        if self.isVisible():
            self._draw()

    def showEvent(self, event):
        super().showEvent(event)
        self._draw()

    def hideEvent(self, event):
        # A hidden preference must never change Train or Find on another tab.
        self.clear_range()
        super().hideEvent(event)

    def _draw(self):
        if self._drawn == self._runs:
            return
        self._drawn = self._runs
        for curve in self.plot.listDataItems():
            self.plot.removeItem(curve)
        self.empty.setVisible(not self._runs)
        self.plot.setVisible(bool(self._runs))
        if not self._runs:
            self.summary.clear()
            return
        maximum = 0
        for i, (number, counts) in enumerate(self._runs):
            total = sum(counts)
            percent = [100 * n / total for n in counts]
            maximum = max(maximum, max(percent))
            latest = i == len(self._runs) - 1
            # Earlier lines are more opaque. Use a distinct, thicker top line.
            position = i / max(1, len(self._runs) - 1)
            colour = pg.mkColor(PlotStyle.TEAL) if latest else pg.mkColor(
                163 - int(105 * position), 171 - int(32 * position), 197 - int(28 * position))
            colour.setAlphaF(.96 - .20 * position)
            line = self.plot.plot(CONFIDENCE_EDGES, percent, stepMode='center',
                                  pen=pg.mkPen(colour, width=3 if latest else 1.3),
                                  fillLevel=0 if latest else None,
                                  brush=(0, 132, 123, 24) if latest else None)
            line.setZValue(i - len(self._runs))
        self.plot.setYRange(0, maximum * 1.06, padding=0)
        number, counts = self._runs[-1]
        earlier = '<span style="color:#637992">— Earlier runs</span> &nbsp; ' if len(self._runs) > 1 else ''
        self.summary.setText(f'{earlier}<b style="color:{PlotStyle.TEAL}">━ Run {number}</b> · {sum(counts):,} chunks')

    def _select(self, start, end):
        if not self._runs:
            return
        low, high = min(start, end), max(start, end) + 1
        self._selection = range(low, high)
        left, right = CONFIDENCE_EDGES[low], CONFIDENCE_EDGES[high]
        self.region.setRegion((left, right))
        self.region.show()
        number, counts = self._runs[-1]
        matches = sum(counts[low:high])
        self.hint.setText(f'Next batch · {left:.2f}–{right:.2f} first  ({matches:,} in run {number})')
        self.clear_button.setEnabled(True)

    def clear_range(self):
        self._selection = None
        self.region.hide()
        self.clear_button.setEnabled(False)
        self.clear_button.setVisible(bool(self._runs))
        self.hint.setText('Drag across the plot to prioritise a range for the next batch.' if self._runs else '')

    def take_range(self, classifier_id):
        selected = self._selection if self._classifier_id == classifier_id else None
        self.clear_range()
        return selected

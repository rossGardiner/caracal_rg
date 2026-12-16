"""Overlaid score distributions and selection of whole confidence bins."""
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from src import PlotStyle
from src.ConfidenceChunks import ConfidenceChunks
from src.LearningMetrics import CONFIDENCE_EDGES, confidence_bin


class _RangeView(pg.ViewBox):
    """Select whole histogram bins instead of zooming or panning."""
    selected = Signal(int, int, bool, bool)

    def __init__(self):
        super().__init__(enableMouse=False, enableMenu=False)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _bin(self, point):
        x = self.mapSceneToView(point).x()
        return confidence_bin(max(0., min(1., x)))

    def mouseDragEvent(self, event, axis=None):
        if event.button() == Qt.MouseButton.LeftButton and axis is None:
            event.accept()
            if event.isStart():
                self._additive = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            self.selected.emit(self._bin(event.buttonDownScenePos()), self._bin(event.scenePos()),
                               self._additive, event.isStart())

    def mouseClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            index = self._bin(event.scenePos())
            self.selected.emit(index, index,
                               bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier), True)


class ConfidencePlot(QWidget):
    def __init__(self):
        super().__init__()
        self._classifier_id = None
        self._runs = ()
        self._drawn = ()
        self._curves = []
        self._selection = frozenset()
        self._drag_base = frozenset()
        self.regions = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(3)
        bar = QHBoxLayout()
        self.summary = QLabel()
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.clear_button = QPushButton('Clear selection')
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
        self.hover_label = QLabel(self.plot.viewport())
        self.hover_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hover_label.setStyleSheet('background: #17354b; color: white; padding: 4px; border-radius: 3px;')
        self.hover_label.hide()
        self.plot.scene().sigMouseMoved.connect(self._hover)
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
            'Click or drag to select a range. Hold Ctrl to add another range.\n'
            'The lower edge is included. The upper edge is excluded except at 1.00.')
        panels = QHBoxLayout()
        self.empty = QLabel('Click Next round to start your first round.')
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        panels.addWidget(self.plot, 3)
        panels.addWidget(self.empty, 3)
        self.chunks = ConfidenceChunks()
        self.chunks.hide()
        panels.addWidget(self.chunks, 2)
        layout.addLayout(panels, 1)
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

    def _draw(self):
        if self._drawn == self._runs:
            return
        self._drawn = self._runs
        self.hover_label.hide()
        self._curves.clear()
        for curve in self.plot.listDataItems():
            self.plot.removeItem(curve)
        self.chunks.setVisible(bool(self._runs))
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
            line.curve.setClickable(False, width=8)
            self._curves.append((number, line.curve))
        self.plot.setYRange(0, maximum * 1.06, padding=0)
        number, counts = self._runs[-1]
        earlier = '<span style="color:#637992">— Earlier runs</span> &nbsp; ' if len(self._runs) > 1 else ''
        self.summary.setText(f'{earlier}<b style="color:{PlotStyle.TEAL}">━ Run {number}</b> · {sum(counts):,} chunks')

    def leaveEvent(self, event):
        self.hover_label.hide()
        super().leaveEvent(event)

    def _hover(self, scene_pos):
        view = self.plot.getViewBox()
        matches = []
        if view.sceneBoundingRect().contains(scene_pos):
            # Check the actual stepped paths in front-to-back paint order.
            for number, curve in reversed(self._curves):
                if curve.mouseShape().contains(curve.mapFromScene(scene_pos)):
                    matches.append(str(number))
        label = self.hover_label
        if not matches:
            label.hide()
            return
        text = 'Run ' if len(matches) == 1 else 'Runs '
        text += ', '.join(matches[:5])
        if len(matches) > 5:
            text += f' (+{len(matches) - 5})'
        label.setText(text)
        label.adjustSize()
        point = self.plot.mapFromScene(scene_pos)
        width = self.plot.viewport().width()
        label.move(max(0, min(point.x() + 10, width - label.width())),
                   point.y() - label.height() - 8 if point.y() > label.height() + 8 else point.y() + 8)
        label.show()

    @property
    def selected_bins(self):
        return tuple(sorted(self._selection))

    def _select(self, start, end, additive=False, first=True):
        if not self._runs:
            return
        # Keep the original selection fixed throughout a Ctrl-drag, including
        # when the pointer reverses direction before the button is released.
        if first:
            self._drag_base = self._selection if additive else frozenset()
        bins = range(min(start, end), max(start, end) + 1)
        selected = self._drag_base.union(bins)
        if selected != self._selection:
            self._set_bins(selected)

    def clear_range(self):
        self._drag_base = frozenset()
        self._set_bins(frozenset())

    def _set_bins(self, selected):
        self._selection = selected
        # Merge touching or overlapping bins into a single highlight.
        intervals = []
        for i in self.selected_bins:
            if intervals and intervals[-1][1] == i:
                intervals[-1] = (intervals[-1][0], i + 1)
            else:
                intervals.append((i, i + 1))
        while len(self.regions) < len(intervals):
            region = pg.LinearRegionItem(movable=False, brush=(233, 153, 35, 45), pen=PlotStyle.AMBER)
            region.setZValue(1)
            self.plot.addItem(region, ignoreBounds=True)
            self.regions.append(region)
        for i, region in enumerate(self.regions):
            region.setVisible(i < len(intervals))
            if i < len(intervals):
                low, high = intervals[i]
                region.setRegion((CONFIDENCE_EDGES[low], CONFIDENCE_EDGES[high]))
        self.clear_button.setEnabled(bool(selected))
        self.clear_button.setVisible(bool(self._runs))
        if len(intervals) == 1:
            low, high = intervals[0]
            label = f'{CONFIDENCE_EDGES[low]:.2f}–{CONFIDENCE_EDGES[high]:.2f}'
            hint = f'{label} · Ctrl-click to add'
        elif intervals:
            hint = f'{len(intervals)} ranges selected'
        else:
            hint = 'Drag to select · Ctrl-click to add' if self._runs else ''
        self.hint.setText(hint)
        self.chunks.set_range(self.selected_bins)

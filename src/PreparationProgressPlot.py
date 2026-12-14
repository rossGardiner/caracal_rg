"""Read-only preparation coverage chart, using the existing pyqtgraph dependency."""
from time import monotonic

import pyqtgraph as pg
from PySide6.QtWidgets import QSizePolicy

from src import WorkspaceText as Text
from src import PlotStyle
from src.PreparationProgressHistory import PreparationProgressHistory


class PreparationProgressPlot(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent, background=PlotStyle.PAPER)
        self.history = PreparationProgressHistory()
        self.setMinimumHeight(150)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        item = self.getPlotItem()
        item.setMenuEnabled(False)
        item.setMouseEnabled(x=False, y=False)
        item.hideButtons()
        item.showGrid(x=True, y=True, alpha=0.22)
        PlotStyle.style_axes(item)
        for name in ('bottom', 'left'):
            item.getAxis(name).enableAutoSIPrefix(False)
        item.setLabel("bottom", Text.ELAPSED, units="s", color=PlotStyle.TEXT)
        item.setLabel("left", "h", color=PlotStyle.TEXT)
        PlotStyle.add_legend(item, above=True)
        self.prepared_curve = item.plot(name=Text.PREPARED_AUDIO,
                                        pen=pg.mkPen(PlotStyle.TEAL, width=2),
                                        symbol="o", symbolSize=3, antialias=True,
                                        symbolPen=None, symbolBrush=PlotStyle.TEAL)
        self.remaining_curve = item.plot(name=Text.REMAINING_AUDIO,
                                         pen=pg.mkPen(PlotStyle.AMBER, width=2),
                                         symbol="o", symbolSize=3, antialias=True,
                                         symbolPen=None, symbolBrush=PlotStyle.AMBER)
        self._draw()

    def clear_history(self):
        self.history.clear()
        self._draw()

    def begin(self):
        self.history.begin(monotonic())
        self._draw()

    def update_coverage(self, coverage, active):
        if self.history.update(monotonic(), coverage, active):
            self._draw()

    def _draw(self):
        samples = self.history.samples
        times = [sample[0] for sample in samples]
        self.prepared_curve.setData(times, [sample[1] for sample in samples])
        self.remaining_curve.setData(times, [sample[2] for sample in samples])
        self.setXRange(*self.history.x_range, padding=0)
        self.setYRange(0, self.history.total / 3600 if self.history.total else 1,
                       padding=0.04)

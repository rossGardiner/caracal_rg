"""Read-only preparation coverage chart, using the existing pyqtgraph dependency."""
from time import monotonic

import pyqtgraph as pg

from src import GuidedModeText as Text
from src.PreparationProgressHistory import PreparationProgressHistory


class PreparationProgressPlot(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent=parent, background="#162534")
        self.history = PreparationProgressHistory()
        self.setMinimumHeight(200)
        self.setMaximumHeight(260)
        item = self.getPlotItem()
        item.setMenuEnabled(False)
        item.setMouseEnabled(x=False, y=False)
        item.hideButtons()
        item.showGrid(x=True, y=True, alpha=0.18)
        for name in ("bottom", "left"):
            axis = item.getAxis(name)
            axis.enableAutoSIPrefix(False)
            axis.setPen(pg.mkPen("#8395a4"))
            axis.setTextPen(pg.mkPen("#dbe5ed"))
        item.setLabel("bottom", Text.ELAPSED, units="s", color="#dbe5ed")
        item.setLabel("left", "h", color="#dbe5ed")
        item.addLegend(offset=(10, 8))
        self.prepared_curve = item.plot(name=Text.PREPARED_AUDIO,
                                        pen=pg.mkPen("#6bdfcb", width=2),
                                        symbol="o", symbolSize=3,
                                        symbolPen=None, symbolBrush="#6bdfcb")
        self.remaining_curve = item.plot(name=Text.REMAINING_AUDIO,
                                         pen=pg.mkPen("#f2b66d", width=2),
                                         symbol="o", symbolSize=3,
                                         symbolPen=None, symbolBrush="#f2b66d")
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

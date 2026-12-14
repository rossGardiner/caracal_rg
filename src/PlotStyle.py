"""Shared chart colours and layout for the light desktop theme."""
import pyqtgraph as pg


PAPER = '#ffffff'
TEXT = '#43596e'
TEAL = '#00847b'
AMBER = '#b85c13'


def style_axes(item):
    for name in ('bottom', 'left'):
        axis = item.getAxis(name)
        axis.setPen(pg.mkPen('#9eafbd'))
        axis.setTextPen(pg.mkPen(TEXT))


def add_legend(item, *, above=False):
    """Keep the legend outside the measurements, even on short plots."""
    if above:
        item.layout.setContentsMargins(2, 24, 8, 2)
    else:
        item.layout.setContentsMargins(2, 1, 4, 24)
    legend = item.addLegend(offset=None, colCount=2, frame=False, labelTextColor=TEXT)
    legend.layout.setContentsMargins(0, 0, 0, 0)
    legend.setParentItem(item)
    anchor = (.5, 0 if above else 1)
    legend.anchor(anchor, anchor)

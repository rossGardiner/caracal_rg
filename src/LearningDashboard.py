"""One plot and one table of committed learning rounds."""
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QGroupBox, QHeaderView, QSizePolicy, QHBoxLayout,
    QTableWidget, QTableWidgetItem,
)

from src.LearningMetrics import finite_curve_data


def _number(value):
    return '—' if value is None else f'{value:.3f}'


def _plot(title, y_label, x_label='Round'):
    widget = pg.PlotWidget(background='#162534')
    widget.setMinimumHeight(170)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
    item = widget.getPlotItem()
    item.setTitle(title, color='#dbe5ed', size='10pt')
    item.setMenuEnabled(False)
    item.setMouseEnabled(x=False, y=False)
    item.hideButtons()
    item.showGrid(x=True, y=True, alpha=.18)
    for name in ('bottom', 'left'):
        axis = item.getAxis(name)
        axis.enableAutoSIPrefix(False)
        axis.setPen(pg.mkPen('#8395a4'))
        axis.setTextPen(pg.mkPen('#dbe5ed'))
    item.setLabel('bottom', x_label, color='#dbe5ed')
    item.setLabel('left', y_label, color='#dbe5ed')
    item.addLegend(offset=(8, 5))
    return widget


def _curve(widget, name, color):
    return widget.plot(name=name, pen=pg.mkPen(color, width=2), symbol='o',
                       symbolSize=5, symbolPen=None, symbolBrush=color, connect='finite')


def _update_curve(curve, values):
    # Never give ScatterPlotItem NaN coordinates, even when every round is
    # missing a measurement. Cache the series, not the entire review state.
    x, y, connect = finite_curve_data(values)
    key = (tuple(x), tuple(y))
    if getattr(curve, '_learning_data_key', None) == key:
        return
    curve.setData(x, y, connect=connect if x else 'finite')
    curve._learning_data_key = key


def _table(headers, height):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setAlternatingRowColors(True)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
    table.setMinimumHeight(height)
    return table


def _set_row(table, index, values, tooltips=None):
    for column, value in enumerate(values):
        cell = table.item(index, column)
        tooltip = tooltips[column] if tooltips else ''
        if cell is None:
            cell = QTableWidgetItem(str(value))
            cell.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            cell.setToolTip(tooltip)
            table.setItem(index, column, cell)
        else:
            if cell.text() != str(value):
                cell.setText(str(value))
            if cell.toolTip() != tooltip:
                cell.setToolTip(tooltip)


class LearningDashboard(QGroupBox):
    def __init__(self, parent=None):
        super().__init__('Learning progress', parent)
        self._last_key = None
        layout = QHBoxLayout(self)
        self.metrics_plot = _plot('Prediction stability and uncertainty', 'Metric', 'Run')
        self.metrics_plot.setToolTip(
            'Fixed held-out reference pool (automatic random sample or a selected partition). '
            'Kappa compares consecutive runs using a fixed 0.5 decision threshold. '
            'Blank means no comparison, missing references or undefined agreement. '
            'Entropy is normalised binary predictive entropy. Neither measures accuracy.')
        self.kappa_curve = _curve(self.metrics_plot, 'Kappa', '#6bdfcb')
        self.entropy_curve = _curve(self.metrics_plot, 'Entropy', '#f2b66d')
        self.metrics_plot.setYRange(-1, 1, padding=0)
        layout.addWidget(self.metrics_plot, 1)
        self.history = _table(('Run', 'Positive', 'Negative', 'Kappa', 'Entropy'), 170)
        self.history.setToolTip('Counts at run start: positive includes imported chunks; negative includes human labels only. '
                                'Find-only runs are recorded too. Blank metrics are unavailable, not zero.')
        self.history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.history, 1)

    def render(self, model):
        definition = model.selected_classifier
        self.setVisible(definition is not None)
        if definition is None:
            self._last_key = None
            return
        history = definition.learning_history
        key = (definition.classifier_id, tuple(
            (row.timestamp, row.positives, row.negatives, row.imported, row.epochs,
             row.bootstrap, row.kappa, row.entropy, row.evaluation) for row in history),
            dict(model.partitions.evaluation).get(definition.classifier_id))
        if key == self._last_key:
            return
        self._last_key = key
        _update_curve(self.kappa_curve, [row.kappa for row in history])
        _update_curve(self.entropy_curve, [row.entropy for row in history])
        self.metrics_plot.setXRange(.5, max(1.5, len(history) + .5), padding=0)
        validation = key[-1] is not None or any(row.evaluation is not None for row in history)
        headers = ("Run", "Positive", "Negative", "Kappa", "Entropy") + (("Validation F1",) if validation else ())
        self.history.setColumnCount(len(headers))
        self.history.setHorizontalHeaderLabels(headers)
        self.history.setRowCount(len(history))
        for index, row in enumerate(reversed(history)):
            run = f"{len(history) - index} · {'Train' if row.epochs else 'Find'}"
            _set_row(self.history, index, (run, row.positives + row.imported,
                                          row.negatives, _number(row.kappa), _number(row.entropy)),
                     (row.timestamp + (' · Training' if row.epochs else ' · Find only'),
                      f'{row.positives} labelled + {row.imported} imported',
                      f'{row.negatives} human labels; {row.bootstrap} bootstrap negatives used', '', ''))
            if validation:
                result = row.evaluation
                cell = QTableWidgetItem(_number(result.f1 if result else None))
                if result is not None:
                    cell.setToolTip(f'Partition {result.number} — {result.name} ({result.target})\n'
                                    f'Positive: {result.positives}; negative: {result.negatives}\n'
                                    f'True positive: {result.true_positive}; true negative: {result.true_negative}\n'
                                    'Repeated validation is not an independent final test.')
                self.history.setItem(index, 5, cell)

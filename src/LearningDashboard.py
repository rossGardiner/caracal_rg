"""Training diagnostics and independent test recall."""
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QGroupBox, QHeaderView, QSizePolicy, QHBoxLayout,
    QWidget, QPushButton, QVBoxLayout, QTabWidget, QLabel, QComboBox, QTableWidget, QTableWidgetItem,
)

from src.LearningMetrics import finite_curve_data, positive_sets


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


def _update_curve(curve, values, runs=None):
    # Never give ScatterPlotItem NaN coordinates, even when every round is
    # missing a measurement. Cache the series, not the entire review state.
    x, y, connect = finite_curve_data(values)
    if runs is not None:
        x = [runs[i-1] for i in x]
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
        self._catalog = None
        self._history = ()
        self._samples = {}
        self.tabs = QTabWidget()
        self.run_button = QPushButton("Select run…")
        self.run_button.setToolTip("Choose saved weights for Find, detections and further training")
        self.tabs.setCornerWidget(self.run_button)
        self.run_button.hide()
        QVBoxLayout(self).addWidget(self.tabs)
        training = QWidget()
        self.tabs.addTab(training, 'Training')
        layout = QHBoxLayout(training)
        self.metrics_plot = _plot('Prediction stability and uncertainty', 'Metric', 'Run')
        self.metrics_plot.setToolTip(
            'Fixed reference sample. '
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

        page = QWidget()
        self.tabs.addTab(page, 'Test')
        column = QVBoxLayout(page)
        bar = QHBoxLayout()
        bar.addWidget(QLabel('Test partition'))
        self.partition = QComboBox()
        self.partition.setMinimumContentsLength(14)
        self.partition.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        bar.addWidget(self.partition, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        bar.addWidget(self.status, 2)
        column.addLayout(bar)
        panels = QHBoxLayout()
        column.addLayout(panels, 1)
        self.recall_plot = _plot('Recall on labelled positive chunks', 'Recall (%)', 'Run')
        self.recall_plot.setYRange(0, 100, padding=.03)
        self.recall_curve = _curve(self.recall_plot, 'Recall', '#6bdfcb')
        panels.addWidget(self.recall_plot, 1)
        self.results = _table(('Run', 'Recall', 'Detected', 'Missed', 'Cutoff'), 170)
        self.results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.results.setToolTip('Detected counts labelled positives with scores at or above the recorded cutoff.')
        panels.addWidget(self.results, 1)
        self.partition.currentIndexChanged.connect(self._show_test)
        self.tabs.currentChanged.connect(self._show_test)

    def _show_test(self):
        if self.tabs.currentIndex() != 1:
            return
        sample = self._samples.get(self.partition.currentData())
        runs, hits, thresholds = [], [], []
        if sample:
            for number, row in enumerate(self._history, 1):
                if not row.epochs and not row.tests:
                    continue
                metric = next((m for m in row.tests if m.key == sample.key), None)
                runs.append(number)
                hits.append(metric.hits[-1] if metric else None)
                thresholds.append(metric.threshold if metric else None)
        self._display(sample, runs, hits, thresholds)

    def _display(self, sample, runs, hits, thresholds):
        total = len(sample.refs) if sample else 0
        recall = [None if n is None else 100 * n / total for n in hits]
        _update_curve(self.recall_curve, recall, runs)
        self.recall_plot.setXRange(.5, max(1.5, len(self._history) + .5), padding=0)
        self.results.setRowCount(len(hits))
        for i, n in enumerate(reversed(hits)):
            threshold = thresholds[-1-i]
            values = ('—', '—', '—') if n is None else (f'{100*n/total:.1f}%', n, total-n)
            cutoff = '—' if threshold is None else f'{threshold:.2f}'
            number = runs[-1-i]
            action = 'Train' if self._history[number - 1].epochs else 'Find'
            _set_row(self.results, i, (f'{number} · {action}', *values, cutoff))
        if not sample:
            self.status.setText('No Test partitions with labelled positives.')
        elif not hits or thresholds[-1] is None:
            self.status.setText('Train or use Find with a fitted model to measure recall.')
        elif hits[-1] is None:
            self.status.setText('Score unavailable. Check cached embeddings.')
        else:
            self.status.setText(f'{hits[-1]:,} of {total:,} labelled positives detected at ≥ {thresholds[-1]:.2f}')

    def render(self, model):
        definition = model.selected_classifier
        self.setVisible(definition is not None)
        if definition is None:
            self._last_key = None
            return
        history = definition.learning_history
        # Review edits replace the history tuple without changing measured results.
        key = (definition.classifier_id, tuple((r.timestamp, r.epochs, r.tests, r.kappa, r.entropy,
                                               r.positives, r.negatives, r.imported, r.bootstrap)
                                              for r in history))
        if key == self._last_key and model.partitions is self._catalog:
            return
        self._last_key = key
        self._history = history
        if self._catalog is not model.partitions:
            self._catalog = model.partitions
            self._samples = {s.key: s for s in positive_sets(self._catalog.tests)}
            previous = self.partition.currentData()
            self.partition.blockSignals(True)
            self.partition.clear()
            for sample in self._samples.values():
                self.partition.addItem(sample.title, sample.key)
            self.partition.setCurrentIndex(max(0, self.partition.findData(previous)))
            self.partition.blockSignals(False)
        self._show_test()
        _update_curve(self.kappa_curve, [row.kappa for row in history])
        _update_curve(self.entropy_curve, [row.entropy for row in history])
        self.metrics_plot.setXRange(.5, max(1.5, len(history) + .5), padding=0)
        self.history.setRowCount(len(history))
        for index, row in enumerate(reversed(history)):
            run = f"{len(history) - index} · {'Train' if row.epochs else 'Find'}"
            _set_row(self.history, index, (run, row.positives + row.imported,
                                          row.negatives, _number(row.kappa), _number(row.entropy)),
                     (row.timestamp + (' · Training' if row.epochs else ' · Find only'),
                      f'{row.positives} labelled + {row.imported} imported',
                      f'{row.negatives} human labels; {row.bootstrap} bootstrap negatives used', '', ''))

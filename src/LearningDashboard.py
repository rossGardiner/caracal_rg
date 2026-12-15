"""Training diagnostics and independent test recall."""
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QGroupBox, QHeaderView, QSizePolicy, QHBoxLayout,
    QWidget, QVBoxLayout, QTabWidget, QLabel, QComboBox, QTableWidget, QTableWidgetItem,
)

from src import PlotStyle
from src.RunTree import RunTree, run_name
from src.ConfidencePlot import ConfidencePlot
from src.LearningMetrics import finite_curve_data, positive_sets


def _number(value):
    return '—' if value is None else f'{value:.3f}'


def _plot(title, y_label, x_label='Round'):
    widget = pg.PlotWidget(background=PlotStyle.PAPER)
    widget.setMinimumHeight(156)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
    item = widget.getPlotItem()
    item.setTitle(title, color=PlotStyle.TEXT, size='10pt', bold=True)
    item.layout.setRowFixedHeight(0, 24)
    item.setMenuEnabled(False)
    item.setMouseEnabled(x=False, y=False)
    item.hideButtons()
    item.showGrid(x=True, y=True, alpha=.22)
    PlotStyle.style_axes(item)
    for name in ('bottom', 'left'):
        item.getAxis(name).enableAutoSIPrefix(False)
    item.setLabel('bottom', x_label, color=PlotStyle.TEXT)
    item.setLabel('left', y_label, color=PlotStyle.TEXT)
    PlotStyle.add_legend(item)
    return widget


def _curve(widget, name, color):
    return widget.plot(name=name, pen=pg.mkPen(color, width=2), symbol='o', antialias=True,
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


def _table(headers):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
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
        self._numbers = ()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 4, 8, 8)
        outer.addWidget(self.tabs)
        training = QWidget()
        self.tabs.addTab(training, 'Training')
        layout = QHBoxLayout(training)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)
        self.metrics_plot = _plot('Prediction stability and uncertainty', 'Metric', 'Run')
        self.metrics_plot.setToolTip(
            'Fixed reference sample. '
            'Kappa compares consecutive runs using a fixed 0.5 decision threshold. '
            'Blank means no comparison, missing references or undefined agreement. '
            'Entropy is normalised binary predictive entropy. Neither measures accuracy.')
        self.kappa_curve = _curve(self.metrics_plot, 'Kappa', PlotStyle.TEAL)
        self.entropy_curve = _curve(self.metrics_plot, 'Entropy', PlotStyle.AMBER)
        self.metrics_plot.setYRange(-1, 1, padding=0)
        layout.addWidget(self.metrics_plot, 1)
        self.history = _table(('Run', 'Positive', 'Negative', 'Kappa', 'Entropy'))
        self.history.setToolTip('Counts at run start: positive includes imported chunks; negative includes human labels only. '
                                'Find-only runs are recorded too. Blank metrics are unavailable, not zero.')
        layout.addWidget(self.history, 1)

        page = QWidget()
        self.tabs.addTab(page, 'Test')
        column = QVBoxLayout(page)
        column.setContentsMargins(6, 6, 6, 6)
        column.setSpacing(6)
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
        panels.setSpacing(10)
        column.addLayout(panels, 1)
        self.recall_plot = _plot('Recall on labelled positive chunks', 'Recall (%)', 'Run')
        self.recall_plot.setYRange(0, 100, padding=.03)
        self.recall_curve = _curve(self.recall_plot, 'Recall', PlotStyle.TEAL)
        panels.addWidget(self.recall_plot, 1)
        self.results = _table(('Run', 'Recall', 'Detected', 'Missed', 'Cutoff'))
        self.results.setToolTip('Detected counts labelled positives with scores at or above the recorded cutoff.')
        panels.addWidget(self.results, 1)
        self.partition.currentIndexChanged.connect(self._show_test)
        self.tabs.currentChanged.connect(self._show_test)
        self.confidence = ConfidencePlot()
        self.tabs.addTab(self.confidence, 'Confidence')
        self.runs = RunTree()
        self.tabs.addTab(self.runs, 'Runs')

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
            _set_row(self.results, i, (f'{self._numbers[number - 1]} · {action}', *values, cutoff))
        if not sample:
            self.status.setText('No Test partitions with labelled positives.')
        elif not hits or thresholds[-1] is None:
            self.status.setText('Train or use Find with a fitted model to measure recall.')
        elif hits[-1] is None:
            self.status.setText('Score unavailable. Check cached embeddings.')
        else:
            self.status.setText(f'{hits[-1]:,} of {total:,} labelled positives detected at ≥ {thresholds[-1]:.2f}')

    def render(self, model, *, available=()):
        definition = model.selected_classifier
        self.setVisible(definition is not None)
        if definition is None:
            self._last_key = None
            self.confidence.set_history(None, ())
            return
        self.runs.render(definition, available)
        current = definition.current_run
        name = run_name(current) if current or 0 in available else ''
        self.setTitle(f"Learning progress — {name}" if name else "Learning progress")
        numbers = definition.run_path
        history = tuple(definition.learning_history[n - 1] for n in numbers)
        # Review edits replace the history tuple without changing measured results.
        key = (definition.classifier_id, numbers, tuple((r.timestamp, r.epochs, r.tests, r.kappa, r.entropy, r.confidence_counts,
                                               r.positives, r.negatives, r.imported, r.bootstrap)
                                              for r in history))
        if key == self._last_key and model.partitions is self._catalog:
            return
        self._last_key = key
        self._history = history
        self._numbers = numbers
        self.confidence.set_history(definition.classifier_id, zip(numbers, history))
        # Pack the path into consecutive positions, while keeping stable run
        # numbers on both axes and in the tables even after a large rollback.
        stride = max(1, (len(numbers) + 6) // 7)
        ticks = [(i, str(numbers[i - 1])) for i in range(len(numbers), 0, -stride)]
        for graph in (self.metrics_plot, self.recall_plot):
            graph.getAxis('bottom').setTicks([list(reversed(ticks))])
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
            run = f"{numbers[-1-index]} · {'Train' if row.epochs else 'Find'}"
            _set_row(self.history, index, (run, row.positives + row.imported,
                                          row.negatives, _number(row.kappa), _number(row.entropy)),
                     (row.timestamp + (' · Training' if row.epochs else ' · Find only'),
                      f'{row.positives} labelled + {row.imported} imported',
                      f'{row.negatives} human labels; {row.bootstrap} bootstrap negatives used', '', ''))

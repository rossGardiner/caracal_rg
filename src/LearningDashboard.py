"""Training diagnostics and independent test metrics."""
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QGroupBox, QHeaderView, QSizePolicy, QHBoxLayout,
    QWidget, QVBoxLayout, QDoubleSpinBox, QPushButton, QTabWidget, QLabel, QComboBox, QTableWidget, QTableWidgetItem,
)

from src import PlotStyle
from src.RunTree import RunTree, run_name
from src.ConfidencePlot import ConfidencePlot
from src.LearningMetrics import finite_curve_data, evaluation_sets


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
    item.setLimits(yMin=0, yMax=1, minYRange=1, maxYRange=1)
    item.setYRange(0, 1, padding=0)
    item.showGrid(x=True, y=True, alpha=.22)
    PlotStyle.style_axes(item)
    for name in ('bottom', 'left'):
        item.getAxis(name).enableAutoSIPrefix(False)
    item.setLabel('bottom', x_label, color=PlotStyle.TEXT)
    item.setLabel('left', y_label, color=PlotStyle.TEXT)
    PlotStyle.add_legend(item)
    return widget


def _curve(widget, name, color, symbol='o'):
    return widget.plot(name=name, pen=pg.mkPen(color, width=2), symbol=symbol, antialias=True,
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
        self.confidence = ConfidencePlot()
        self.tabs.addTab(self.confidence, 'Confidence')
        self.runs = RunTree()
        training = QWidget()
        self.tabs.addTab(training, 'Train metrics')
        layout = QHBoxLayout(training)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)
        self.metrics_plot = _plot('Prediction stability and uncertainty', 'Metric', 'Run')
        self.metrics_plot.setToolTip(
            'Fixed reference sample. '
            'Kappa compares consecutive runs using a fixed 0.5 decision threshold. '
            'Negative kappa values appear in the table only. Blank means no comparison, missing references or undefined agreement. '
            'Entropy is normalised binary predictive entropy. Neither measures accuracy.')
        self.kappa_curve = _curve(self.metrics_plot, 'Kappa', PlotStyle.TEAL)
        self.entropy_curve = _curve(self.metrics_plot, 'Entropy', PlotStyle.AMBER)
        layout.addWidget(self.metrics_plot, 1)
        self.history = _table(('Run', 'Positive', 'Negative', 'Kappa', 'Entropy'))
        self.history.setToolTip('Counts at run start: positive includes imported chunks; negative includes human labels only. '
                                'Find-only runs are recorded too. Blank metrics are unavailable, not zero.')
        layout.addWidget(self.history, 1)

        self.test_page = QWidget()
        self.tabs.addTab(self.test_page, 'Test metrics')
        self.tabs.addTab(self.runs, 'Runs')
        column = QVBoxLayout(self.test_page)
        column.setContentsMargins(6, 6, 6, 6)
        column.setSpacing(6)
        bar = QHBoxLayout()
        bar.addWidget(QLabel('Test partition'))
        self.partition = QComboBox()
        self.partition.setMinimumContentsLength(14)
        self.partition.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        bar.addWidget(self.partition, 1)
        bar.addWidget(QLabel('Cutoff'))
        self.cutoff = QDoubleSpinBox()
        self.cutoff.setRange(0., 1.)
        self.cutoff.setSingleStep(.01)
        self.cutoff.setValue(.5)
        self.cutoff.setKeyboardTracking(False)
        self.cutoff.setToolTip('Preview this cutoff across runs without changing the model.')
        bar.addWidget(self.cutoff)
        self.restore_cutoff = QPushButton('Use saved')
        self.restore_cutoff.setToolTip('Restore the original cutoff for each run.')
        self._cutoff_override = None
        self.restore_cutoff.setEnabled(False)
        bar.addWidget(self.restore_cutoff)
        self.status = QLabel()
        self.status.setWordWrap(True)
        bar.addWidget(self.status, 2)
        column.addLayout(bar)
        panels = QHBoxLayout()
        panels.setSpacing(10)
        column.addLayout(panels, 1)
        self.recall_plot = _plot('Performance on labelled chunks', 'Score', 'Run')
        self.recall_plot.getPlotItem().legend.setColumnCount(3)
        self.recall_curve = _curve(self.recall_plot, 'Recall', PlotStyle.TEAL)
        self.precision_curve = _curve(self.recall_plot, 'Precision', PlotStyle.AMBER, 't')
        self.specificity_curve = _curve(self.recall_plot, 'Specificity', '#6554bd', 's')
        panels.addWidget(self.recall_plot, 4)
        self.results = _table(('Run', 'Recall', 'Precision', 'Specificity', 'Detected', 'Missed', 'Cutoff'))
        header = self.results.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(header.fontMetrics().horizontalAdvance('99 · Train') + 10)
        self.results.setToolTip('Detected and missed count labelled positives. Precision and specificity '
                                'require explicit absences. A dash means unavailable or undefined.')
        panels.addWidget(self.results, 5)
        self.cutoff.valueChanged.connect(self._preview_cutoff)
        self.restore_cutoff.clicked.connect(self._restore_cutoff)
        self.partition.currentIndexChanged.connect(self._show_test)
        self.tabs.currentChanged.connect(self._show_test)

    def _preview_cutoff(self):
        self._cutoff_override = self.cutoff.value()
        self.restore_cutoff.setEnabled(True)
        self._show_test()

    def _restore_cutoff(self):
        self._cutoff_override = None
        self.restore_cutoff.setEnabled(False)
        self._show_test()

    def _show_test(self):
        if self.tabs.currentWidget() is not self.test_page:
            return
        sample = self._samples.get(self.partition.currentData())
        runs, results = [], []
        cutoff = self._cutoff_override
        unavailable = False
        if sample:
            for number, row in enumerate(self._history, 1):
                if row.epochs or row.tests:
                    runs.append(number)
                    saved = sample.result_for(row)
                    preview = saved.at_cutoff(cutoff) if saved else None
                    unavailable |= saved is not None and preview is None
                    results.append(preview)
        if cutoff is None:
            latest = next((result for result in reversed(results) if result), None)
            self.cutoff.blockSignals(True)
            self.cutoff.setValue(latest.threshold if latest else .5)
            self.cutoff.blockSignals(False)
        self._display(sample, runs, results)
        if unavailable:
            self.status.setText('Older runs only have their saved cutoff. Run Next round for adjustable scores.')

    def _display(self, sample, runs, results):
        for curve, field in ((self.recall_curve, 'recall'), (self.precision_curve, 'precision'),
                             (self.specificity_curve, 'specificity')):
            _update_curve(curve, [getattr(r, field, None) for r in results], runs)
        self.recall_plot.setXRange(.5, max(1.5, len(self._history) + .5), padding=0)
        self.results.setRowCount(len(results))
        for i, result in enumerate(reversed(results)):
            number = runs[-1-i]
            action = 'Train' if self._history[number - 1].epochs else 'Find'
            run = f'{self._numbers[number - 1]} · {action}'
            if result is None:
                _set_row(self.results, i, (run, *('—',) * 6))
                continue
            tp, fp = result.hits[-1], result.false_positives
            counts = ('—', '—') if tp is None else (tp, result.total - tp)
            values = tuple(map(_number, (result.recall, result.precision, result.specificity)))
            tip = ('No confirmed negative scores for this run.' if fp is None else
                   f'False positives: {fp:,} · True negatives: {result.negatives - fp:,}')
            _set_row(self.results, i, (run, *values, *counts, f'{result.threshold:.2f}'), (tip,) * 7)
        latest = results[-1] if results else None
        if not sample:
            message = 'No Test partitions with confirmed labels.'
        elif not latest:
            message = 'Use Next round to measure this test set.'
        elif sample.positives and latest.recall is None:
            message = 'Positive scores unavailable. Check the cached embeddings.'
        elif not sample.negatives:
            message = 'Recall only. Label absent chunks to measure precision and specificity.'
        elif latest.specificity is None:
            message = 'No scores for these negatives. Check embeddings and run Next round.'
        elif not sample.positives:
            message = 'Specificity only. No labelled positives.'
        elif latest.precision is None:
            message = 'No predicted positives at this cutoff. Precision is undefined.'
        else:
            message = (f'{latest.total:,} positives · {latest.negatives:,} negatives · '
                       f'{latest.false_positives:,} false positives')
        self.status.setText(message)

    def render(self, model, *, available=()):
        definition = model.selected_classifier
        self.setVisible(definition is not None)
        if definition is None:
            self._last_key = None
            self.confidence.set_history(None, ())
            return
        if self._last_key is None or self._last_key[0] != definition.classifier_id:
            self._cutoff_override = None
            self.restore_cutoff.setEnabled(False)
        self.runs.render(definition, available)
        current = definition.current_training_run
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
        self.confidence.empty.setText(
            'Click Next round to start your first round.' if not history else
            'Click Review to label random examples, then Next round to train.'
            if not history[-1].confidence_counts else 'No eligible chunks left to review.')
        self.confidence.set_history(definition.classifier_id, zip(numbers, history))
        # Pack the path into consecutive positions, while keeping stable run
        # numbers on both axes and in the tables even after a large rollback.
        stride = max(1, (len(numbers) + 6) // 7)
        ticks = [(i, str(numbers[i - 1])) for i in range(len(numbers), 0, -stride)]
        for graph in (self.metrics_plot, self.recall_plot):
            graph.getAxis('bottom').setTicks([list(reversed(ticks))])
        if self._catalog is not model.partitions:
            self._catalog = model.partitions
            self._samples = {s.key: s for s in evaluation_sets(self._catalog.tests)}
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

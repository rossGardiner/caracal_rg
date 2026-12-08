"""Learning history with optional interactive inspection in the main workflow."""
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QGridLayout, QGroupBox, QHeaderView, QLabel,
    QProgressBar, QPushButton, QSizePolicy, QComboBox, QHBoxLayout, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

from src.LearningMetrics import REASONS, total_review, finite_curve_data


_REASON_NAMES = ('Uncertain', 'Likely positive', 'Random')
_COLORS = ('#f2b66d', '#6bdfcb', '#aebff2')


def _number(value, suffix=''):
    return '—' if value is None else f'{value:.1f}{suffix}'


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
    def __init__(self, parent=None, *, interactive=False, browse=None, imports=None):
        super().__init__('Learning progress', parent)
        self.interactive = interactive
        self._history_snapshot = ()
        self._selected_round = None  # None follows latest
        self._classifier_id = None
        self._last_key = None
        self._last_scan_key = None
        self._last_range_key = None
        layout = QVBoxLayout(self)
        metrics = QGridLayout()
        self.values = []
        self.management_buttons = []
        titles = ('Target sounds', 'Other sounds', 'Imported chunks', 'Training rounds', 'Epochs', 'Label edits') if interactive else ('Positive', 'Negative', 'Imported', 'Training rounds', 'Epochs', 'Label edits')
        for i, title in enumerate(titles):
            if interactive and i < 3:
                value = QPushButton('—')
                value.setToolTip(('Browse target labels', 'Browse other labels', 'Add or manage imported target audio')[i])
                callback = (lambda checked=False: browse(True)) if i == 0 else (lambda checked=False: browse(False)) if i == 1 else (lambda checked=False: imports())
                value.clicked.connect(callback)
                self.management_buttons.append(value)
            else:
                value = QLabel('—')
                value.setAlignment(Qt.AlignmentFlag.AlignCenter)
            value.setStyleSheet('font-size: 19px; font-weight: 600;')
            label = QLabel(title + (" · Browse" if interactive and i < 2 else " · Manage" if interactive and i == 2 else ""))
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # Three columns fit the narrow Advanced Mode dock.
            row, column = divmod(i, 3)
            metrics.addWidget(value, row * 2, column)
            metrics.addWidget(label, row * 2 + 1, column)
            self.values.append(value)
        self.state = QLabel('—')
        self.state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.values[-1].setToolTip("Label additions, removals and corrections since the last recorded round.")
        if not interactive:
            metrics.addWidget(self.state, 4, 0, 1, 3)
        else:
            self.state.setParent(self)
        layout.addLayout(metrics)
        if interactive:
            self.state.hide()
        self.review_progress = QProgressBar()
        self.review_progress.setTextVisible(True)
        self.review_progress.hide()
        self.review_progress.setToolTip('Labelled plus explicitly skipped suggestions; navigation alone does not count.')
        layout.addWidget(self.review_progress)
        if interactive:
            round_row = QHBoxLayout()
            round_row.addWidget(QLabel('Inspect round'))
            self.round_selector = QComboBox()
            self.round_selector.addItem('Latest', None)
            self.round_selector.currentIndexChanged.connect(self._round_chosen)
            round_row.addWidget(self.round_selector, 1)
            layout.addLayout(round_row)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        layout.addWidget(self.tabs)

        overview = QWidget()
        overview_layout = QVBoxLayout(overview)
        overview_layout.setContentsMargins(2, 4, 2, 2)
        self.innovation = _plot('Model innovation', 'Score change (pp)')
        self.innovation.setToolTip('Mean absolute prediction change on fixed reference chunks, in percentage points. Not accuracy. Gaps mean no comparable fitted model or references.')
        self.global_curve = _curve(self.innovation, 'Global', _COLORS[1])
        self.target_curve = _curve(self.innovation, 'Target-enriched', _COLORS[0])
        overview_layout.addWidget(self.innovation)
        self.history = _table(('Round', 'Positive', 'Negative', 'Imported', 'Epochs', 'Label edits', 'Global Δ (pp)',
                               'Target Δ (pp)', 'Likely + yield', 'Reviewed'), 135)
        self.history.setToolTip('Labels are totals at training/selection time. Review outcomes belong to the suggestions generated by that round. Zero epochs = review only.')
        overview_layout.addWidget(self.history)
        self.tabs.addTab(overview, 'History')

        self.yield_plot = _plot('Positive discovery rate', 'Positive yield (%)')
        self.yield_plot.setYRange(0, 100, padding=0)
        self.yield_plot.setToolTip('Confirmed positives divided by positive + negative labels, by selection strategy. Skips excluded. Not overall accuracy or recall.')
        self.yield_curves = [_curve(self.yield_plot, name, color) for name, color in zip(_REASON_NAMES, _COLORS)]
        self.tabs.addTab(self.yield_plot, 'Yield')

        self.score_plot = _plot('Corpus score distribution', 'Chunks (%)', 'Positive score')
        self.score_plot.setToolTip('First and latest completed corpus scans, including labelled chunks. Corpus composition may change between scans.')
        self.score_plot.setXRange(0, 1, padding=0)
        self.score_plot.setYRange(0, 100, padding=0)
        self.first_hist = pg.BarGraphItem(x=[(i + .5) / 10 for i in range(10)], height=[0] * 10, width=.04, brush='#8395a4', pen=None)
        self.latest_hist = pg.BarGraphItem(x=[(i + .5) / 10 for i in range(10)], height=[0] * 10, width=.04, brush='#6bdfcb', pen=None)
        self.score_plot.addItem(self.first_hist)
        self.score_plot.addItem(self.latest_hist)
        self.score_legend = self.score_plot.getPlotItem().legend
        self.score_legend.addItem(self.first_hist, 'First scan')
        self.score_legend.addItem(self.latest_hist, 'Selected scan' if interactive else 'Latest scan')
        self.tabs.addTab(self.score_plot, 'Scores')

        review = QWidget()
        review_layout = QVBoxLayout(review)
        review_layout.setContentsMargins(2, 4, 2, 2)
        self.review_title = QLabel('No review history')
        review_layout.addWidget(self.review_title)
        self.review = _table(('Strategy', 'Positive', 'Negative', 'Skipped', 'Remaining', 'Yield'), 145)
        review_layout.addWidget(self.review)
        self.tabs.addTab(review, 'Review statistics' if interactive else 'Review')
        if interactive:
            self.history.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            self.history.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self.history.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.history.cellClicked.connect(self._history_clicked)
            self.markers = []
            for plot in (self.innovation, self.yield_plot):
                marker = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#dbe5ed', width=1))
                plot.addItem(marker, ignoreBounds=True)
                marker.hide()
                self.markers.append(marker)
            for curve in (self.global_curve, self.target_curve, *self.yield_curves):
                curve.scatter.sigClicked.connect(self._point_clicked)
            self.tabs.setTabText(1, 'Discovery')
            self.innovation.getPlotItem().setTitle('Prediction change', color='#dbe5ed', size='10pt')

    def set_management_enabled(self, enabled):
        for button in self.management_buttons:
            button.setEnabled(enabled)

    def _history_clicked(self, row, _column):
        self._select_round(len(self._history_snapshot) - row)

    def _point_clicked(self, _scatter, points, *_args):
        if len(points):
            self._select_round(round(points[0].pos().x()))

    def _select_round(self, number):
        index = self.round_selector.findData(number)
        if index >= 0:
            self.round_selector.setCurrentIndex(index)

    def _round_chosen(self, *_):
        self._selected_round = self.round_selector.currentData()
        self._render_inspection()

    def _render_inspection(self):
        history = self._history_snapshot
        number = self._selected_round or len(history)
        selected = history[number - 1] if 1 <= number <= len(history) else None
        self.history.clearSelection()
        if selected is not None:
            self.history.selectRow(len(history) - number)
        for marker in self.markers:
            marker.setVisible(selected is not None)
            if selected is not None:
                marker.setValue(number)
        self._render_details(history, selected_number=number if selected is not None else None)


    def render(self, model):
        definition = model.selected_classifier
        self.setVisible(definition is not None)
        if definition is None:
            self._last_key = None
            return
        history = definition.learning_history
        if self.interactive and definition.classifier_id != self._classifier_id:
            self._classifier_id = definition.classifier_id
            self._selected_round = None
            self._history_snapshot = ()
            self._last_scan_key = None
            self._last_key = None
        # Counts come from persisted human labels, not bootstrap negatives.
        positive = sum(item.label.name == 'POSITIVE' for item in definition.labels)
        negative = len(definition.labels) - positive
        imported = sum(item.count for item in definition.imported_examples)
        key = (definition.classifier_id, history, positive, negative, imported,
               definition.weights_stale, definition.learning_label_edits, bool(model.review_queue), model.round_running)
        if key == self._last_key:
            return
        self._last_key = key
        for label, value in zip(self.values, (positive, negative, imported,
                                             sum(row.epochs > 0 for row in history),
                                             sum(row.epochs for row in history), definition.learning_label_edits)):
            label.setText(f'{value:,}')
        self.state.setText('Working…' if model.round_running else
                           'Retrain' if definition.weights_stale else '')
        self.state.setVisible(not self.interactive and (model.round_running or definition.weights_stale))
        self.state.setToolTip('Saved weights do not include the latest training changes.' if definition.weights_stale else '')
        for curve, attribute in ((self.global_curve, 'innovation'), (self.target_curve, 'target_innovation')):
            _update_curve(curve, [getattr(row, attribute) for row in history])
        high = min(100., max(5., *(value * 1.08 for row in history for value in
                                 (row.innovation, row.target_innovation) if value is not None), 0.))
        range_key = (len(history), high)
        if range_key != self._last_range_key:
            self.innovation.setXRange(.5, max(1.5, len(history) + .5), padding=0)
            self.innovation.setYRange(0, high, padding=0)
            self.yield_plot.setXRange(.5, max(1.5, len(history) + .5), padding=0)
            self._last_range_key = range_key
        for index, curve in enumerate(self.yield_curves):
            _update_curve(curve, [row.review[index].yield_percent for row in history])
        self.history.setRowCount(len(history))
        for i, row in enumerate(reversed(history)):
            number = len(history) - i
            total = total_review(row.review)
            likely = row.review[1]
            _set_row(self.history, i, (number, row.positives, row.negatives, row.imported, row.epochs, row.label_edits,
                                      _number(row.innovation), _number(row.target_innovation),
                                      _number(likely.yield_percent, '%'),
                                      f'{total.labelled + total.skipped}/{total.total}' if total.total else '—'),
                     (row.timestamp, '', '', '', f'{row.bootstrap} bootstrap negatives', 'Additions, removals and corrections since previous round', '', '',
                      f'{likely.positive}/{likely.labelled} labelled suggestions positive', ''))
        if self.interactive:
            previous_length = len(self._history_snapshot)
            self._history_snapshot = history
            if previous_length != len(history) or self.round_selector.count() != len(history) + 1 or self.round_selector.currentData() != self._selected_round:
                self.round_selector.blockSignals(True)
                self.round_selector.clear()
                self.round_selector.addItem('Latest round', None)
                for number in range(len(history), 0, -1):
                    self.round_selector.addItem(f'Round {number}', number)
                index = self.round_selector.findData(self._selected_round)
                self.round_selector.setCurrentIndex(max(0, index))
                self._selected_round = self.round_selector.currentData()
                self.round_selector.blockSignals(False)
            self._render_inspection()
        else:
            self._render_details(history, current_queue=bool(model.review_queue))

    def _render_details(self, history, *, selected_number=None, current_queue=False):
        scans = [(i + 1, row.histogram) for i, row in enumerate(history) if sum(row.histogram)]
        if self.interactive and selected_number is not None:
            scans = [entry for entry in scans if entry[0] <= selected_number]
            # Do not silently substitute another round if the selected one had no scan.
            if not scans or scans[-1][0] != selected_number:
                scans = []
        scan_key = tuple(scans)
        if scan_key != self._last_scan_key:
            for bar, scan, offset in ((self.first_hist, scans[0] if len(scans) > 1 else None, -.021),
                                      (self.latest_hist, scans[-1] if scans else None, .021 if len(scans) > 1 else 0.)):
                bar.setVisible(scan is not None)
                if scan:
                    number, counts = scan
                    n = sum(counts)
                    bar.setOpts(x=[(i + .5) / len(counts) + offset for i in range(len(counts))],
                                height=[100 * count / n for count in counts])
            self.score_plot.getPlotItem().setTitle(
                f'Corpus scores · rounds {scans[0][0]} / {scans[-1][0]}' if len(scans) > 1 else
                f'Corpus scores · round {scans[0][0]}' if scans else 'Corpus scores', color='#dbe5ed', size='10pt')
            self.score_plot.setToolTip('All scored chunks; percentages normalised per scan. ' +
                                       ('First: round %d (%s chunks); compared: round %d (%s chunks).' %
                                        (scans[0][0], f'{sum(scans[0][1]):,}', scans[-1][0], f'{sum(scans[-1][1]):,}')
                                        if scans else 'No completed scans.'))
            self._last_scan_key = scan_key
        last_review = next(((i, row) for i, row in reversed(list(enumerate(history, 1)))
                            if total_review(row.review).total), None)
        if self.interactive:
            last_review = ((selected_number, history[selected_number - 1])
                           if selected_number and total_review(history[selected_number - 1].review).total else None)
        if last_review is None:
            self.review_title.setText('No review history')
            self.review.setRowCount(0)
            self.review_progress.hide()
        else:
            number, row = last_review
            total = total_review(row.review)
            current = current_queue and number == len(history)
            self.review_title.setText(f'Round {number} · ' + ('Review outcomes' if self.interactive else 'Current review' if current else 'Saved review'))
            self.review_progress.show()
            self.review_progress.setRange(0, total.total)
            self.review_progress.setValue(total.labelled + total.skipped)
            self.review_progress.setFormat(('Reviewed' if self.interactive else 'Review' if current else 'Last review') + '  %v / %m')
            self.review.setRowCount(len(REASONS) + 1)
            for i, (name, counts) in enumerate(zip((*_REASON_NAMES, 'Total'), (*row.review, total))):
                _set_row(self.review, i, (name, counts.positive, counts.negative, counts.skipped,
                                         counts.remaining, _number(counts.yield_percent, '%')))

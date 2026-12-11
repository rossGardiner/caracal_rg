"""The learning dashboard contains only a chart and a run history table."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip('PySide6')
pg = pytest.importorskip('pyqtgraph')
from PySide6.QtWidgets import QHBoxLayout, QTableWidget
from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.LearningDashboard import LearningDashboard
from src.LearningMetrics import LearningRound


def test_side_by_side_metrics_and_history(qapp):
    dashboard = LearningDashboard()
    try:
        assert isinstance(dashboard.layout(), QHBoxLayout)
        assert dashboard.layout().count() == 2
        assert isinstance(dashboard.layout().itemAt(0).widget(), pg.PlotWidget)
        assert isinstance(dashboard.layout().itemAt(1).widget(), QTableWidget)
        definition = replace(ActiveLearningClassifierDefinition.create('Lion'), learning_history=(
            LearningRound('first', 3, 7, 1, 5, entropy=.8),
            LearningRound('second', 5, 11, 1, 5, kappa=-.2, entropy=.4),
            LearningRound('third', 5, 11, 1, 0, kappa=1., entropy=.4),
        ))
        dashboard.render(SimpleNamespace(selected_classifier=definition))
        table = dashboard.history
        assert table.columnCount() == 5
        assert table.rowCount() == 3
        assert [table.item(0, i).text() for i in range(5)] == ['3 · Find', '6', '11', '1.000', '0.400']
        assert table.item(2, 3).text() == '—'
        assert list(dashboard.kappa_curve.xData) == [2, 3]
        assert list(dashboard.entropy_curve.xData) == [1, 2, 3]
        assert dashboard.metrics_plot.viewRange()[1] == [-1, 1]
        dashboard.render(SimpleNamespace(selected_classifier=ActiveLearningClassifierDefinition.create('Other')))
        assert table.rowCount() == 0
    finally:
        dashboard.close()

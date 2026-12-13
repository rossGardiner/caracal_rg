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
from src.Partitions import PartitionCatalog


def test_side_by_side_metrics_and_history(qapp):
    dashboard = LearningDashboard()
    try:
        assert isinstance(dashboard.tabs.widget(0).layout(), QHBoxLayout)
        assert dashboard.tabs.widget(0).layout().count() == 2
        assert isinstance(dashboard.tabs.widget(0).layout().itemAt(0).widget(), pg.PlotWidget)
        assert isinstance(dashboard.tabs.widget(0).layout().itemAt(1).widget(), QTableWidget)
        definition = replace(ActiveLearningClassifierDefinition.create('Lion'), learning_history=(
            LearningRound('first', 3, 7, 1, 5, entropy=.8),
            LearningRound('second', 5, 11, 1, 5, kappa=-.2, entropy=.4),
            LearningRound('third', 5, 11, 1, 0, kappa=1., entropy=.4),
        ))
        dashboard.render(SimpleNamespace(partitions=PartitionCatalog(), selected_classifier=definition))
        table = dashboard.history
        assert table.columnCount() == 5
        assert table.rowCount() == 3
        assert [table.item(0, i).text() for i in range(5)] == ['3 · Find', '6', '11', '1.000', '0.400']
        assert table.item(2, 3).text() == '—'
        assert list(dashboard.kappa_curve.xData) == [2, 3]
        assert list(dashboard.entropy_curve.xData) == [1, 2, 3]
        assert dashboard.metrics_plot.viewRange()[1] == [-1, 1]
        dashboard.render(SimpleNamespace(partitions=PartitionCatalog(), selected_classifier=ActiveLearningClassifierDefinition.create('Other')))
        assert table.rowCount() == 0
    finally:
        dashboard.close()


def test_switch_test_partition_and_show_final_scores(qapp):
    from src.LearningMetrics import EpochRecall, positive_sets
    from src.EmbeddingCorpus import EmbeddingSpaceKey
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    ctx = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5),
                          packets={'a': SimpleNamespace(audio_content_id='audio', duration=25, audio_paths=['/a.wav'])})
    catalog = PartitionCatalog()
    for i, name in enumerate(('Lion', 'Leopard')):
        catalog = catalog.create(ctx, name, start=10*i, end=10*i+10)
        part = catalog.get(i+1)
        catalog = catalog.replace_partition(part.label(part.refs, name, 'present'))
    a, b = positive_sets(catalog.tests)
    row = LearningRound('first', 1, 1, 0, 2, tests=(EpochRecall(a.key, 2, (0, 1)), EpochRecall(b.key, 2, (None, 2))))
    definition = replace(ActiveLearningClassifierDefinition.create('Other'),
                         learning_history=(LearningRound('find', 1, 1, 0, 0), row))
    dashboard = LearningDashboard()
    dashboard.render(SimpleNamespace(partitions=catalog, selected_classifier=definition))
    dashboard.tabs.setCurrentIndex(1)
    table = dashboard.results
    assert table.rowCount() == 1
    assert [table.item(0, i).text() for i in range(4)] == ['2 · Train', '50.0%', '1', '1']
    assert list(dashboard.recall_curve.yData) == [50]
    dashboard.partition.setCurrentIndex(1)
    assert [table.item(0, i).text() for i in range(4)] == ['2 · Train', '100.0%', '2', '0']
    assert list(dashboard.recall_curve.xData) == [2]
    find = LearningRound('next', 1, 1, 0, 0, tests=(EpochRecall(b.key, 2, (1,), .75),))
    updated = replace(definition, learning_history=definition.learning_history + (find,))
    dashboard.render(SimpleNamespace(partitions=catalog, selected_classifier=updated))
    assert [table.item(0, i).text() for i in range(5)] == ['3 · Find', '50.0%', '1', '1', '0.75']
    assert list(dashboard.recall_curve.xData) == [2, 3]
    dashboard.close()


def test_legacy_twenty_epochs_and_changed_labels(qapp):
    from src.LearningMetrics import EpochRecall, positive_sets
    from src.EmbeddingCorpus import EmbeddingSpaceKey
    from src.CanonicalChunkGrid import CanonicalChunkGrid
    ctx = SimpleNamespace(space=EmbeddingSpaceKey('pipeline', 'model'), grid=CanonicalChunkGrid(5),
                          packets={'a': SimpleNamespace(audio_content_id='audio', duration=20, audio_paths=['/a.wav'])})
    catalog = PartitionCatalog().create(ctx, 'Lion', start=0, end=10)
    part = catalog.get(1)
    part = part.label(part.refs, 'Lion', 'present')
    catalog = catalog.replace_partition(part)
    sample, = positive_sets(catalog.tests)
    row = LearningRound('first', 1, 1, 0, 20, tests=(EpochRecall(sample.key, 2, (1,)*19 + (2,)),))
    item = replace(ActiveLearningClassifierDefinition.create('Lion'), learning_history=(row,))
    model = SimpleNamespace(partitions=catalog, selected_classifier=item)
    dashboard = LearningDashboard()
    dashboard.render(model)
    dashboard.tabs.setCurrentIndex(1)
    assert dashboard.results.rowCount() == 1
    assert dashboard.results.item(0, 1).text() == '100.0%'
    assert list(dashboard.recall_curve.yData) == [100]
    model.partitions = catalog.replace_partition(part.label(part.refs[:1], 'Lion', 'absent'))
    dashboard.render(model)
    assert dashboard.results.item(0, 1).text() == "—"
    assert 'Train' in dashboard.status.text()
    dashboard.close()


def test_review_does_not_refresh_recall_and_old_cutoffs_are_preserved(qapp, monkeypatch):
    from src.LearningMetrics import EpochRecall, ReviewCounts
    from unittest.mock import Mock
    row = LearningRound('first', 1, 1, 0, 1, tests=(EpochRecall('key', 2, (1,), .7),))
    model = SimpleNamespace(partitions=PartitionCatalog(), selected_classifier=replace(
        ActiveLearningClassifierDefinition.create('Lion'), learning_history=(row,)))
    dashboard = LearningDashboard()
    dashboard.render(model)
    dashboard._samples = {'key': SimpleNamespace(key='key', refs=(1, 2))}
    dashboard.partition.addItem('Lion', 'key')
    dashboard.tabs.setCurrentIndex(1)
    assert dashboard.results.item(0, 4).text() == '0.70'
    render = Mock(wraps=dashboard._display)
    monkeypatch.setattr(dashboard, '_display', render)
    updated = replace(row, review=(ReviewCounts(positive=1), *row.review[1:]))
    model.selected_classifier = replace(model.selected_classifier, learning_history=(updated,))
    dashboard.render(model)
    render.assert_not_called()
    dashboard.close()


def test_recall_setting_round_trip(qapp):
    from src.ActiveLearningSettingsDialog import ActiveLearningSettingsDialog
    item = ActiveLearningClassifierDefinition.create('Lion')
    dialog = ActiveLearningSettingsDialog(item)
    assert dialog.recall_threshold.value() == .5
    dialog.recall_threshold.setValue(.73)
    dialog.accept()
    params, policy, _ = dialog.parameters
    assert params == item.classifier_parameters
    saved = item.with_parameters(classifier_parameters=params, active_learning_parameters=policy)
    assert type(item).from_dict(saved.to_dict()).active_learning_parameters.recall_threshold == .73
    for invalid in (-.01, 1.1, float('nan')):
        with pytest.raises(ValueError):
            replace(policy, recall_threshold=invalid)

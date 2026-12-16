"""Temporary confidence pages respect the plot's bin boundaries."""
import numpy as np

from src.ConfidenceIndex import ConfidenceIndex
from src.EmbeddingCorpus import EmbeddingRef


def test_confidence_pages_cross_bins_without_losing_endpoints():
    index = ConfidenceIndex()
    rows = [(EmbeddingRef(str(n % 3), n), score)
            for n, score in enumerate((1., .99, .53, float(np.float32(.52)), .51, 0.))]
    try:
        for ref, score in rows:
            index.add(ref, score)
        index.finish()
        assert index.page(range(26, 50), 1, 2) == rows[1:3]
        assert index.page(range(26, 50), 3, 100) == rows[3:4]
        assert index.page(range(26), 0, 100) == rows[4:]
        assert index.page(range(26, 49), 2, 100) == []
        assert index.page(range(50), 0, 100) == rows
    finally:
        index.close()


def test_temporary_storage_failure_does_not_interrupt_scoring(monkeypatch):
    def no_space():
        raise OSError('out of space')

    monkeypatch.setattr('src.ConfidenceIndex.TemporaryFile', no_space)
    scores = ConfidenceIndex()
    scores.add(EmbeddingRef('a', 0), .5)
    scores.add(EmbeddingRef('a', 1), .6)
    assert 'out of space' in scores.finish().error


def test_random_review_draws_only_from_the_union_without_repeats():
    import random
    from src.ConfidenceIndex import ConfidenceRows
    from src.LearningMetrics import confidence_bin

    rows = [(EmbeddingRef('audio', i), score)
            for i, score in enumerate((.12, .13, .36, .65, .65, .65, .95))]
    index = ConfidenceIndex.rebuild(rows)
    try:
        selected = ConfidenceRows(index, [confidence_bin(x) for x in (.12, .65, .13)])
        assert len(selected) == 5
        assert selected.page(2, 3) == [rows[5], rows[0], rows[1]]
        assert selected[3] == rows[0]
        labels = {rows[1][0]: False, rows[4][0]: True}
        expected = {rows[0], rows[3], rows[5]}
        sample = selected.sample(20, labels.get, rng=random.Random(9))
        assert len(sample) == len(expected)
        assert set(sample) == expected
        smaller = selected.sample(2, labels.get, rng=random.Random(9))
        assert len(set(smaller)) == 2 and set(smaller) <= expected
        assert selected.sample(2, lambda ref: False) == ()
    finally:
        index.close()


def test_random_review_handles_mostly_labelled_selections_across_pages():
    import random
    from src.ConfidenceIndex import ConfidenceRows

    index = ConfidenceIndex.rebuild((EmbeddingRef('audio', n), .5) for n in range(10000))
    try:
        rows = ConfidenceRows(index, [25])
        remaining = {9, 5000, 9999}
        sample = rows.sample(20, lambda ref: None if ref.chunk_index in remaining else False,
                             rng=random.Random(1))
        assert len(sample) == 3 and {ref.chunk_index for ref, _ in sample} == remaining
        assert len(set(rows.sample(3000, lambda ref: None, rng=random.Random(1)))) == 3000
    finally:
        index.close()

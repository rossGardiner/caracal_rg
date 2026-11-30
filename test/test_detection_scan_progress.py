"""Scan progress reports reads before a large batch has been scored."""
from threading import Event

import numpy as np
import pytest

from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier, BinaryClassifierParameters
from src.DetectionScanner import DetectionScanner, DetectionScanCancelled
from src.DetectionStore import DetectionStore
from src.EmbeddingCorpus import EmbeddingBatch, EmbeddingCorpus, EmbeddingRef, EmbeddingSpaceKey


class Source:
    def __init__(self, total=6):
        self.total = total

    def estimate_count(self, space):
        return self.total

    def iter_batches(self, space, batch_size, progress_callback=None):
        for start in (0, 3):
            refs = tuple(EmbeddingRef('recording', i) for i in range(start, start + 3))
            if progress_callback:
                for i in range(start + 1, start + 4):
                    progress_callback(i)
            yield EmbeddingBatch(refs, np.ones((3, 2), dtype=np.float32))


def scanner(tmp_path, total=6):
    corpus = EmbeddingCorpus(space=EmbeddingSpaceKey('hash', 'perch'), source=Source(total))
    classifier = BinaryEmbeddingClassifier(BinaryClassifierParameters(epochs=1))
    classifier.fit(np.array([[1, 1]], dtype=np.float32), np.array([[0, 1]], dtype=np.float32))
    store = DetectionStore(tmp_path / 'detections.sqlite3')
    return DetectionScanner(corpus=corpus, classifier=classifier, store=store,
                            classifier_id='lion', batch_size=3)


@pytest.mark.parametrize('total', [6, None, 4])
def test_scan_reports_reads_and_actual_scores(tmp_path, total):
    scan = scanner(tmp_path, total)
    events = []
    run = scan.scan(threshold=0, progress_callback=events.append)
    assert events[0].total_count is None
    assert events[1].total_count == total
    assert any(p.loaded_count == 2 and p.scored_count == 0 for p in events)
    assert any(p.scored_count == 3 and p.detection_count == 3 for p in events)
    assert events[-1].loaded_count == events[-1].scored_count == 6
    assert run.scored_count == run.detection_count == 6


def test_cancel_while_loading_rolls_back(tmp_path):
    scan = scanner(tmp_path)
    cancel = Event()
    def report(p):
        if p.loaded_count == 1:
            cancel.set()
    with pytest.raises(DetectionScanCancelled):
        scan.scan(threshold=0, progress_callback=report, cancel_event=cancel)
    assert scan.store.list_runs() == ()


def test_no_count_needed_without_progress(tmp_path):
    scan = scanner(tmp_path)
    def fail(space):
        raise AssertionError('unnecessary count')
    scan.corpus._source.estimate_count = fail
    assert scan.scan(threshold=0).scored_count == 6

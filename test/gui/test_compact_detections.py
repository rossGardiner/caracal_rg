"""Native widget smoke tests; run with --run-gui."""
import pytest

pytest.importorskip('PySide6')

from src.DetectionsView import DetectionsView


def test_advanced_options_collapsed_and_scan_is_direct(qapp):
    view = DetectionsView()
    try:
        view.resize(1000, 700)
        view.show()
        qapp.processEvents()
        assert view.classifier_combo.isVisible()
        assert view.scan_scope.isVisible()
        assert view.scan_scope.currentText() == "All data"
        assert view.generate_button.geometry().top() <= view.scan_scope.geometry().center().y() <= view.generate_button.geometry().bottom()
        assert view.generate_button.text() == 'Scan'
        assert view.generate_button.isVisible()
        assert view.table.isVisible()
        assert view.count_label.isVisible()
        assert view.run_combo.isVisible()
        assert view.scan_threshold.isVisible()
        assert view.recording_filter.isVisible()
        assert view.export_button.isVisible()
        assert view.next_page_button.isVisible()
        thresholds = []
        view.generate_requested.connect(thresholds.append)
        view.generate_button.setEnabled(True)
        view.generate_button.click()
        assert thresholds == [0.5]
        view.details_toggle.click()
        assert view.run_combo.isVisible()
        assert view.scan_threshold.isVisible()
        assert view.export_button.isVisible()
        view.scan_threshold.setValue(0.8)
        view.details_toggle.click()
        view.generate_button.click()
        assert thresholds == [0.5, 0.8]
        assert view.scan_threshold.isVisible()
        view.set_navigation(1, 601, 0, 4)
        assert view.count_label.text() == '601 detections'
        assert view.next_page_button.isEnabled()
        pages = []
        view.page_requested.connect(pages.append)
        view.next_page_button.click()
        assert pages == [1]
    finally:
        view.close()
        view.deleteLater()


def test_scan_progress_visible_outside_advanced(qapp):
    from src.DetectionScanner import DetectionScanProgress
    view = DetectionsView()
    try:
        view.show()
        assert not view.scan_progress_bar.isVisible()
        view.start_scan_progress()
        assert view.scan_progress_bar.isVisible()
        assert view.scan_progress_bar.maximum() == 0
        assert not view.details_panel.isVisible()
        view.update_scan_progress(DetectionScanProgress(0, 0, 100, 25))
        assert view.scan_progress_bar.value() == 25
        view.update_scan_progress(DetectionScanProgress(80, 12, 100, 100))
        assert view.scan_progress_bar.value() == 99
        view.update_scan_progress(DetectionScanProgress(100, 12, 100, 101))
        assert view.scan_progress_bar.maximum() == 0
        view.finish_scan_progress()
        assert not view.scan_progress_bar.isVisible()
        view.start_scan_progress()
        assert view.scan_progress_bar.maximum() == 0
        view.update_scan_progress(DetectionScanProgress(0, 0, 100, 0))
        assert view.scan_progress_bar.value() == 0
    finally:
        view.close()
        view.deleteLater()

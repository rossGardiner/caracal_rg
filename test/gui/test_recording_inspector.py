"""Qt inventory tree regression."""
import os
import unittest
from src.AudioPacket import AudioPacket
from src.RecordingInspection import inspect_packets


class InspectorGuiTests(unittest.TestCase):
    def test_qt_tree_is_virtual_and_preview_is_read_only(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest('PySide6 unavailable')
        from src.RecordingInspector import RecordingInspector
        app = QApplication.instance() or QApplication([])
        inspector = RecordingInspector()
        packet = AudioPacket(recording_id='a', audio_content_id='content', duration=5,
                             audio_paths=[f'{i}.wav' for i in range(10000)])
        inspector.replace(inspect_packets([packet], identified=True))
        root = inspector.model.index(0, 0)
        self.assertEqual(inspector.model.rowCount(root), 10000)
        child = inspector.model.index(9999, 0, root)
        self.assertEqual(inspector.model.parent(child), root)
        self.assertEqual(inspector.model.data(child), '9999.wav')
        selected = []
        inspector.preview_requested.connect(selected.append)
        inspector.tree.setCurrentIndex(root)
        inspector.set_preview_allowed(True)
        inspector.listen.click()
        self.assertEqual(selected, ['a'])
        inspector.tree.setCurrentIndex(child)
        self.assertFalse(inspector.listen.isEnabled())
        inspector.close()
        app.processEvents()

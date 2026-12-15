"""Run a one-chunk embedding check without blocking the GUI."""
from PySide6.QtCore import QObject, Qt, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from src.ApplicationIcons import icon
from src.ONNXRuntimeDiagnostics import EmbeddingCheck, check_onnx_runtime


class _CheckSignals(QObject):
    done = Signal(str)


class _ProviderCheck(QRunnable):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.signals = _CheckSignals()

    def run(self):
        self.signals.done.emit(check_onnx_runtime(self.config))


class ONNXRuntimeDiagnosticsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Embedding runtime")
        self.setMinimumWidth(360)
        self._job = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(14)
        self.result = QLabel()
        self.result.setWordWrap(True)
        self.result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(self.result)
        buttons = QHBoxLayout()
        self.refresh_button = QPushButton(icon("refresh"), "Refresh")
        self.close_button = QPushButton(icon("close"), "Close")
        buttons.addWidget(self.refresh_button)
        buttons.addStretch()
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self.refresh_button.clicked.connect(self.refresh)
        self.close_button.clicked.connect(self.close)

    def _config(self):
        project = self.parent().project_view if self.parent() else None
        if project is None:
            return EmbeddingCheck.from_pipeline()
        if project.is_busy:
            return None
        return project.embedding_check()

    def refresh(self):
        if self._job is not None:
            return
        config = self._config()
        if config is None:
            self.result.setText("Wait for processing to finish, then refresh.")
            return
        self.refresh_button.setEnabled(False)
        self.result.setText("Testing one silent audio chunk…")
        self._job = _ProviderCheck(config)
        self._job.signals.done.connect(self._finished)
        QThreadPool.globalInstance().start(self._job)

    @Slot(str)
    def _finished(self, result):
        if self._job.config != self._config():
            result = "Refresh to check the current project."
        self._job = None
        self.refresh_button.setEnabled(True)
        self.result.setText(result)

"""The Tools check uses a current, idle project's settings."""
import time
from types import SimpleNamespace

from src.MainWindow import MainWindow
from src import ONNXRuntimeDiagnosticsDialog as module
from src.ONNXRuntimeDiagnostics import EmbeddingCheck


def test_tools_menu_checks_current_project(qapp, monkeypatch):
    calls = []

    def check(config):
        calls.append(config)
        return "Embeddings tested on CPU."

    def wait(dialog):
        deadline = time.monotonic() + 5
        while not dialog.refresh_button.isEnabled() and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(.005)
        assert dialog.result.text() == "Embeddings tested on CPU."

    monkeypatch.setattr(module, "check_onnx_runtime", check)
    window = MainWindow()
    try:
        window.onnx_runtime_diagnostics_action.trigger()
        dialog = window._onnx_runtime_diagnostics_dialog
        assert dialog.isVisible()
        wait(dialog)
        assert calls == [EmbeddingCheck.from_pipeline()]
        dialog.close()
        custom = EmbeddingCheck("custom.onnx", False, 16000, 32000)
        window.project_view = SimpleNamespace(is_busy=True, embedding_check=lambda: custom)
        window.onnx_runtime_diagnostics_action.trigger()
        assert "Wait" in dialog.result.text()
        assert len(calls) == 1
        window.project_view.is_busy = False
        dialog.refresh_button.click()
        wait(dialog)
        assert calls[-1] == custom
    finally:
        window.project_view = None
        window.close()

"""Delayed inline progress for exclusive project archive operations."""
from PySide6.QtCore import QObject, QTimer
from shiboken6 import isValid
from PySide6.QtWidgets import QLabel, QProgressBar, QHBoxLayout, QWidget


class ArchiveProgress(QObject):
    """Block edits immediately; reveal progress only for a noticeable wait.

    The status bar is never modal. The existing project transition/save guards
    still own the operation lifecycle, including close requests.
    """
    def __init__(self, window, message, *, delay_ms=500):
        super().__init__(window)
        self.window = window
        self._closed = False
        self._enabled = [(widget, widget.isEnabled()) for widget in
                         (window.centralWidget(), window.menuBar()) if widget is not None]
        for widget, _ in self._enabled:
            widget.setEnabled(False)
        self.panel = QWidget(window.statusBar())
        layout = QHBoxLayout(self.panel)
        layout.setContentsMargins(4, 0, 4, 0)
        self.label = QLabel(message, self.panel)
        self.bar = QProgressBar(self.panel)
        self.bar.setRange(0, 0)
        self.bar.setMinimumWidth(150)
        layout.addWidget(self.label)
        layout.addWidget(self.bar)
        self.panel.hide()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._reveal)
        self.timer.start(delay_ms)

    def _reveal(self):
        if not self._closed:
            self.window.statusBar().addPermanentWidget(self.panel)
            self.panel.show()

    def update(self, state):
        if self._closed:
            return
        self.label.setText(state.status)
        if not state.total:
            self.bar.setRange(0, 0)
        else:
            self.bar.setRange(0, 1000)
            self.bar.setValue(min(1000, 1000 * state.completed // state.total))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.timer.stop()
        self.window.statusBar().removeWidget(self.panel)
        self.panel.hide()
        self.panel.deleteLater()
        for widget, enabled in self._enabled:
            if isValid(widget):
                widget.setEnabled(enabled)
        self._enabled.clear()

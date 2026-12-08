import signal
from PySide6.QtCore import QTimer
'''
Defines a simple handler method which allows QApplications to periodically check for SIGINT
'''

class QtSignalHandler:
    def __init__(self, app, interval_ms=100):
        self._close_callback = app.quit
        signal.signal(signal.SIGINT, lambda *_: QTimer.singleShot(0, self._close_callback))

        self.timer = QTimer()
        self.timer.timeout.connect(lambda: None)
        self.timer.start(interval_ms)

    def set_close_callback(self, callback):
        self._close_callback = callback

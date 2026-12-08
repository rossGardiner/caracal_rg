"""One shared action strip above the learning dashboard."""
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QPushButton, QVBoxLayout, QLabel
from src.LearningActions import recommended_action


class LearningControls(QGroupBox):
    def __init__(self, *, train, find, review, scan, guided=False, parent=None):
        super().__init__('Controls', parent)
        self.train_button = QPushButton('Train && find examples')
        self.find_button = QPushButton('Find examples')
        self.review_button = QPushButton('Review')
        self.guided = guided
        self.scan_button = QPushButton('Go to detections →' if guided else 'Scan recordings')
        self.train_button.setToolTip('Train using current labels, then select a new review batch.')
        self.find_button.setToolTip('Select a new review batch with existing weights (no training).')
        self.review_button.setToolTip('Open or resume the current review batch.')
        for button, action in ((self.train_button, train), (self.find_button, find),
                               (self.review_button, review), (self.scan_button, scan)):
            button.clicked.connect(action)
            button.setEnabled(False)
        layout = QVBoxLayout(self)
        # Two rows work in the narrow Advanced Mode dock as well as Guided Mode.
        groups = ((self.train_button, self.find_button, self.review_button, self.scan_button),) if guided else ((self.train_button, self.find_button), (self.review_button, self.scan_button))
        for buttons in groups:
            row = QHBoxLayout()
            for button in buttons:
                row.addWidget(button, 1)
            layout.addLayout(row)
        self._last_render = None
        self.status = QLabel('')
        layout.addWidget(self.status)
        if guided:
            self.setStyleSheet('QPushButton[recommended="true"] { background: #246c65; color: white; font-weight: 600; }')

    def render(self, state, *, status='', stale=False, fitted=False, can_navigate=False):
        key = (state, status, stale, fitted, can_navigate)
        if key == self._last_render:
            return
        self._last_render = key
        self.train_button.setEnabled(state.train)
        self.find_button.setEnabled(state.find)
        self.review_button.setEnabled(state.review)
        self.scan_button.setEnabled(state.scan)
        self.scan_button.setToolTip(state.scan_reason)
        self.review_button.setText(f'Review ({state.remaining:,} left)' if state.review else 'Review')
        if self.guided:
            self.train_button.setText('Retrain && find examples' if fitted else 'Train && find examples')
            self.find_button.setText('Find more examples')
            self.review_button.setText(f'Review ({state.remaining:,} left)' if state.remaining else
                                       'Revisit review' if state.review else 'Review sounds')
            self.scan_button.setEnabled(can_navigate)
            self.scan_button.setToolTip('Open detections and configure a scan. ' +
                                       (state.scan_reason if not state.scan else 'Classifier ready to scan.'))
            action = recommended_action(state, stale=stale, fitted=fitted, can_navigate=can_navigate)
            recommended = {'review': self.review_button, 'train': self.train_button,
                           'scan': self.scan_button, 'find': self.find_button}.get(action)
            for button in (self.train_button, self.find_button, self.review_button, self.scan_button):
                highlight = button is recommended
                if button.property('recommended') != highlight:
                    button.setProperty('recommended', highlight)
                    button.style().unpolish(button)
                    button.style().polish(button)
        self.status.setText(status)
        self.status.setVisible(bool(status))

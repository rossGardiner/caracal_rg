"""One shared action strip above the learning dashboard."""
from PySide6.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout
from src.LearningActions import recommended_action


class LearningControls(QGroupBox):
    def __init__(self, *, train, find, review, scan, parent=None):
        super().__init__('Controls', parent)
        self.train_button = QPushButton('Train && find examples')
        self.find_button = QPushButton('Find examples')
        self.review_button = QPushButton('Review')
        self.scan_button = QPushButton('Go to detections →')
        self.train_button.setToolTip('Train using current labels, then select a new review batch.')
        self.find_button.setToolTip('Select a new review batch with existing weights (no training).')
        self.review_button.setToolTip('Open or resume the current review batch.')
        for button, action in ((self.train_button, train), (self.find_button, find),
                               (self.review_button, review), (self.scan_button, scan)):
            button.clicked.connect(action)
            button.setEnabled(False)
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        for button in (self.train_button, self.find_button, self.review_button, self.scan_button):
            row.addWidget(button, 1)
        layout.addLayout(row)
        self.guidance = QLabel()
        self.guidance.setWordWrap(True)
        self.guidance.hide()
        layout.addWidget(self.guidance)
        self._last_render = None
        self.setStyleSheet('QPushButton[recommended="true"] { background: #246c65; color: white; font-weight: 600; }')

    def render(self, state, *, stale=False, fitted=False, can_navigate=False):
        key = (state, stale, fitted, can_navigate)
        if key == self._last_render:
            return
        self._last_render = key
        self.train_button.setEnabled(state.train)
        self.find_button.setEnabled(state.find)
        self.review_button.setEnabled(state.review)
        self.train_button.setText('Retrain && find examples' if fitted else 'Train && find examples')
        self.find_button.setText('Find examples' if state.needs_target else 'Find more examples')
        self.train_button.setToolTip(state.train_reason or 'Train using current labels, then select a new review batch.')
        self.find_button.setToolTip(state.find_reason or 'Select a review batch with existing weights (no training).')
        self.review_button.setText(f'Review ({state.remaining:,} left)' if state.remaining else
                                   'Revisit review' if state.review else 'Review sounds')
        self.scan_button.setEnabled(can_navigate)
        self.scan_button.setText('Go to detections →' if state.scan else 'Browse detections →')
        self.scan_button.setToolTip('Open detections and configure a scan.' if state.scan else
                                   'Browse saved detections. ' + state.scan_reason)
        message = ''
        if state.find and state.needs_target:
            message = ('Review the suggested sounds.' if state.review and state.remaining else
                       'Find and review examples.')
            message += ' Mark at least one sound as a target to enable training.'
            if state.scan:
                message += ' You can also scan now with the starting model.'
        elif state.train and stale:
            message = 'Labels have changed. Retrain before starting a new scan.'
        elif can_navigate and not state.scan:
            message = state.scan_reason
        self.guidance.setText(message)
        self.guidance.setVisible(bool(message))
        action = recommended_action(state, stale=stale, fitted=fitted, can_navigate=can_navigate)
        recommended = {'review': self.review_button, 'train': self.train_button,
                       'scan': self.scan_button, 'find': self.find_button}.get(action)
        for button in (self.train_button, self.find_button, self.review_button, self.scan_button):
            highlight = button is recommended
            if button.property('recommended') != highlight:
                button.setProperty('recommended', highlight)
                button.style().unpolish(button)
                button.style().polish(button)

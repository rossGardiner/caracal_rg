"""Actions shared by the learning progress tabs."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QGroupBox, QLabel, QPushButton, QVBoxLayout

from src.ApplicationIcons import icon


class LearningControls(QGroupBox):
    def __init__(self, *, next_round, review, parent=None):
        super().__init__('Controls', parent)
        self.next_round_button = QPushButton(icon('training'), 'Next round')
        self.next_round_button.clicked.connect(next_round)
        self.review_button = QPushButton(icon('listen'), 'Review')
        self.review_button.clicked.connect(review)
        self.label_status = QLabel()
        self.label_status.setObjectName('labelChanges')
        self.review_status = QLabel()
        self.review_status.setObjectName('labelChanges')
        layout = QVBoxLayout(self)
        row = QGridLayout()
        row.setVerticalSpacing(3)
        for col, (label, button) in enumerate(((self.label_status, self.next_round_button),
                                               (self.review_status, self.review_button))):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            row.setColumnStretch(col, 1)
            row.addWidget(label, 0, col)
            row.addWidget(button, 1, col)
            button.setEnabled(False)
        layout.addLayout(row)
        self._last_render = None

    def render(self, state, *, epochs):
        key = (state, epochs)
        if key == self._last_render:
            return
        self._last_render = key
        button = self.next_round_button
        button.setEnabled(state.next_round is not None)
        duration = f'{epochs} epoch' + ('' if epochs == 1 else 's')
        message = {
            'train': f'Train for {duration} with the current labels and score the recordings.',
            'find': 'Use the current weights to find examples. Mark a target to start training.',
            'random': 'Choose random examples. Mark a target to start training.',
            None: '',
        }[state.next_round]
        button.setToolTip(state.round_reason or message)
        self.label_status.setText(state.label_summary)
        self._highlight(button, self.label_status, 'training', state.label_changes > 0)

    def render_review(self, *, selected, enabled):
        self.review_button.setEnabled(enabled)
        self.review_status.setText('Range selected' if selected else 'Random sample')
        self.review_button.setToolTip('Sample unlabelled chunks from the selected ranges.'
                                      if selected else 'Review random unlabelled training chunks.')
        self._highlight(self.review_button, self.review_status, 'listen', selected)

    @staticmethod
    def _highlight(button, label, image, highlight):
        if button.property('primary') != highlight:
            button.setIcon(icon(image, light=highlight))
        for widget, name in ((button, 'primary'), (label, 'pending')):
            if widget.property(name) != highlight:
                widget.setProperty(name, highlight)
                widget.style().unpolish(widget)
                widget.style().polish(widget)

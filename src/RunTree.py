"""Browse saved runs without changing the model until the user confirms."""
from PySide6.QtCore import Qt, Signal, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from src.ApplicationIcons import icon


def run_name(number):
    return f"Run {number}" if number else "Original model"


def _positions(parents):
    """Keep the first child on its parent's row. Each fork gets a new row."""
    children = {n: [] for n in (0, *parents)}
    for number, parent in parents.items():
        children[parent].append(number)
    stack = [(0, 0)]
    lane = 0
    while stack:
        number, depth = stack.pop()
        yield number, lane, depth
        if not children[number]:
            lane += 1
        stack.extend((child, depth + 1) for child in reversed(children[number]))


class _Diagram(QWidget):
    def __init__(self, definition, available):
        super().__init__()
        self.parents = definition.training_parents
        self.path = self.parents.keys() & set(definition.run_path)
        self.group = QButtonGroup(self)
        grid = QGridLayout(self)
        grid.setSizeConstraint(QLayout.SizeConstraint.SetFixedSize)
        grid.setHorizontalSpacing(36)
        grid.setVerticalSpacing(18)
        self.setStyleSheet("""
            QPushButton { background: white; color: #38526a; border: 1px solid #b4c6d6;
                          padding: 7px 14px; border-radius: 7px; }
            QPushButton[path="true"] { background: #e4f5f2; border-color: #78bdb6; color: #045f58; }
            QPushButton:disabled { background: #f1f4f7; color: #61778b; }
            QPushButton:hover, QPushButton:focus { border-color: #08766f; }
            QPushButton:checked { background: #fff1d9; color: #8c4610; border: 2px solid #c47425; }
            QPushButton[active="true"] { background: #08766f; border-color: #08766f; color: white; }
        """)
        for number, lane, depth in _positions(self.parents):
            active = number == definition.current_training_run
            text = run_name(number)
            if number:
                row = definition.learning_history[number - 1]
                detail = f'{row.epochs} epoch' + ('s' if row.epochs != 1 else '')
            elif number in available:
                detail = 'Imported'
            else:
                text, detail = 'Start', 'Untrained'
            button = QPushButton(text + '\n' + detail + (' · Active' if active else ''))
            button.setProperty('active', active)
            button.setProperty('path', number in self.path)
            button.setCheckable(True)
            button.setEnabled(number in available)
            if number not in available:
                button.setToolTip('No saved weights are available for this step.')
            elif number:
                button.setToolTip(f'{row.timestamp}\n{row.positives + row.imported:,} positive · '
                                  f'{row.negatives:,} negative · {row.epochs} epochs')
            self.group.addButton(button, number)
            grid.addWidget(button, lane, depth)

    def paintEvent(self, event):
        painter = QPainter(self)
        # Draw the active path last so that shared edges keep their highlight.
        for highlighted in (False, True):
            painter.setPen(QPen(QColor('#16857b' if highlighted else '#afbfce'), 2))
            for child, parent in self.parents.items():
                if (child in self.path) != highlighted:
                    continue
                left = self.group.button(parent).geometry()
                right = self.group.button(child).geometry()
                x = (left.right() + right.left()) // 2
                a, b = left.center().y(), right.center().y()
                painter.drawLine(left.right(), a, x, a)
                painter.drawLine(x, a, x, b)
                painter.drawLine(x, b, right.left(), b)
        painter.end()


class RunTree(QWidget):
    requested = Signal(int)

    def __init__(self):
        super().__init__()
        self._key = None
        self._current = None
        self.scroll = QScrollArea()
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.use = QPushButton(icon('switch'), 'Use selected run')
        self.use.setEnabled(False)
        self.use.clicked.connect(lambda: self.requested.emit(self.scroll.widget().group.checkedId()))
        bar = QHBoxLayout()
        bar.addWidget(self.hint, 1)
        bar.addWidget(self.use)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 6)
        layout.addWidget(self.scroll, 1)
        layout.addLayout(bar)

    def render(self, definition, available):
        key = (definition.classifier_id, definition.current_training_run, definition.training_parents,
               frozenset(available))
        if key == self._key:
            return
        self._key = key
        self._current = definition.current_training_run
        graph = _Diagram(definition, available)
        self.scroll.setWidget(graph)
        graph.group.idClicked.connect(self._select)
        self._select(self._current)
        self._reveal_active()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._reveal_active)

    def _reveal_active(self):
        graph = self.scroll.widget()
        if graph is not None:
            self.scroll.ensureWidgetVisible(graph.group.button(self._current))

    def _select(self, number):
        graph = self.scroll.widget()
        self.use.setEnabled(number != self._current)
        if number == self._current:
            self.hint.setText('Choose a saved model for future rounds and detections.'
                              if any(b.isEnabledTo(self) and graph.group.id(b) != number for b in graph.group.buttons())
                              else 'Other runs become selectable when they have saved weights.')
        elif number in graph.parents.values():
            self.hint.setText(f'{run_name(number)} selected. Training from here will start a new branch.')
        else:
            self.hint.setText(f'{run_name(number)} selected. Continue along this branch.')

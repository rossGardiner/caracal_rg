"""Small modal editor for a classifier's existing training/review parameters."""

from threading import Event

from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QPushButton, QTableWidget, QTableWidgetItem, QAbstractItemView, QProgressBar,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.ActiveLearner import ActiveLearningParameters
from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
from src.ApplicationIcons import icon
from src.BinaryEmbeddingClassifier import BinaryClassifierParameters
from src.LatestJobRunner import LatestJobRunner
from src.ImportedPositiveExamples import ImportProblem, MAX_CLASSIFIER_BYTES
from src import ImportedPositiveText as Text


class ActiveLearningSettingsDialog(QDialog):
    """Edit training and candidate-selection settings for one classifier.

    The dialog collects values but never mutates the classifier definition or
    its fitted weights. Persistence and invalidation belong to the controller.
    """

    def __init__(self, definition: ActiveLearningClassifierDefinition, parent=None, *,
                 importer=None, budget=MAX_CLASSIFIER_BYTES, show_imports=False):
        super().__init__(parent)
        self.setWindowTitle(f"Configure classifier — {definition.name}")
        self.setMinimumWidth(440)
        self.resize(560, 510)
        self.setModal(True)
        self.parameters = None
        self.imported_examples = list(definition.imported_examples)
        self._importer = importer
        self._budget = budget
        self._cancel = Event()
        self._job = None
        self._job_id = 0
        self._importing = False

        model = definition.classifier_parameters
        policy = definition.active_learning_parameters
        tabs = self.tabs = QTabWidget()

        training_tab = QWidget()
        training = QFormLayout(training_tab)
        self.hidden_enabled = QCheckBox("Use hidden layer (MLP)")
        self.hidden_enabled.setChecked(model.hidden_dimension is not None)
        self.hidden_dimension = self._integer(model.hidden_dimension or 128, 1, 1000000)
        self.hidden_dimension.setEnabled(self.hidden_enabled.isChecked())
        self.hidden_enabled.toggled.connect(self.hidden_dimension.setEnabled)
        training.addRow("Architecture:", self.hidden_enabled)
        training.addRow("Hidden units:", self.hidden_dimension)
        self.epochs = self._integer(model.epochs, 1, 1000000)
        training.addRow("Epochs:", self.epochs)
        self.recall_threshold = self._decimal(policy.recall_threshold, 0, 1, 2, 0.05)
        self.recall_threshold.setToolTip("Used for recall, precision and specificity from the next round. Earlier results keep their cutoff.")
        training.addRow("Test threshold:", self.recall_threshold)
        self.learning_rate = self._decimal(model.learning_rate, 0.00000001, 10.0, 8, 0.0001)
        training.addRow("Learning rate:", self.learning_rate)
        self.batch_size = self._integer(model.batch_size, 1, 1000000)
        training.addRow("Training batch size:", self.batch_size)
        self.negative_ratio = self._integer(model.negative_to_positive_ratio, 1, 1000000)
        training.addRow("Negatives per positive:", self.negative_ratio)
        self.model_seed = self._integer(model.random_seed, -2147483648, 2147483647)
        training.addRow("Training seed:", self.model_seed)
        self.device = QLineEdit(model.device)
        self.device.setToolTip("PyTorch device, e.g. cpu, cuda or mps (if available)")
        training.addRow("Device:", self.device)
        tabs.addTab(training_tab, "Model training")

        review_tab = QWidget()
        review = QFormLayout(review_tab)
        for form in (training, review):
            form.setContentsMargins(14, 14, 14, 14)
            form.setHorizontalSpacing(16)
            form.setVerticalSpacing(8)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.queue_size = self._integer(policy.review_queue_size, 1, 1000000)
        review.addRow("Review queue size:", self.queue_size)
        help_text = QLabel(
            "Selection fractions are relative weights; they are normalised "
            "automatically. At least one must be greater than zero."
        )
        help_text.setWordWrap(True)
        review.addRow(help_text)
        self.uncertainty_fraction = self._decimal(policy.uncertainty_fraction, 0, 100, 3, 0.05)
        self.positive_fraction = self._decimal(policy.likely_positive_fraction, 0, 100, 3, 0.05)
        self.random_fraction = self._decimal(policy.random_fraction, 0, 100, 3, 0.05)
        review.addRow("Uncertain weight:", self.uncertainty_fraction)
        review.addRow("Likely-positive weight:", self.positive_fraction)
        review.addRow("Random weight:", self.random_fraction)
        self.boundary = self._decimal(policy.uncertainty_decision_boundary, 0, 1, 3, 0.05)
        review.addRow("Decision boundary:", self.boundary)
        self.scoring_batch = self._integer(policy.scoring_batch_size, 1, 1000000)
        review.addRow("Scoring batch size:", self.scoring_batch)
        self.review_seed = self._integer(policy.random_seed, -2147483648, 2147483647)
        review.addRow("Sampling seed:", self.review_seed)
        tabs.addTab(review_tab, "Review selection")

        examples_tab = QWidget()
        examples = QVBoxLayout(examples_tab)
        examples.setContentsMargins(14, 14, 14, 14)
        for text in (Text.HEADING, Text.INTRO, Text.EXPLANATION):
            label = QLabel(text)
            label.setWordWrap(True)
            if text == Text.HEADING:
                label.setStyleSheet("font-weight: 600;")
            examples.addWidget(label)
        self.examples_table = QTableWidget(0, 2)
        self.examples_table.setHorizontalHeaderLabels([Text.FILE, Text.COUNT])
        self.examples_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.examples_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.examples_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.examples_table.setAlternatingRowColors(True)
        self.examples_table.setShowGrid(False)
        header = self.examples_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        examples.addWidget(self.examples_table, 1)
        actions = QHBoxLayout()
        self.import_button = QPushButton(Text.IMPORT)
        self.import_button.setIcon(icon('audio'))
        self.import_button.clicked.connect(self._choose_audio)
        self.remove_button = QPushButton(Text.REMOVE)
        self.remove_button.setIcon(icon('minus'))
        self.remove_button.clicked.connect(self._remove_audio)
        self.cancel_import = QPushButton(Text.CANCEL)
        self.cancel_import.setIcon(icon('close'))
        self.cancel_import.clicked.connect(self._cancel.set)
        for button in (self.import_button, self.remove_button, self.cancel_import):
            actions.addWidget(button)
        actions.addStretch()
        examples.addLayout(actions)
        self.import_count = QLabel()
        examples.addWidget(self.import_count)
        self.import_status = QLabel(Text.BUSY)
        self.import_progress = QProgressBar()
        self.import_progress.setRange(0, 0)
        examples.addWidget(self.import_status)
        examples.addWidget(self.import_progress)
        tabs.addTab(examples_tab, Text.TAB)
        if show_imports:
            tabs.setCurrentWidget(examples_tab)

        note = self.settings_note = QLabel(
            "Settings are saved for this classifier. Changing model training "
            "settings invalidates its fitted weights. Any change clears the "
            "current review queue; prepare the pipeline again to apply it."
        )
        note.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons = buttons
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        layout.addWidget(tabs, 1)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self._refresh_imports()

    def _refresh_imports(self):
        self.examples_table.setRowCount(len(self.imported_examples))
        for row, item in enumerate(self.imported_examples):
            self.examples_table.setItem(row, 0, QTableWidgetItem(item.filename))
            self.examples_table.setItem(row, 1, QTableWidgetItem(str(item.count)))
        self.import_count.setText(Text.TOTAL.format(count=sum(item.count for item in self.imported_examples)))
        self.import_button.setEnabled(not self._importing)
        self.remove_button.setEnabled(not self._importing and bool(self.imported_examples))
        self.cancel_import.setVisible(self._importing)
        self.cancel_import.setEnabled(self._importing)
        self.import_status.setVisible(self._importing)
        self.import_progress.setVisible(self._importing)
        self.buttons.setEnabled(not self._importing)

    def _remove_audio(self):
        rows = {index.row() for index in self.examples_table.selectedIndexes()}
        self.imported_examples = [item for row, item in enumerate(self.imported_examples) if row not in rows]
        self._refresh_imports()

    def _choose_audio(self):
        if self._importer is None:
            QMessageBox.warning(self, Text.HEADING, Text.PIPELINE)
            return
        paths, _ = QFileDialog.getOpenFileNames(self, Text.PICKER, '',
            Text.FILTER + ' (*.wav *.wave *.mp3 *.flac *.ogg *.oga *.opus *.aif *.aiff *.aifc *.au *.snd *.caf *.w64 *.rf64 *.wavex);;*')
        if not paths:
            return
        existing = tuple(self.imported_examples)
        budget = self._budget - sum(len(item.data) for item in existing)
        self._cancel.clear()
        self._importing = True
        self._refresh_imports()
        if self._job is None:
            self._job = LatestJobRunner(name='reference-audio-import', parent=self)
            self._job.ready.connect(self._import_ready)
            self._job.failed.connect(self._import_failed)
        self._job_id += 1
        importer, cancelled = self._importer, self._cancel.is_set
        def run():
            try:
                return importer(paths, existing, budget, cancelled), None
            except ImportProblem as exc:
                return (), exc.code
        self._job.submit(self._job_id, run)

    def _import_ready(self, request, result):
        if request != self._job_id:
            return
        items, problem = result
        self._importing = False
        if not self._cancel.is_set():
            if problem and problem != 'cancel':
                QMessageBox.warning(self, Text.HEADING, Text.ERRORS.get(problem, Text.FAILED))
            elif not problem:
                self.imported_examples.extend(items)
        self._refresh_imports()

    def _import_failed(self, request, message):
        if request != self._job_id:
            return
        self._importing = False
        print(message)
        if not self._cancel.is_set():
            QMessageBox.warning(self, Text.HEADING, Text.FAILED)
        self._refresh_imports()

    def reject(self):
        if self._importing:
            self._cancel.set()
            return
        if self._job is not None:
            self._job.shutdown()
        super().reject()

    @staticmethod
    def _integer(value, minimum, maximum):
        widget = QSpinBox()
        widget.setRange(minimum, maximum)
        widget.setValue(value)
        return widget

    @staticmethod
    def _decimal(value, minimum, maximum, decimals, step):
        widget = QDoubleSpinBox()
        widget.setRange(minimum, maximum)
        widget.setDecimals(decimals)
        widget.setSingleStep(step)
        widget.setValue(value)
        return widget

    def accept(self):
        if self._importing:
            return
        try:
            model = BinaryClassifierParameters(
                hidden_dimension=(
                    self.hidden_dimension.value() if self.hidden_enabled.isChecked()
                    else None
                ),
                epochs=self.epochs.value(),
                learning_rate=self.learning_rate.value(),
                batch_size=self.batch_size.value(),
                negative_to_positive_ratio=self.negative_ratio.value(),
                random_seed=self.model_seed.value(),
                device=self.device.text().strip(),
            )
            policy = ActiveLearningParameters(
                review_queue_size=self.queue_size.value(),
                recall_threshold=self.recall_threshold.value(),
                uncertainty_fraction=self.uncertainty_fraction.value(),
                likely_positive_fraction=self.positive_fraction.value(),
                random_fraction=self.random_fraction.value(),
                uncertainty_decision_boundary=self.boundary.value(),
                scoring_batch_size=self.scoring_batch.value(),
                random_seed=self.review_seed.value(),
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Invalid classifier settings", str(exc))
            return

        self.parameters = (model, policy, tuple(self.imported_examples))
        if self._job is not None:
            self._job.shutdown()
        super().accept()

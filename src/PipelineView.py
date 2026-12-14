"""Optional dialog for editing reusable pipeline definitions."""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.ApplicationIcons import icon
from src.PipelineDefinition import StageDefinition
from src.PipelineFactory import StageType
from src.PipelineRunModel import PipelineRunModel, PipelineRunStatus
from src.ResourcePaths import recording_root


class PipelineView(QDialog):
    """Advanced pipeline definition editor."""

    pipeline_selected = Signal(str)
    new_pipeline_requested = Signal()
    duplicate_pipeline_requested = Signal()
    save_pipeline_requested = Signal()
    delete_pipeline_requested = Signal()
    use_for_project_requested = Signal()
    add_stage_requested = Signal(int)
    edit_stage_requested = Signal(int)
    remove_stage_requested = Signal(int)
    move_stage_up_requested = Signal(int)
    move_stage_down_requested = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Advanced pipeline editor")
        self.resize(620, 235)
        self._selected_stage_index = None
        self._rendered_pipeline_name = None
        self._rendered_stages = None
        self._stages_editable = False
        self._stage_count = 0

        self.pipeline_selector = QComboBox()
        self.pipeline_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.pipeline_selector.setMinimumContentsLength(15)
        self.pipeline_selector.currentTextChanged.connect(
            self.pipeline_selected.emit
        )
        self.use_for_project_button = QPushButton("Use for project")
        self.use_for_project_button.setProperty("primary", True)
        self.use_for_project_button.setIcon(icon("check", light=True))
        self.use_for_project_button.setToolTip(
            "Use this saved compatible pipeline for recording preparation"
        )
        self.use_for_project_button.clicked.connect(
            self.use_for_project_requested.emit
        )
        self.new_pipeline_button = QPushButton("New")
        self.new_pipeline_button.setIcon(icon("plus"))
        self.new_pipeline_button.setToolTip("Create an editable pipeline")
        self.new_pipeline_button.clicked.connect(
            self.new_pipeline_requested.emit
        )
        self.save_pipeline_button = QPushButton("Save")
        self.save_pipeline_button.setIcon(icon("save"))
        self.save_pipeline_button.setToolTip("Save changes to this pipeline")
        self.save_pipeline_button.clicked.connect(
            self.save_pipeline_requested.emit
        )
        self.duplicate_pipeline_button = QPushButton("Duplicate")
        self.duplicate_pipeline_button.setIcon(icon("copy"))
        self.duplicate_pipeline_button.setToolTip(
            "Create an editable copy of the selected pipeline"
        )
        self.duplicate_pipeline_button.clicked.connect(
            self.duplicate_pipeline_requested.emit
        )
        self.delete_pipeline_button = QPushButton("Delete…")
        self.delete_pipeline_button.setIcon(icon("trash"))
        self.delete_pipeline_button.setToolTip(
            "Delete the selected user pipeline (asks for confirmation)"
        )
        self.delete_pipeline_button.clicked.connect(
            self.delete_pipeline_requested.emit
        )

        self.definition_state_value = QLabel()
        self.definition_state_value.setWordWrap(True)
        self.description_value = QLabel()
        self.description_value.setWordWrap(True)

        # Single click SELECTS a stage; double click or Edit opens its editor.
        # This avoids the old hyperlink behaviour that opened the editor when
        # the user merely wanted to select a stage to move or remove it.
        self.stages_list = QListWidget()
        self.stages_list.setToolTip(
            "Select a stage. Double-click to edit; use arrows to reorder."
        )
        self.stages_list.setMinimumHeight(115)
        self.stages_list.currentRowChanged.connect(self._on_stage_selected)
        self.stages_list.itemDoubleClicked.connect(self._on_stage_double_clicked)

        self.add_stage_button = QPushButton("Add")
        self.add_stage_button.setIcon(icon("plus"))
        self.edit_stage_button = QPushButton("Edit")
        self.edit_stage_button.setIcon(icon("edit"))
        self.remove_stage_button = QPushButton("Remove")
        self.remove_stage_button.setIcon(icon("minus"))
        self.move_stage_up_button = QPushButton("↑")
        self.move_stage_down_button = QPushButton("↓")
        self.add_stage_button.setToolTip("Add a stage after the selection")
        self.edit_stage_button.setToolTip("Edit the selected stage")
        self.remove_stage_button.setToolTip("Remove the selected stage")
        self.move_stage_up_button.setToolTip("Move the selected stage up")
        self.move_stage_down_button.setToolTip("Move the selected stage down")
        self.add_stage_button.clicked.connect(self._emit_add_stage)
        self.edit_stage_button.clicked.connect(self._emit_edit_stage)
        self.remove_stage_button.clicked.connect(self._emit_remove_stage)
        self.move_stage_up_button.clicked.connect(self._emit_move_stage_up)
        self.move_stage_down_button.clicked.connect(self._emit_move_stage_down)

        stage_controls = QHBoxLayout()
        stage_controls.addWidget(self.add_stage_button)
        stage_controls.addWidget(self.edit_stage_button)
        stage_controls.addWidget(self.remove_stage_button)
        stage_controls.addStretch(1)
        stage_controls.addWidget(self.move_stage_up_button)
        stage_controls.addWidget(self.move_stage_down_button)

        definition_content = QWidget()
        definition_layout = QVBoxLayout(definition_content)
        definition_layout.setContentsMargins(0, 0, 0, 0)
        details_form = QFormLayout()
        details_form.addRow("Description:", self.description_value)
        definition_layout.addLayout(details_form)
        definition_layout.addWidget(QLabel("Stages (top to bottom):"))
        definition_layout.addWidget(self.stages_list, 1)
        definition_layout.addLayout(stage_controls)
        management = QHBoxLayout()
        management.addWidget(self.duplicate_pipeline_button)
        management.addWidget(self.delete_pipeline_button)
        management.addStretch(1)
        definition_layout.addLayout(management)
        self.details_toggle = self._make_disclosure("Details…", definition_content)

        pipeline_group = QGroupBox("Pipeline")
        pipeline_layout = QVBoxLayout(pipeline_group)
        pipeline_layout.setSpacing(8)
        selector_row = QHBoxLayout()
        selector_row.addWidget(self.pipeline_selector, 1)
        selector_row.addWidget(self.use_for_project_button)
        pipeline_layout.addLayout(selector_row)
        actions_row = QHBoxLayout()
        actions_row.addWidget(self.new_pipeline_button)
        actions_row.addWidget(self.save_pipeline_button)
        actions_row.addWidget(self.definition_state_value, 1)
        actions_row.addWidget(self.details_toggle)
        pipeline_layout.addLayout(actions_row)
        pipeline_layout.addWidget(definition_content, 1)

        self.error_value = QLabel()
        self.error_value.setWordWrap(True)
        self.error_value.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        guidance = QLabel("Save reusable pipeline definitions here. Only compatible embedding pipelines can be used for project preparation. Closing discards unsaved edits.")
        guidance.setWordWrap(True)
        layout.addWidget(guidance)
        layout.addWidget(pipeline_group, 1)
        layout.addWidget(self.error_value)
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)

        def fit_details():
            pipeline_layout.activate()
            layout.activate()
            self.resize(self.width(), layout.heightForWidth(self.width()))
            # Keep Close reachable when expanding near the bottom of a small screen.
            area = self.screen().availableGeometry()
            frame = self.frameGeometry()
            if frame.bottom() > area.bottom():
                self.move(frame.left(), max(area.top(), area.bottom() - frame.height() + 1))

        self.details_toggle.toggled.connect(fit_details)

    @staticmethod
    def _make_disclosure(title: str, content: QWidget) -> QToolButton:
        """Collapsible content with one owner, matching Active Learning."""
        toggle = QToolButton()
        toggle.setText(title)
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        toggle.setAccessibleName(title)
        content.setVisible(False)

        def show_content(expanded: bool):
            toggle.setArrowType(
                Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
            )
            content.setVisible(expanded)

        toggle.toggled.connect(show_content)
        return toggle

    def set_pipeline_names(
        self,
        names: tuple[str, ...],
        selected_name: str,
    ):
        """Render the pipelines made available by the application."""

        self.pipeline_selector.blockSignals(True)
        self.pipeline_selector.clear()
        self.pipeline_selector.addItems(names)
        self.pipeline_selector.setCurrentText(
            selected_name
        )
        self.pipeline_selector.blockSignals(False)

    def ask_pipeline_name(
        self,
        title: str,
        suggested_name: str,
    ) -> str | None:
        """Ask the user for a pipeline name, returning ``None`` on cancel."""

        name, accepted = QInputDialog.getText(
            self,
            title,
            "Pipeline name:",
            QLineEdit.Normal,
            suggested_name,
        )
        if not accepted:
            return None

        name = name.strip()
        return name or None

    def confirm_delete_pipeline(self, name: str) -> bool:
        """Confirm deletion of one user-created pipeline."""

        response = QMessageBox.question(
            self,
            "Delete pipeline",
            f"Delete pipeline {name!r}?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        return response == QMessageBox.Yes

    def choose_stage_type(
        self,
        stage_types: tuple[StageType, ...],
    ) -> str | None:
        """Ask which registered stage type should be added."""

        labels = [stage_type.label for stage_type in stage_types]
        label, accepted = QInputDialog.getItem(
            self,
            "Add pipeline stage",
            "Stage type:",
            labels,
            0,
            False,
        )
        if not accepted:
            return None

        return stage_types[labels.index(label)].stage_type

    def edit_stage(
        self,
        stage: StageDefinition,
        stage_type: StageType,
    ) -> dict | None:
        """Open a generated editor for one stage's registered parameters."""

        dialog = _StageEditorDialog(
            stage=stage,
            stage_type=stage_type,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return None
        return dialog.values()

    def render(self, model: PipelineRunModel):
        """Render the current run model without performing application logic."""

        if model.selected_pipeline != self._rendered_pipeline_name:
            self._selected_stage_index = None
            self._rendered_pipeline_name = model.selected_pipeline
            self._rendered_stages = None

        self.pipeline_selector.blockSignals(True)
        self.pipeline_selector.setCurrentText(model.selected_pipeline)
        self.pipeline_selector.blockSignals(False)

        active = model.status in {
            PipelineRunStatus.STARTING,
            PipelineRunStatus.RUNNING,
            PipelineRunStatus.PAUSED,
            PipelineRunStatus.STOPPING,
        }
        busy = active

        if model.pipeline_editable:
            definition_state = (
                "Unsaved changes" if model.pipeline_dirty else "Saved"
            )
        else:
            definition_state = "Read-only · Duplicate in Details… to edit"
        self.definition_state_value.setText(definition_state)
        self.description_value.setText(model.pipeline_description)
        self._stages_editable = model.pipeline_editable and not busy
        self._stage_count = len(model.pipeline_stages)
        self._render_stages(model.pipeline_stages)
        self.stages_list.setEnabled(not busy)
        self.add_stage_button.setEnabled(self._stages_editable)
        self._update_stage_controls()

        self.error_value.setText(model.error or "")
        self.error_value.setVisible(bool(model.error))

        self.pipeline_selector.setEnabled(not busy)
        self.new_pipeline_button.setEnabled(not busy)
        self.duplicate_pipeline_button.setEnabled(not busy)
        self.save_pipeline_button.setVisible(
            model.pipeline_editable and model.pipeline_dirty
        )
        self.save_pipeline_button.setEnabled(not busy)
        self.delete_pipeline_button.setEnabled(
            not busy and model.pipeline_editable
        )
        self.use_for_project_button.setEnabled(not busy and not model.pipeline_dirty)

    def _render_stages(self, stage_names: tuple[str, ...]):
        # Do not rebuild the
        # stage list unless its labels change. Still synchronise selection after
        # a move, even if two stages happen to have identical display names.
        names = tuple(stage_names)
        if self._selected_stage_index is not None:
            if self._selected_stage_index >= len(names):
                self._selected_stage_index = None
        self.stages_list.blockSignals(True)
        if names != self._rendered_stages:
            self._rendered_stages = names
            self.stages_list.clear()
            self.stages_list.addItems(list(names))
        row = -1 if self._selected_stage_index is None else self._selected_stage_index
        if self.stages_list.currentRow() != row:
            self.stages_list.setCurrentRow(row)
        self.stages_list.blockSignals(False)

    def _on_stage_selected(self, index: int):
        self._selected_stage_index = index if index >= 0 else None
        self._update_stage_controls()

    def _on_stage_double_clicked(self, _item):
        self._emit_edit_stage()

    def _update_stage_controls(self):
        index = self._selected_stage_index
        selected = (
            index is not None and 0 <= index < self._stage_count
        )
        self.edit_stage_button.setEnabled(self._stages_editable and selected)
        self.remove_stage_button.setEnabled(
            self._stages_editable and selected and self._stage_count > 1
        )
        self.move_stage_up_button.setEnabled(
            self._stages_editable and selected and index > 0
        )
        self.move_stage_down_button.setEnabled(
            self._stages_editable and selected and index < self._stage_count - 1
        )

    def _emit_edit_stage(self):
        if self.edit_stage_button.isEnabled():
            self.edit_stage_requested.emit(self._selected_stage_index)

    def _emit_add_stage(self):
        if self.add_stage_button.isEnabled():
            index = self._selected_stage_index
            self.add_stage_requested.emit(-1 if index is None else index)

    def _emit_remove_stage(self):
        if self.remove_stage_button.isEnabled():
            self.remove_stage_requested.emit(self._selected_stage_index)

    def _emit_move_stage_up(self):
        if self.move_stage_up_button.isEnabled():
            index = self._selected_stage_index
            self._selected_stage_index = index - 1
            self.move_stage_up_requested.emit(index)

    def _emit_move_stage_down(self):
        if self.move_stage_down_button.isEnabled():
            index = self._selected_stage_index
            self._selected_stage_index = index + 1
            self.move_stage_down_requested.emit(index)

class _StageEditorDialog(QDialog):
    """Generated editor for the parameter schema of one registered stage."""

    def __init__(
        self,
        stage: StageDefinition,
        stage_type: StageType,
        parent=None,
    ):
        super().__init__(parent)

        self.setWindowTitle(f"Edit {stage_type.label}")
        self.setMinimumWidth(500)
        self._stage_type = stage_type
        self._editors = {}

        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for parameter in stage_type.parameters:
            value = stage.parameters.get(parameter.name, parameter.default)
            editor = self._create_editor(parameter, value)
            self._editors[parameter.name] = editor
            form.addRow(parameter.label + ":", editor)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        if stage_type.stage_type == "generic_audio_source":
            description = QLabel("Load standard audio files. Sampling rates and audio formats are detected automatically.")
            description.setWordWrap(True)
            layout.addWidget(description)
        layout.addLayout(form)
        layout.addWidget(buttons)

    def values(self) -> dict:
        values = {}
        for parameter in self._stage_type.parameters:
            editor = self._editors[parameter.name]

            if parameter.kind == "boolean":
                value = editor.isChecked()
            elif parameter.kind in {"integer", "number"}:
                value = editor.value()
            else:
                line_edit = (
                    editor
                    if isinstance(editor, QLineEdit)
                    else editor.findChild(QLineEdit)
                )
                value = line_edit.text()

            values[parameter.name] = value

        return values

    def accept(self):
        if self._stage_type.stage_type == "caracal_streamer":
            from src.CaracalStreamer import CaracalStreamer

            editor = self._editors["rootpath"].findChild(QLineEdit)
            value = editor.text()
            root = Path(recording_root(value)).expanduser()
            try:
                syslogs, missing = CaracalStreamer.discover_syslogs(str(root))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "CARACAL folder problem", str(exc))
                return

            if not syslogs:
                QMessageBox.warning(
                    self,
                    "No CARACAL syslogs found",
                    f"No syslog.txt found in {root} or its immediate session "
                    "folders. Choose a different folder.",
                )
                return

            if missing:
                names = ", ".join(missing[:10])
                if len(missing) > 10:
                    names += f" (and {len(missing) - 10} more)"
                QMessageBox.warning(
                    self,
                    "Some CARACAL sessions will be skipped",
                    f"{len(missing)} recording folder(s) have no syslog.txt: "
                    f"{names}\n\nThe other {len(syslogs)} session log(s) "
                    "will still be processed.",
                )
        super().accept()

    def _create_editor(self, parameter, value):
        if parameter.kind == "boolean":
            editor = QCheckBox()
            editor.setChecked(bool(value))
            return editor

        if parameter.kind == "integer":
            editor = QSpinBox()
            minimum = (
                int(parameter.minimum)
                if parameter.minimum is not None
                else -2147483648
            )
            editor.setRange(minimum, 2147483647)
            editor.setValue(int(value))
            return editor

        if parameter.kind == "number":
            editor = QDoubleSpinBox()
            minimum = (
                float(parameter.minimum)
                if parameter.minimum is not None
                else -1.0e12
            )
            editor.setRange(minimum, 1.0e12)
            editor.setDecimals(6)
            editor.setValue(float(value))
            return editor

        line_edit = QLineEdit(str(value))
        if parameter.kind not in {"file", "directory", "file_or_directory"}:
            return line_edit

        container = QWidget()
        if parameter.kind == "file_or_directory":
            layout = QVBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(line_edit)
            choices = QHBoxLayout()
            for kind, label in (("audio_file", "Select audio file"),
                                ("audio_directory", "Select audio directory")):
                browse = QPushButton(label)
                browse.setIcon(icon("audio" if kind == "audio_file" else "folder"))
                browse.clicked.connect(
                    lambda checked=False, k=kind, target=line_edit: self._browse_path(k, target)
                )
                choices.addWidget(browse)
            layout.addLayout(choices)
            return container

        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(line_edit, 1)
        browse = QPushButton("Browse…")
        browse.setIcon(icon("folder" if parameter.kind == "directory" else "file"))
        browse.clicked.connect(
            lambda checked=False, kind=parameter.kind, target=line_edit:
                self._browse_path(kind, target)
        )
        layout.addWidget(browse)
        return container

    def _browse_path(self, kind: str, target: QLineEdit):
        if kind in {"directory", "audio_directory"}:
            path = QFileDialog.getExistingDirectory(
                self,
                "Select audio directory" if kind == "audio_directory" else "Choose directory",
                target.text(),
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Select audio file" if kind == "audio_file" else "Choose file",
                target.text(),
            )

        if path:
            target.setText(path)

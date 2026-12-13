"""Controller for the pipeline-management tab."""

from functools import partial
import sys

from PySide6.QtCore import QObject, Signal, Slot

from src.PipelineDefinition import PipelineDefinition, StageDefinition
from src.PipelineFactory import PipelineFactory
from src.PipelineRunner import PipelineRunner
from src.PipelineRunModel import PipelineRunModel, PipelineRunStatus


class PipelineController(QObject):
    """Coordinate preparation and optional pipeline definition editing."""

    operation_state_changed = Signal()
    progress_changed = Signal()
    pipeline_definitions_changed = Signal(object)

    def __init__(
        self,
        model: PipelineRunModel,
        runner: PipelineRunner,
        pipeline_factory: PipelineFactory,
        builtin_pipeline_definitions: tuple[PipelineDefinition, ...],
        user_pipeline_definitions: tuple[PipelineDefinition, ...],
        parent=None,
    ):
        super().__init__(parent)

        self.model = model
        self.view = None
        self.runner = runner
        self.pipeline_factory = pipeline_factory
        if not builtin_pipeline_definitions:
            raise ValueError("At least one built-in pipeline definition is required")

        all_definitions = (
            tuple(builtin_pipeline_definitions)
            + tuple(user_pipeline_definitions)
        )
        self.pipeline_definitions = {
            definition.name: definition.copy()
            for definition in all_definitions
        }
        self._builtin_pipeline_names = {
            definition.name
            for definition in builtin_pipeline_definitions
        }
        self._accepted_user_definitions = {
            definition.name: definition.copy()
            for definition in user_pipeline_definitions
        }
        self._new_pipeline_template = builtin_pipeline_definitions[0].copy()

        if len(self.pipeline_definitions) != len(all_definitions):
            raise ValueError("Pipeline definition names must be unique")

        if set(self.pipeline_definitions) != set(model.available_pipelines):
            raise ValueError(
                "Pipeline definitions must match the model's available pipelines"
            )

        self.runner.prepared.connect(self._on_prepared)
        self.runner.started.connect(self._on_started)
        self.runner.workload_ready.connect(self._on_workload_ready)
        self.runner.coverage_ready.connect(self._on_coverage_ready)
        self.runner.preparation_progress.connect(self._on_preparation_progress)
        self.runner.progress.connect(self._on_progress)
        self.runner.finished.connect(self._on_finished)
        self.runner.stopped.connect(self._on_stopped)
        self.runner.failed.connect(self._on_failed)

        self._apply_selected_definition()
        self._refresh_pipeline_names()
        self.refresh_view()

    def open_editor(self, parent):
        """The optional editor owns no runner; routine preparation is elsewhere."""
        from src.PipelineView import PipelineView
        if self.is_busy or self.view is not None:
            return
        previous = self.model.selected_pipeline
        self.view = PipelineView(parent)
        self.view.pipeline_selected.connect(self.select_pipeline)
        self.view.new_pipeline_requested.connect(self.new_pipeline)
        self.view.duplicate_pipeline_requested.connect(self.duplicate_pipeline)
        self.view.save_pipeline_requested.connect(self.save_pipeline)
        self.view.delete_pipeline_requested.connect(self.delete_pipeline)
        self.view.add_stage_requested.connect(self.add_stage)
        self.view.edit_stage_requested.connect(self.edit_stage)
        self.view.remove_stage_requested.connect(self.remove_stage)
        self.view.move_stage_up_requested.connect(self.move_stage_up)
        self.view.move_stage_down_requested.connect(self.move_stage_down)

        self.view.use_for_project_requested.connect(self.use_for_project)
        self._refresh_pipeline_names()
        self.refresh_view()
        try:
            self.view.exec()
        finally:
            dialog, self.view = self.view, None
            dialog.deleteLater()
            # Only saved templates are authoritative outside the editor. An
            # unfinished experimental graph must never become project state.
            definitions = {name: value for name, value in self.pipeline_definitions.items()
                           if name in self._builtin_pipeline_names}
            definitions.update({name: value.copy() for name, value in self._accepted_user_definitions.items()})
            changed = definitions != self.pipeline_definitions
            self.pipeline_definitions = definitions
            self.model.set_available_pipelines(tuple(definitions))
            if changed:
                self._emit_pipeline_definitions_changed()
            self.select_pipeline(self.GUIDED_PIPELINE_NAME if self.GUIDED_PIPELINE_NAME in self.pipeline_definitions
                                 else previous if previous in self.pipeline_definitions else next(iter(self.pipeline_definitions)))

    @Slot()
    def use_for_project(self):
        """Activate a saved compatible template without changing the audio source."""
        from PySide6.QtWidgets import QMessageBox
        template = self._selected_definition()
        current = self.pipeline_definitions.get(self.GUIDED_PIPELINE_NAME)
        if current is None:
            self._show_model_error("Select recordings and continue to preparation first.")
            return
        if self._selected_pipeline_is_dirty():
            self._show_model_error("Save this pipeline before using it.")
            return
        from src.PipelineDefinitions import project_pipeline_from_template
        try:
            replacement = project_pipeline_from_template(template, current)
            self.pipeline_factory.validate_definition(replacement)
            cache_paths = [stage.parameters.get('cache_directory', 'cache/embeddings')
                           for stage in replacement.stages if stage.stage_type in
                           ('embedding_cache_loader', 'embedding_cache_saver')]
            if len(set(cache_paths)) != 1:
                raise ValueError('Embedding database locations must match')
            if replacement != current and QMessageBox.question(
                    self.view, "Change project pipeline?",
                    "Changing preprocessing or the embedding model may require preparing audio again and may make classifiers incompatible. Continue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            self._accept_definition(replacement)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self._show_model_error(f"Cannot use pipeline for this project: {exc}")
            return
        self.pipeline_definitions[replacement.name] = replacement
        self._reset_run_state()
        self.model.status = PipelineRunStatus.IDLE
        self.model.error = None
        self.select_pipeline(replacement.name)
        self._emit_pipeline_definitions_changed()
        self.view.accept()

    @Slot(str)
    def select_pipeline(self, name: str):
        """Record the selected pipeline definition while no run is active."""

        if self.is_busy:
            return

        self.model.select_pipeline(name)
        self._apply_selected_definition()
        self.refresh_view()

    GUIDED_PIPELINE_NAME = "Guided embedding pipeline"

    def set_embedding_database(self, location):
        """Change only the storage locator, never the processing identity."""
        if self.is_busy:
            raise RuntimeError('Wait for the current pipeline operation to finish')
        current = self.pipeline_definitions.get(self.GUIDED_PIPELINE_NAME)
        if current is None:
            raise ValueError('Select recordings first')
        replacement = current.copy()
        for stage in replacement.stages:
            if stage.stage_type in ('embedding_cache_loader', 'embedding_cache_saver'):
                stage.parameters['cache_directory'] = str(location)
        self.pipeline_factory.validate_definition(replacement)
        self._accept_definition(replacement)
        self.pipeline_definitions[replacement.name] = replacement
        self._reset_run_state()
        self.model.status = PipelineRunStatus.IDLE
        self.model.error = None
        self.select_pipeline(replacement.name)
        self._emit_pipeline_definitions_changed()

    def configure_guided_pipeline(self, data_root: str, model_path: str, *,
                                  source_kind="caracal_streamer") -> str:
        """Accept a conventional embedding pipeline for the project.

        The definition is a project-owned copy of the built-in template.  No
        alternative runtime, worker, cache, or stage implementation is created.
        Saving is atomic with respect to the controller's in-memory state.
        """
        if self.is_busy:
            raise RuntimeError("Wait for the current pipeline operation to finish")
        data_root = str(data_root).strip()
        model_path = str(model_path).strip()
        if not data_root or not model_path:
            raise ValueError("Select both a recording source and an embedding model")

        from src.PipelineDefinitions import canonical_stage_sequence, with_recording_source
        template = self._new_pipeline_template
        # Do not overwrite an unrelated user pipeline that happens to have
        # chosen the reserved project pipeline name.
        existing = self.pipeline_definitions.get(self.GUIDED_PIPELINE_NAME)
        if existing is not None and (
            existing.name in self._builtin_pipeline_names
            or not canonical_stage_sequence(existing)
        ):
            raise ValueError("A different pipeline already uses the project pipeline name")

        # Keep custom preprocessing parameters when changing recording inputs.
        source = existing if existing is not None else template
        recursive = (source.stages[0].parameters.get('recursive', False)
                     if source.stages[0].stage_type == source_kind else False)
        source = with_recording_source(source, data_root, source_kind, recursive=recursive)
        stages = []
        for stage in source.stages:
            parameters = dict(stage.parameters)
            if stage.stage_type == "embeddings_creator":
                parameters["model_path"] = model_path
            stages.append(StageDefinition(stage.stage_type, stage.label, parameters))
        definition = PipelineDefinition(
            name=self.GUIDED_PIPELINE_NAME,
            description=(existing.description if existing is not None else
                         "Project embedding pipeline."),
            stages=tuple(stages),
        )
        self.pipeline_factory.validate_definition(definition)
        self._accept_definition(definition)
        # A completed run of a previous pipeline/configuration is not evidence
        # that embeddings for this new configuration have been generated.
        if self.model.selected_pipeline != definition.name or existing != definition:
            self._reset_run_state()
            self.model.status = PipelineRunStatus.IDLE
        self.pipeline_definitions[definition.name] = definition
        self.model.set_available_pipelines(
            tuple(self.pipeline_definitions), selected_pipeline=definition.name
        )
        self._apply_selected_definition()
        self._refresh_pipeline_names()
        self._emit_pipeline_definitions_changed()
        self.model.error = None
        self.refresh_view()
        return definition.name

    @Slot()
    def new_pipeline(self):
        """Create an editable pipeline from the application's default template."""

        if self.is_busy:
            return

        suggested = self._unique_name("New pipeline")
        name = self.view.ask_pipeline_name(
            "New pipeline",
            suggested,
        )
        if name is None:
            return

        if name in self.pipeline_definitions:
            self._show_model_error(f"A pipeline named {name!r} already exists")
            return

        definition = self._new_pipeline_template.copy(name=name)
        self._add_pipeline_definition(definition)

    @Slot()
    def duplicate_pipeline(self):
        """Create an editable copy of the currently selected pipeline."""

        if self.is_busy:
            return

        source = self._selected_definition()
        suggested = self._unique_name(f"{source.name} copy")
        name = self.view.ask_pipeline_name(
            "Duplicate pipeline",
            suggested,
        )
        if name is None:
            return

        if name in self.pipeline_definitions:
            self._show_model_error(f"A pipeline named {name!r} already exists")
            return

        self._add_pipeline_definition(source.copy(name=name))

    @Slot()
    def save_pipeline(self):
        """Accept the currently selected user pipeline definition."""

        if self.is_busy or not self._selected_pipeline_is_editable():
            return

        definition = self._selected_definition().copy()
        try:
            self.pipeline_factory.validate_definition(definition)
        except (TypeError, ValueError) as exc:
            self._show_model_error(f"Could not save pipeline: {exc}")
            return

        try:
            self._accept_definition(definition)
        except (OSError, TypeError, ValueError) as exc:
            self._show_model_error(f"Could not save pipeline: {exc}")
            return

        self.model.error = None
        self._apply_selected_definition()
        self.refresh_view()

    def _accept_definition(self, definition):
        """Accept a detached project edit; the archive is the durable copy."""
        accepted = dict(self._accepted_user_definitions)
        accepted[definition.name] = definition.copy()
        self._accepted_user_definitions = accepted

    @Slot()
    def delete_pipeline(self):
        """Delete the selected user pipeline from project state."""

        if self.is_busy or not self._selected_pipeline_is_editable():
            return

        name = self.model.selected_pipeline
        if not self.view.confirm_delete_pipeline(name):
            return

        accepted = dict(self._accepted_user_definitions)
        accepted.pop(name, None)

        self._accepted_user_definitions = accepted
        del self.pipeline_definitions[name]
        self.model.set_available_pipelines(tuple(self.pipeline_definitions))
        self._emit_pipeline_definitions_changed()
        self.model.error = None
        self._apply_selected_definition()
        self._refresh_pipeline_names()
        self.refresh_view()

    @Slot(int)
    def add_stage(self, after_index: int):
        """Add a registered stage after the selected stage, or at the end."""

        if self.is_busy or not self._selected_pipeline_is_editable():
            return

        stage_type_id = self.view.choose_stage_type(
            self.pipeline_factory.stage_types
        )
        if stage_type_id is None:
            return

        stage_type = self.pipeline_factory.get_stage_type(stage_type_id)
        stage = stage_type.default_stage()
        definition = self._selected_definition()
        stages = list(definition.stages)

        insert_at = len(stages) if after_index < 0 else after_index + 1
        insert_at = max(0, min(insert_at, len(stages)))
        stages.insert(insert_at, stage)

        self._replace_selected_definition(stages=stages)

    @Slot(int)
    def edit_stage(self, index: int):
        """Edit one stage using the parameter schema in the stage registry."""

        if self.is_busy or not self._selected_pipeline_is_editable():
            return

        definition = self._selected_definition()
        if not 0 <= index < len(definition.stages):
            return

        stage = definition.stages[index]
        stage_type = self.pipeline_factory.get_stage_type(stage.stage_type)
        parameters = self.view.edit_stage(stage, stage_type)
        if parameters is None:
            self.refresh_view()
            return

        candidate = StageDefinition(
            stage_type=stage.stage_type,
            label=stage_type.label,
            parameters=parameters,
        )

        try:
            validated = stage_type.validated_parameters(candidate)
        except (TypeError, ValueError) as exc:
            self._show_model_error(str(exc))
            return

        stages = list(definition.stages)
        stages[index] = StageDefinition(
            stage_type=stage.stage_type,
            label=stage_type.label,
            parameters=validated,
        )
        self._replace_selected_definition(stages=stages)

    @Slot(int)
    def remove_stage(self, index: int):
        """Remove the selected stage while keeping pipelines non-empty."""

        if self.is_busy or not self._selected_pipeline_is_editable():
            return

        definition = self._selected_definition()
        if len(definition.stages) <= 1:
            return
        if not 0 <= index < len(definition.stages):
            return

        stages = list(definition.stages)
        del stages[index]
        self._replace_selected_definition(stages=stages)

    @Slot(int)
    def move_stage_up(self, index: int):
        self._move_stage(index, index - 1)

    @Slot(int)
    def move_stage_down(self, index: int):
        self._move_stage(index, index + 1)

    @Slot()
    def start(self, *, incremental=False, selection_factory=None):
        """Start a fresh instance of the selected pipeline."""

        if self.is_busy:
            return

        self._reset_run_state()
        self.model.incremental = incremental
        self.model.status = PipelineRunStatus.STARTING
        self.refresh_view()

        definition = self._selected_definition().copy()

        if not self.runner.start(
            partial(
                self.pipeline_factory.build,
                definition,
            ),
            incremental=incremental, selection_factory=selection_factory,
        ):
            self.model.status = PipelineRunStatus.FAILED
            self._show_model_error("A pipeline is already running")
            self.refresh_view()

    @Slot()
    def pause(self):
        """Pause after the currently processing item completes."""

        if self.model.status is not PipelineRunStatus.RUNNING:
            return

        if self.runner.pause():
            self.model.status = PipelineRunStatus.PAUSED
            self.refresh_view()

    @Slot()
    def resume(self):
        """Resume a cooperatively paused pipeline."""

        if self.model.status is not PipelineRunStatus.PAUSED:
            return

        if self.runner.resume():
            self.model.status = PipelineRunStatus.RUNNING
            self.refresh_view()

    @Slot()
    def stop(self):
        """Stop after the currently processing item completes."""

        if self.model.status not in {
            PipelineRunStatus.STARTING,
            PipelineRunStatus.RUNNING,
            PipelineRunStatus.PAUSED,
        }:
            return

        if self.runner.stop():
            self.model.status = PipelineRunStatus.STOPPING
            self.refresh_view()

    @property
    def background_jobs(self):
        return (self.runner,)

    def user_pipeline_snapshot(self):
        return tuple(definition.copy() for definition in self._accepted_user_definitions.values())

    def shutdown(self):
        self.runner.shutdown()
        # Already queued callbacks may still reach the retired controller, but
        # no state notifications should reach an obsolete workspace.
        self.blockSignals(True)

    def refresh_view(self):
        if self.view is not None:
            self.view.render(self.model)
        self.operation_state_changed.emit()

    @Slot(str)
    def _on_prepared(self, pipeline_hash: str):
        self.model.pipeline_hash = pipeline_hash
        self.refresh_view()

    @Slot()
    def _on_started(self):
        if self.model.status is PipelineRunStatus.STARTING:
            self.model.status = PipelineRunStatus.RUNNING
            self.refresh_view()

    @Slot(float, int)
    def _on_workload_ready(self, total_audio_seconds: float, total_recordings: int):
        self.model.total_audio_seconds = total_audio_seconds
        self.model.total_recordings = total_recordings
        self.refresh_view()

    @Slot(object)
    def _on_preparation_progress(self, state):
        self.model.preparation_progress = state
        self.progress_changed.emit()

    @Slot(object)
    def _on_coverage_ready(self, coverage):
        self.model.initial_coverage = coverage
        self.model.preparation_progress = None
        self.refresh_view()

    @Slot(int, float, float, float, float)
    def _on_progress(
        self,
        chunks_processed: int,
        audio_seconds_processed: float,
        elapsed_seconds: float,
        chunks_per_second: float,
        realtime_factor: float,
    ):
        self.model.chunks_processed = chunks_processed
        self.model.audio_seconds_processed = audio_seconds_processed
        self.model.elapsed_seconds = elapsed_seconds
        self.model.chunks_per_second = chunks_per_second
        self.model.realtime_factor = realtime_factor
        self.progress_changed.emit()

    @Slot()
    def _on_finished(self):
        self.model.status = PipelineRunStatus.FINISHED
        self.refresh_view()

    @Slot()
    def _on_stopped(self):
        self.model.status = PipelineRunStatus.STOPPED
        self.refresh_view()

    @Slot(str)
    def _on_failed(self, message: str):
        self.model.status = PipelineRunStatus.FAILED
        self._show_model_error(message)

    def _selected_definition(self) -> PipelineDefinition:
        return self.pipeline_definitions[self.model.selected_pipeline]

    def _add_pipeline_definition(self, definition: PipelineDefinition):
        self.pipeline_definitions[definition.name] = definition
        self.model.set_available_pipelines(
            tuple(self.pipeline_definitions),
            selected_pipeline=definition.name,
        )
        self._apply_selected_definition()
        self._refresh_pipeline_names()
        self._emit_pipeline_definitions_changed()
        self.refresh_view()

    def _replace_selected_definition(self, *, stages):
        definition = self._selected_definition()
        # Reflect the generic source's automatic decoder choice in the saved
        # definition as well as the runtime graph.
        if stages[0].stage_type == "generic_audio_source":
            stages = [
                StageDefinition(stage.stage_type, stage.label,
                                {**stage.parameters, "is_caracal": False})
                if stage.stage_type == "audio_buffer_loader" else stage
                for stage in stages
            ]
        replacement = PipelineDefinition(
            name=definition.name,
            description=definition.description,
            stages=tuple(stages),
        )
        self.pipeline_definitions[definition.name] = replacement
        self.model.error = None
        self._apply_selected_definition()
        self._emit_pipeline_definitions_changed()
        self.refresh_view()

    def _move_stage(self, source_index: int, target_index: int):
        if self.is_busy or not self._selected_pipeline_is_editable():
            return

        definition = self._selected_definition()
        if not 0 <= source_index < len(definition.stages):
            return
        if not 0 <= target_index < len(definition.stages):
            return

        stages = list(definition.stages)
        stages[source_index], stages[target_index] = (
            stages[target_index],
            stages[source_index],
        )
        self._replace_selected_definition(stages=stages)

    def _apply_selected_definition(self):
        definition = self._selected_definition()
        self.model.pipeline_description = definition.description
        self.model.pipeline_stages = definition.stage_names
        self.model.pipeline_hash = None
        self.model.pipeline_editable = self._selected_pipeline_is_editable()
        self.model.pipeline_source = (
            "User" if self.model.pipeline_editable else "Built-in"
        )
        self.model.pipeline_dirty = self._selected_pipeline_is_dirty()

    def _refresh_pipeline_names(self):
        if self.view is not None:
            self.view.set_pipeline_names(self.model.available_pipelines, self.model.selected_pipeline)


    def pipeline_definition_snapshot(self):
        """Return detached definitions for other application workflows."""

        return tuple(
            definition.copy()
            for definition in self.pipeline_definitions.values()
        )

    def _emit_pipeline_definitions_changed(self):
        self.pipeline_definitions_changed.emit(
            self.pipeline_definition_snapshot()
        )

    def _selected_pipeline_is_editable(self) -> bool:
        return (self.model.selected_pipeline not in self._builtin_pipeline_names
                and self.model.selected_pipeline != self.GUIDED_PIPELINE_NAME)

    def _selected_pipeline_is_dirty(self) -> bool:
        if not self._selected_pipeline_is_editable():
            return False

        name = self.model.selected_pipeline
        accepted = self._accepted_user_definitions.get(name)
        if accepted is None:
            return True

        return self._selected_definition().to_dict() != accepted.to_dict()

    def _unique_name(self, base: str) -> str:
        if base not in self.pipeline_definitions:
            return base

        suffix = 2
        while f"{base} {suffix}" in self.pipeline_definitions:
            suffix += 1
        return f"{base} {suffix}"

    def _show_model_error(self, message: str):
        print(f"Pipeline error: {message}", file=sys.stderr, flush=True)
        self.model.error = message
        self.refresh_view()

    @property
    def is_busy(self):
        return self.model.status in {
            PipelineRunStatus.STARTING,
            PipelineRunStatus.RUNNING,
            PipelineRunStatus.PAUSED,
            PipelineRunStatus.STOPPING,
        }

    def _reset_run_state(self):
        self.model.pipeline_hash = None
        self.model.incremental = False
        self.model.initial_coverage = None
        self.model.preparation_progress = None
        self.model.chunks_processed = 0
        self.model.audio_seconds_processed = 0.0
        self.model.total_audio_seconds = None
        self.model.total_recordings = None
        self.model.elapsed_seconds = 0.0
        self.model.chunks_per_second = 0.0
        self.model.realtime_factor = 0.0
        self.model.error = None

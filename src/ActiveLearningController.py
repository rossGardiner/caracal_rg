"""Controller for the Active Learning tab."""

from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

from PySide6.QtCore import QObject, Signal, Slot

from src.ActiveLearner import (
    ActiveLearner,
    ActiveLearningProgress,
    ActiveLearningRoundResult,
    BinaryLabel,
)
from src.ActiveLearningClassifierDefinition import (
    ActiveLearningClassifierDefinition,
)
from src.ActiveLearningClassifierStore import ActiveLearningClassifierStore
from src.ActiveLearningModel import ActiveLearningModel, ActiveLearningStatus
from src.ActiveLearningView import ActiveLearningView
from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier
from src.EmbeddingCacheLoader import EmbeddingCacheLoader
from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
from src.EmbeddingCorpusLoader import EmbeddingCorpusLoader
from src.EmbeddingsCreator import EmbeddingsCreator
from src.LatestJobRunner import LatestJobRunner
from src.LearningMetrics import LearningRound, with_current_review
from src.ImportedPositiveExamples import import_audio, MAX_CLASSIFIER_BYTES, MAX_PROJECT_BYTES
from src.PipelineDefinition import PipelineDefinition
from src.PipelineFactory import PipelineFactory


@dataclass(frozen=True)
class _PreparedContext:
    """Detached result produced by one background pipeline preparation job."""

    classifier_id: str
    pipeline_name: str
    embedding_space: EmbeddingSpaceKey
    cache_root: str
    corpus: object
    learner: ActiveLearner


class ActiveLearningController(QObject):
    """Coordinate named binary classifiers and the Active Learning MVC loop.

    Responsibilities:
      * create/select/delete named classifier definitions;
      * persist classifier metadata, labels, and fitted model state;
      * require an explicit user-selected training pipeline;
      * verify that pipeline resolves to the classifier's embedding space;
      * materialise only the selected classifier's corpus/learner runtime;
      * apply human labels and run train/score/select jobs off the Qt thread;
      * request Explorer navigation without depending on ExplorerController.

    The controller never owns embedding vectors persistently and never performs
    audio playback.
    """

    open_example_requested = Signal(object)
    workspace_state_changed = Signal()  # selected/updated classifier info for Detections

    def __init__(
        self,
        *,
        model: ActiveLearningModel,
        view: ActiveLearningView,
        pipeline_factory: PipelineFactory,
        pipeline_definitions: tuple[PipelineDefinition, ...],
        classifier_store: ActiveLearningClassifierStore,
        parent=None,
    ):
        super().__init__(parent)

        self.model = model
        self.view = view
        self.pipeline_factory = pipeline_factory
        self.classifier_store = classifier_store
        self._definitions = {}
        self._prepare_request_id = 0
        self._round_request_id = 0
        self._round_learner = None

        self.prepare_jobs = LatestJobRunner(
            name="active-learning-prepare-jobs",
            parent=self,
        )
        self.prepare_jobs.ready.connect(self._prepare_ready)
        self.prepare_jobs.failed.connect(self._prepare_failed)

        self.round_jobs = LatestJobRunner(
            name="active-learning-round-jobs",
            parent=self,
        )
        self.round_jobs.ready.connect(self._round_ready)
        self.round_jobs.failed.connect(self._round_failed)
        self.round_jobs.progress.connect(self._round_progress)

        self.view.classifier_selected.connect(self.select_classifier)
        self.view.new_classifier_requested.connect(self.new_classifier)
        self.view.add_pretrained_requested.connect(self.add_pretrained_classifier)
        self.view.export_classifier_requested.connect(self.export_shared_classifier)
        self.view.configure_classifier_requested.connect(self.configure_selected_classifier)
        self.view.delete_classifier_requested.connect(self.delete_selected_classifier)
        self.view.pipeline_selected.connect(self.select_pipeline)
        self.view.prepare_requested.connect(self.prepare_selected_pipeline)
        self.view.label_positive_requested.connect(self.label_current_positive)
        self.view.label_negative_requested.connect(self.label_current_negative)
        self.view.remove_label_requested.connect(self.remove_current_label)
        self.view.run_round_requested.connect(self.run_round)
        self.view.find_examples_requested.connect(self.find_examples)
        self.view.open_candidate_requested.connect(self.open_current_candidate)
        self.view.label_candidate_positive_requested.connect(
            self.label_current_candidate_positive
        )
        self.view.label_candidate_negative_requested.connect(
            self.label_current_candidate_negative
        )
        self.view.skip_candidate_requested.connect(self.skip_current_candidate)
        self.view.previous_candidate_requested.connect(self.previous_candidate)
        self.view.next_candidate_requested.connect(self.next_candidate)
        self.view.remove_candidate_label_requested.connect(
            self.remove_current_candidate_label
        )

        self.set_pipeline_definitions(pipeline_definitions)

    @Slot(object)
    def set_pipeline_definitions(self, definitions):
        definitions = tuple(definitions)
        if not all(isinstance(definition, PipelineDefinition) for definition in definitions):
            raise TypeError(
                "pipeline_definitions must contain PipelineDefinition objects"
            )

        replacement = {
            definition.name: definition.copy()
            for definition in definitions
        }
        if len(replacement) != len(definitions):
            raise ValueError("Pipeline definition names must be unique")

        selected_name = self.model.selected_pipeline_name
        selected_changed = (
            selected_name is not None
            and (
                selected_name not in replacement
                or self._definitions.get(selected_name) != replacement[selected_name]
            )
        )

        self._definitions = replacement
        self.model.set_available_pipelines(
            tuple(self._definitions),
            preserve_selection=True,
        )

        if selected_changed:
            self._invalidate_pending_prepare()
            self._invalidate_pending_round()
            self.model.clear_prepared_context()
            if self.model.pipeline_locked and self.model.selected_pipeline_name not in self._definitions:
                self.model.set_failed(
                    f"Bound pipeline {self.model.bound_pipeline_name or '(unknown)'!r} "
                    "is unavailable. Restore it to prepare this classifier."
                )
            else:
                # A definition may have changed in place. Preparation still
                # verifies its embedding-space hash against the saved binding.
                self.model.status = (
                    ActiveLearningStatus.SELECTED
                    if self.model.selected_pipeline_name is not None
                    else ActiveLearningStatus.UNCONFIGURED
                )
                self.model.error = None

        self.refresh_view()

    @Slot(str)
    def select_classifier(self, classifier_id: str):
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()

        if not classifier_id:
            self.model.clear_classifier_selection()
            self.refresh_view()
            return

        try:
            self.model.select_classifier(classifier_id)
        except ValueError as exc:
            self.model.error = str(exc)

        self.refresh_view()

    @Slot()
    def new_classifier(self):
        name = self.view.prompt_new_classifier_name(
            tuple(item.name for item in self.model.classifier_definitions)
        )
        if name is not None:
            self.create_classifier_named(name)

    def create_classifier_named(self, name: str) -> bool:
        """Create from either interface using the same persistent store."""
        name = str(name).strip()
        if not name:
            self.model.error = "Enter a classifier name"
            self.refresh_view()
            return False
        if any(item.name == name for item in self.model.classifier_definitions):
            self.model.error = f"A classifier named {name!r} already exists"
            self.refresh_view()
            return False
        try:
            definition = ActiveLearningClassifierDefinition.create(name)
            self.model.add_classifier(definition)
            self._save_definitions()
        except (OSError, TypeError, ValueError) as exc:
            self.model.error = f"Could not create classifier: {exc}"
            self.refresh_view()
            return False
        self.refresh_view()
        return True

    def create_classifier_from_audio(self, name, pipeline_name, examples):
        """Publish a new bound classifier only after its imported data is saved."""
        if self.model.round_running or self.model.status is ActiveLearningStatus.PREPARING:
            raise RuntimeError('Learning is already running')
        if any(item.name == name.strip() for item in self.model.classifier_definitions):
            raise ValueError('Classifier name already exists')
        examples = tuple(examples)
        if not examples:
            raise ValueError('Import positive audio first')
        space = self._shared_pipeline_space(self._definitions[pipeline_name])
        item = ActiveLearningClassifierDefinition.create(name).with_binding(
            pipeline_name=pipeline_name, embedding_space=space)
        item = replace(item, imported_examples=examples)
        self.classifier_store.save(self.model.classifier_definitions + (item,))
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.model.add_classifier(item)
        self.refresh_view()
        return item

    def _shared_pipeline_space(self, definition):
        pipeline = self.pipeline_factory.build(definition, metadata_only=True)
        creator = pipeline.get_link(EmbeddingsCreator)
        if creator.get_config_hash() != pipeline.get_config_hash():
            raise ValueError("Embedding creator must be the final hash-affecting stage")
        return EmbeddingSpaceKey(creator.get_config_hash(), creator.embedding_name)

    def add_shared_model(self, directory, pipeline_name, *, name=None):
        """Copy a library head into the project and bind to its local corpus."""
        from src.ModelLibrary import ModelLibrary, pipeline_signature
        from src.BinaryEmbeddingClassifier import BinaryClassifierParameters
        definition = self._definitions[pipeline_name]
        data, state = ModelLibrary.load(directory)
        if data['pipeline'] != pipeline_signature(definition, self.pipeline_factory):
            raise ValueError('Incompatible embedding pipeline')
        name = data['name'] if name is None else name.strip()
        if any(item.name == name for item in self.model.classifier_definitions):
            raise FileExistsError(name)
        item = replace(ActiveLearningClassifierDefinition.create(name),
                       classifier_parameters=BinaryClassifierParameters(hidden_dimension=data['hidden_dimension']))
        item = item.with_binding(pipeline_name=pipeline_name, embedding_space=self._shared_pipeline_space(definition))
        # Save weights first; publish only once both project writes succeed.
        self.classifier_store.save_model_state(item.classifier_id, state)
        try:
            self.classifier_store.save(self.model.classifier_definitions + (item,))
        except Exception:
            self.classifier_store.delete_model_state(item.classifier_id)
            raise
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.model.add_classifier(item)
        self.refresh_view()
        return item

    @Slot()
    def add_pretrained_classifier(self, pipeline_name=None):
        from PySide6.QtWidgets import QInputDialog, QMessageBox
        from src.ModelLibrary import ModelLibrary, pipeline_signature
        from src.ModelLibraryDialog import ModelLibraryDialog
        from src import ModelLibraryText as Text
        from src.ErrorDialogs import show_error
        if self.model.round_running or self.model.status is ActiveLearningStatus.PREPARING:
            return None
        if pipeline_name is None:
            names = list(self._definitions)
            if not names:
                QMessageBox.information(self.view, Text.LIBRARY, "Select an embedding pipeline before importing audio.")
                return None
            index = names.index(self.model.selected_pipeline_name) if self.model.selected_pipeline_name in names else 0
            pipeline_name, ok = QInputDialog.getItem(self.view, Text.LIBRARY, "Select training pipeline…", names, index, False)
            if not ok:
                return None
        try:
            library = ModelLibrary()
            library.seed_bundled_models()
            signature = pipeline_signature(self._definitions[pipeline_name], self.pipeline_factory)
            dialog = ModelLibraryDialog(library, signature, self.view)
            if not dialog.exec():
                return None
            data, _ = library.load(dialog.selected_directory)
            existing = tuple(item.name for item in self.model.classifier_definitions)
            name = self.view.prompt_new_classifier_name(existing, default_name=data['name'])
            if name is None:
                return None
            item = self.add_shared_model(dialog.selected_directory, pipeline_name, name=name)
        except FileExistsError:
            QMessageBox.warning(self.view, Text.LIBRARY, Text.DUPLICATE)
            return None
        except Exception as exc:
            show_error(self.view, Text.LIBRARY, Text.FAILED + "\n" + str(exc))
            return None
        self.prepare_selected_pipeline()
        return item

    @Slot()
    def export_shared_classifier(self):
        from PySide6.QtWidgets import QMessageBox
        from src.ModelLibrary import ModelLibrary, pipeline_signature, FORMAT
        from src import ModelLibraryText as Text
        from src.ErrorDialogs import show_error
        item = self.model.selected_classifier
        if item is None or self.model.round_running or self.model.status is ActiveLearningStatus.PREPARING:
            return
        try:
            definition = self._definitions[item.pipeline_name]
            if self._shared_pipeline_space(definition) != item.embedding_space:
                QMessageBox.warning(self.view, Text.LIBRARY, Text.MISMATCH)
                return
            state = self.classifier_store.load_model_state(item.classifier_id)
            if state is None or item.weights_stale:
                raise ValueError('No saved fitted weights')
            data = {'format': FORMAT, 'version': 1, 'name': item.name,
                    'embedding_dimension': state['embedding_dimension'],
                    'hidden_dimension': item.classifier_parameters.hidden_dimension,
                    'pipeline': pipeline_signature(definition, self.pipeline_factory)}
            library = ModelLibrary()
            library.save(data, state)
            QMessageBox.information(self.view, Text.LIBRARY, Text.EXPORTED)
        except FileExistsError:
            QMessageBox.warning(self.view, Text.LIBRARY, Text.DUPLICATE)
        except Exception as exc:
            show_error(self.view, Text.LIBRARY, Text.FAILED + "\n" + str(exc))

    @Slot()
    def configure_selected_classifier(self, show_imports=False):
        """Edit the selected classifier's durable training/review configuration.

        Training changes mark weights stale but retain compatible weights for
        warm-starting. An architecture change discards incompatible weights.
        Both training and review changes require re-preparation.
        """
        definition = self.model.selected_classifier
        if (
            definition is None
            or self.model.status is ActiveLearningStatus.PREPARING
            or self.model.round_running
        ):
            return

        pipeline_name = self.model.selected_pipeline_name
        pipeline = self._definitions.get(pipeline_name)
        importer = None if pipeline is None else partial(
            import_audio, self.pipeline_factory, pipeline.copy(), definition.embedding_space)
        other_bytes = sum(len(example.data) for item in self.model.classifier_definitions
                          if item.classifier_id != definition.classifier_id for example in item.imported_examples)
        selected = self.view.prompt_classifier_parameters(
            definition, importer=importer,
            budget=min(MAX_CLASSIFIER_BYTES, MAX_PROJECT_BYTES - other_bytes),
            show_imports=show_imports,
        )
        if selected is None:
            return
        # A modal dialog still processes Qt events: don't apply changes to a
        # classifier that was switched or started a job in the meantime.
        if (
            self.model.selected_classifier != definition
            or self.model.selected_pipeline_name != pipeline_name
            or self._definitions.get(pipeline_name) != pipeline
            or self.model.status is ActiveLearningStatus.PREPARING
            or self.model.round_running
        ):
            return

        try:
            updated = definition.with_parameters(
                classifier_parameters=selected[0],
                active_learning_parameters=selected[1],
            )
            imports = selected[2]
            if imports and updated.embedding_space is None:
                updated = updated.with_binding(pipeline_name=pipeline_name, embedding_space=imports[0].space)
            updated = replace(updated, imported_examples=imports)
        except (TypeError, ValueError) as exc:
            self.model.error = f"Invalid classifier settings: {exc}"
            self.refresh_view()
            return

        if updated == definition:
            return

        training_changed = (
            updated.classifier_parameters != definition.classifier_parameters
            or updated.imported_examples != definition.imported_examples
        )
        architecture_changed = (updated.classifier_parameters.hidden_dimension !=
                                definition.classifier_parameters.hidden_dimension)
        if training_changed:
            updated = replace(updated, weights_stale=(not architecture_changed and
                self.classifier_store.has_model_state(definition.classifier_id)))
        previous_definitions = self.model.classifier_definitions
        replacements = tuple(
            updated if item.classifier_id == definition.classifier_id else item
            for item in previous_definitions
        )
        try:
            # Persist before altering the runtime. If removing fitted weights
            # fails, attempt to restore the previous saved configuration.
            self.classifier_store.save(replacements)
            if architecture_changed:
                try:
                    self.classifier_store.delete_model_state(definition.classifier_id)
                except OSError:
                    self.classifier_store.save(previous_definitions)
                    raise
        except (OSError, TypeError, ValueError) as exc:
            self.model.error = f"Could not save classifier settings: {exc}"
            self.refresh_view()
            return

        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.model.replace_classifier(updated)
        self.model.clear_prepared_context()
        self.model.status = (
            ActiveLearningStatus.SELECTED
            if self.model.selected_pipeline_name is not None
            else ActiveLearningStatus.UNCONFIGURED
        )
        self.model.error = None
        self.refresh_view()

    @Slot()
    def delete_selected_classifier(self):
        definition = self.model.selected_classifier
        if definition is None:
            return
        if not self.view.confirm_delete_classifier(definition.name):
            return

        self._invalidate_pending_prepare()
        self._invalidate_pending_round()

        try:
            self.model.remove_classifier(definition.classifier_id)
            self.classifier_store.delete_model_state(definition.classifier_id)
            self._save_definitions()
        except (OSError, TypeError, ValueError) as exc:
            self.model.error = f"Could not delete classifier: {exc}"

        self.refresh_view()

    @Slot(object, object)
    def set_explorer_selection(self, embedding_space, ref):
        self.model.set_explorer_selection(embedding_space, ref)
        self.refresh_view()

    @Slot(str)
    def select_pipeline(self, name: str):
        # Ignore rejected/no-op changes without cancelling a running job.
        # The model also enforces the binding for non-GUI callers.
        previous_name = self.model.selected_pipeline_name
        previous_status = self.model.status
        try:
            if not name:
                self.model.clear_pipeline_selection()
            else:
                self.model.select_pipeline(name)
        except (RuntimeError, ValueError) as exc:
            self.model.error = str(exc)
        else:
            if (self.model.selected_pipeline_name != previous_name
                    or self.model.status != previous_status):
                self._invalidate_pending_prepare()
                self._invalidate_pending_round()

        self.refresh_view()

    @Slot()
    def prepare_selected_pipeline(self):
        classifier_definition = self.model.selected_classifier
        if classifier_definition is None:
            self.model.error = (
                "Select or create a classifier before preparing active learning"
            )
            self.refresh_view()
            return

        name = self.model.selected_pipeline_name
        if name is None:
            self.model.error = (
                "Select a training pipeline before preparing active learning"
            )
            self.refresh_view()
            return

        try:
            pipeline_definition = self._definitions[name].copy()
        except KeyError:
            self.model.set_failed(f"Unknown pipeline: {name}")
            self.refresh_view()
            return

        self._invalidate_pending_round()
        self._prepare_request_id += 1
        request_id = self._prepare_request_id
        self.model.clear_prepared_context()
        self.model.status = ActiveLearningStatus.PREPARING
        self.model.error = None
        self.refresh_view()

        self.prepare_jobs.submit(
            request_id,
            partial(
                self._prepare_definition,
                pipeline_definition,
                classifier_definition,
            ),
        )

    @Slot()
    def label_current_positive(self):
        self._label_current(BinaryLabel.POSITIVE)

    @Slot()
    def label_current_negative(self):
        self._label_current(BinaryLabel.NEGATIVE)

    @Slot()
    def remove_current_label(self):
        if not self._require_labelable_explorer_ref():
            return

        ref = self.model.explorer_ref
        self.model.learner.remove_label(ref)
        self.model.clear_review_disposition(ref)
        self._persist_runtime_labels()
        self.refresh_view()

    @Slot()
    def run_round(self, *, find_examples=True, train=True):
        if self.model.round_running:
            return
        if not self.model.is_ready:
            self.model.round_error = (
                "Prepare a training pipeline before running active learning"
            )
            self.refresh_view()
            return

        if not self.model.can_run_round:
            self.model.round_error = (
                "Add at least one positive example before running a round"
            )
            self.refresh_view()
            return

        learner = self.model.learner
        if not train and (not learner.classifier.is_fitted or
                          (self.model.selected_classifier.weights_stale and self.model.positive_label_count)):
            self.model.round_error = "Train the latest labels before finding examples."
            self.refresh_view()
            return
        self._round_request_id += 1
        request_id = self._round_request_id
        self._round_learner = learner
        self.model.start_round()
        self.refresh_view()

        self.round_jobs.submit(
            request_id,
            partial(
                learner.run_round,
                find_examples=find_examples,
                train=train,
                probe_refs=self.model.selected_classifier.learning_probes,
                progress_callback=partial(
                    self.round_jobs.report_progress,
                    request_id,
                ),
            ),
        )

    @Slot()
    def find_examples(self):
        self.run_round(train=False)

    @Slot()
    def open_current_candidate(self):
        candidate = self.model.current_candidate
        if candidate is not None:
            self.open_example_requested.emit(candidate.ref)

    @Slot()
    def label_current_candidate_positive(self):
        self._label_current_candidate(BinaryLabel.POSITIVE)

    @Slot()
    def label_current_candidate_negative(self):
        self._label_current_candidate(BinaryLabel.NEGATIVE)

    @Slot()
    def skip_current_candidate(self):
        if self.model.round_running:
            return
        self.model.mark_current_candidate_skipped()
        self.refresh_view()

    @Slot()
    def skip_current_candidate_as_unlabelled(self):
        """Skip in Quick Review, clearing an accidental earlier label.

        Going Back alone never changes labels. If the reviewer returns to a
        labelled example and then chooses Skip, it should become unlabelled
        rather than silently keeping its previous Positive/Negative choice.
        """
        if self.model.round_running or not self.model.is_ready:
            return
        candidate = self.model.current_candidate
        if candidate is None or self.model.learner is None:
            return
        if self.model.learner.label_for(candidate.ref) is not None:
            self.model.learner.remove_label(candidate.ref)
            self._persist_runtime_labels()
        self.model.mark_current_candidate_skipped()
        self.model.round_error = None
        self.refresh_view()

    @Slot()
    def previous_candidate(self):
        if self.model.round_running:
            return
        self.model.previous_candidate()
        self.refresh_view()

    @Slot()
    def next_candidate(self):
        if self.model.round_running:
            return
        self.model.advance_candidate()
        self.refresh_view()

    @Slot()
    def remove_current_candidate_label(self):
        if self.model.round_running or not self.model.is_ready:
            return

        candidate = self.model.current_candidate
        if candidate is None or self.model.learner is None:
            return

        self.model.learner.remove_label(candidate.ref)
        self.model.clear_review_disposition(candidate.ref)
        self.model.round_error = None
        self._persist_runtime_labels()
        self.refresh_view()

    @Slot(int, object)
    def _prepare_ready(self, request_id: int, prepared):
        if request_id != self._prepare_request_id:
            return
        if not isinstance(prepared, _PreparedContext):
            self.model.set_failed(
                "Active Learning preparation returned an invalid result"
            )
            self.refresh_view()
            return
        if self.model.selected_classifier_id != prepared.classifier_id:
            return
        if self.model.selected_pipeline_name != prepared.pipeline_name:
            return

        definition = self.model.selected_classifier
        try:
            definition = definition.with_binding(
                pipeline_name=prepared.pipeline_name,
                embedding_space=prepared.embedding_space,
            )
            self.model.replace_classifier(definition)
            self._save_definitions()
        except (OSError, TypeError, ValueError) as exc:
            self.model.set_failed(
                f"Could not persist classifier binding: {exc}"
            )
            self.refresh_view()
            return

        self.model.set_prepared_context(
            embedding_space=prepared.embedding_space,
            cache_root=prepared.cache_root,
            corpus=prepared.corpus,
            learner=prepared.learner,
        )
        self.refresh_view()

    @Slot(int, str)
    def _prepare_failed(self, request_id: int, message: str):
        if request_id != self._prepare_request_id:
            return
        self.model.set_failed(f"Could not prepare active learning: {message}")
        self.refresh_view()

    @Slot(int, object)
    def _round_progress(self, request_id: int, progress):
        if request_id != self._round_request_id:
            return
        if self.model.learner is not self._round_learner:
            return
        if not isinstance(progress, ActiveLearningProgress):
            return

        self.model.set_round_progress(progress)
        self.refresh_view()

    @Slot(int, object)
    def _round_ready(self, request_id: int, result):
        if request_id != self._round_request_id:
            return
        if self.model.learner is not self._round_learner:
            return
        if not isinstance(result, ActiveLearningRoundResult):
            self.model.set_round_failed(
                "Active learning returned an invalid round result"
            )
            self.refresh_view()
            return

        try:
            # Score-only batches have review history but do not count as training.
            definition = self.model.selected_classifier.with_labels_from(self.model.learner)
            if result.training is not None:
                state = self.model.learner.classifier.export_state()
                if state is None:
                    raise RuntimeError("Training returned no fitted state")
                self.classifier_store.save_model_state(definition.classifier_id, state)
                definition = replace(definition, weights_stale=False)
            updated = replace(definition,
                              learning_history=definition.learning_history + (LearningRound.from_result(definition, result),),
                              learning_probes=result.probe_refs,
                              learning_label_edits=0 if result.training is not None else definition.learning_label_edits)
            replacements = tuple(updated if item.classifier_id == updated.classifier_id else item
                                 for item in self.model.classifier_definitions)
            self.classifier_store.save(replacements)
            self.model.replace_classifier(updated)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            self.model.set_round_failed(
                f"Round completed, but classifier could not be saved: {exc}"
            )
            self.refresh_view()
            return

        self.model.set_round_result(result)
        self.refresh_view()

    @Slot(int, str)
    def _round_failed(self, request_id: int, message: str):
        if request_id != self._round_request_id:
            return
        if self.model.learner is not self._round_learner:
            return

        self.model.set_round_failed(f"Could not run active learning: {message}")
        self.refresh_view()

    def _label_current(self, label: BinaryLabel):
        if not self._require_labelable_explorer_ref():
            return

        ref = self.model.explorer_ref
        current_candidate = self.model.current_candidate
        self.model.learner.label(ref, label)

        self.model.mark_candidate_labelled(ref)
        if current_candidate is not None and current_candidate.ref == ref:
            self.model.advance_candidate()

        self.model.round_error = None
        self._persist_runtime_labels()
        self.refresh_view()

    def _label_current_candidate(self, label: BinaryLabel):
        if self.model.round_running or not self.model.is_ready:
            return

        candidate = self.model.current_candidate
        if candidate is None:
            return

        self.model.learner.label(candidate.ref, label)
        self.model.mark_candidate_labelled(candidate.ref)
        self.model.advance_candidate()
        self.model.round_error = None
        self._persist_runtime_labels()
        self.refresh_view()

    def apply_detection_label(self, classifier_id, ref, embedding_space, label):
        """Persist a detection's human label for one compatible classifier.

        This can target a classifier other than the one prepared in Active
        Learning. Only its durable label set is changed; the review queue and
        stored detection scores stay intact. The next round trains on labels.

        Returns (success, status_message) for the Detections workspace bridge.
        """
        if not isinstance(ref, EmbeddingRef) or not isinstance(embedding_space, EmbeddingSpaceKey):
            return False, "Invalid detection reference or embedding space."
        if label is not None and not isinstance(label, BinaryLabel):
            return False, "Invalid human label."
        definition = next(
            (item for item in self.model.classifier_definitions
             if item.classifier_id == classifier_id), None
        )
        if definition is None:
            return False, "That classifier no longer exists."
        if definition.embedding_space != embedding_space:
            return False, (
                f"Cannot label for {definition.name}: its embedding space does not "
                "match this detection scan."
            )
        if self.model.round_running:
            return False, "Wait for the Active Learning round to finish before changing labels."
        if (self.model.selected_classifier_id == classifier_id
                and self.model.status is ActiveLearningStatus.PREPARING):
            return False, "Wait for classifier preparation to finish before changing labels."
        updated = definition.with_label(ref, label)
        if updated is definition:
            return True, f"{definition.name}: label already set; no changes needed."
        updated = replace(updated, weights_stale=self.classifier_store.has_model_state(classifier_id))
        previous = self.model.classifier_definitions
        replacements = tuple(
            updated if item.classifier_id == classifier_id else item
            for item in previous
        )
        try:
            self.classifier_store.save(replacements)
        except (OSError, TypeError, ValueError) as exc:
            return False, f"Could not save label for {definition.name}: {exc}"

        self.model.replace_classifier(updated)
        if self.model.selected_classifier_id == classifier_id and self.model.is_ready:
            if label is None:
                self.model.learner.remove_label(ref)
                self.model.clear_review_disposition(ref)
            else:
                self.model.learner.label(ref, label)
                self.model.mark_candidate_labelled(ref)
        self.model.round_error = None
        self.refresh_view()  # also notifies Detections and updates its label column
        description = label.name.title() if label is not None else "Unlabelled"
        return True, (
            f"{definition.name}: {description} saved for {ref.recording_id}, "
            f"chunk {ref.chunk_index}. Retrain to include this example."
        )

    def apply_detection_labels(self, classifier_id, refs, embedding_space, label):
        """Persist a batch of detection labels with one save/invalidation.

        Returns (success, message). The existing human-label file remains the
        sole source of truth; historical scan scores are not updated.
        """
        if not isinstance(embedding_space, EmbeddingSpaceKey):
            return False, "Invalid detection embedding space."
        if label is not None and not isinstance(label, BinaryLabel):
            return False, "Invalid human label."
        refs = tuple(refs)
        if not refs or any(not isinstance(ref, EmbeddingRef) for ref in refs):
            return False, "Select valid detections before bulk labelling."
        definition = next(
            (item for item in self.model.classifier_definitions
             if item.classifier_id == classifier_id), None,
        )
        if definition is None:
            return False, "That classifier no longer exists."
        if definition.embedding_space != embedding_space:
            return False, f"{definition.name} uses a different embedding space."
        if self.model.round_running:
            return False, "Wait for the Active Learning round to finish."
        if (self.model.selected_classifier_id == classifier_id
                and self.model.status is ActiveLearningStatus.PREPARING):
            return False, "Wait for classifier preparation to finish."

        selected = set(refs)
        previous_labels = {item.ref: item.label for item in definition.labels}
        changed = tuple(ref for ref in selected if previous_labels.get(ref) is not label)
        if not changed:
            return True, f"{definition.name}: all {len(selected):,} selected labels already match."
        updated = definition.with_labels_bulk(selected, label)
        updated = replace(updated, weights_stale=self.classifier_store.has_model_state(classifier_id))
        previous = self.model.classifier_definitions
        replacements = tuple(
            updated if item.classifier_id == classifier_id else item
            for item in previous
        )
        try:
            self.classifier_store.save(replacements)
        except (OSError, TypeError, ValueError) as exc:
            return False, f"Could not save bulk labels for {definition.name}: {exc}"

        self.model.replace_classifier(updated)
        if self.model.selected_classifier_id == classifier_id and self.model.is_ready:
            for ref in changed:
                if label is None:
                    self.model.learner.remove_label(ref)
                    self.model.clear_review_disposition(ref)
                else:
                    self.model.learner.label(ref, label)
                    self.model.mark_candidate_labelled(ref)
        self.model.round_error = None
        self.refresh_view()
        description = label.name.title() if label is not None else "Removed"
        return True, (
            f"{definition.name}: {description} for {len(changed):,} detections "
            f"({len(selected):,} selected). Retrain to apply changes."
        )

    def _persist_runtime_labels(self):
        definition = self.model.selected_classifier
        learner = self.model.learner
        if definition is None or learner is None:
            return

        updated = definition.with_labels_from(learner)
        if updated.labels != definition.labels:
            updated = replace(updated, weights_stale=self.classifier_store.has_model_state(updated.classifier_id))
        updated = with_current_review(updated, self.model)
        if updated == definition:
            return
        replacements = tuple(updated if item.classifier_id == updated.classifier_id else item
                             for item in self.model.classifier_definitions)
        self.classifier_store.save(replacements)
        self.model.replace_classifier(updated)

    def _save_definitions(self):
        self.classifier_store.save(self.model.classifier_definitions)

    def _require_labelable_explorer_ref(self):
        if self.model.round_running:
            return False
        if not self.model.is_ready:
            self.model.round_error = (
                "Prepare a training pipeline before labelling examples"
            )
            self.refresh_view()
            return False
        if self.model.explorer_ref is None:
            self.model.round_error = "Select a chunk in Explorer first"
            self.refresh_view()
            return False
        if not self.model.explorer_is_compatible:
            self.model.round_error = (
                "Explorer is using a different embedding space. Activate the "
                "same pipeline in Explorer before labelling this chunk."
            )
            self.refresh_view()
            return False
        return True

    def scan_corpus_job(self, classifier_definition):
        """Capture a bound pipeline on the UI thread; resolve its cache on a worker."""
        if classifier_definition.embedding_space is None:
            raise ValueError("Train this classifier before scanning.")
        name = classifier_definition.pipeline_name
        if name not in self._definitions:
            raise ValueError("The classifier's bound pipeline is unavailable.")
        definition = self._definitions[name].copy()

        def job():
            return self._resolve_classifier_corpus(definition, classifier_definition)[2]

        return job

    def _resolve_classifier_corpus(self, pipeline_definition, classifier_definition):
        # Preparing a classifier uses cached vectors only. Do not construct an
        # ONNX session just to identify their embedding space; Explorer and
        # actual embedding computation own their executable pipelines.
        started = perf_counter()
        print(f"Preparing classifier cache metadata: {pipeline_definition.name}", flush=True)
        pipeline = self.pipeline_factory.build(pipeline_definition, metadata_only=True)
        print(f"Classifier metadata graph: {perf_counter() - started:.3f}s (no ONNX session)", flush=True)

        try:
            cache_loader = pipeline.get_link(EmbeddingCacheLoader)
            embeddings_creator = pipeline.get_link(EmbeddingsCreator)
        except LookupError as exc:
            raise ValueError(
                "Active Learning requires exactly one EmbeddingCacheLoader "
                "and one EmbeddingsCreator stage"
            ) from exc

        if cache_loader.embeddings_creator is not embeddings_creator:
            raise ValueError(
                "EmbeddingCacheLoader is not configured for the pipeline's "
                "EmbeddingsCreator"
            )

        started = perf_counter()
        embedding_hash = embeddings_creator.get_config_hash()
        pipeline_hash = pipeline.get_config_hash()
        print(f"Classifier cache hash: {perf_counter() - started:.3f}s ({embedding_hash})", flush=True)
        if embedding_hash != pipeline_hash:
            raise ValueError(
                "Active Learning requires the EmbeddingsCreator to be the "
                "final hash-affecting stage in the selected pipeline"
            )

        space = EmbeddingSpaceKey(
            pipeline_hash=embedding_hash,
            embedding_name=embeddings_creator.embedding_name,
        )

        if (
            classifier_definition.embedding_space is not None
            and classifier_definition.embedding_space != space
        ):
            expected = classifier_definition.embedding_space
            raise ValueError(
                f"Classifier {classifier_definition.name!r} is bound to "
                f"{expected.pipeline_hash} / {expected.embedding_name}, but "
                f"the selected pipeline resolves to "
                f"{space.pipeline_hash} / {space.embedding_name}"
            )

        started = perf_counter()
        corpus = EmbeddingCorpusLoader(cache_loader.cache).load(space)
        print(f"Classifier corpus setup: {perf_counter() - started:.3f}s "
              f"(cache: {cache_loader.cache.root_directory})", flush=True)
        return space, cache_loader, corpus

    def _prepare_definition(
        self,
        pipeline_definition: PipelineDefinition,
        classifier_definition: ActiveLearningClassifierDefinition,
    ):
        space, cache_loader, corpus = self._resolve_classifier_corpus(
            pipeline_definition, classifier_definition,
        )
        started = perf_counter()
        classifier = BinaryEmbeddingClassifier(
            classifier_definition.classifier_parameters
        )

        stored_state = self.classifier_store.load_model_state(
            classifier_definition.classifier_id
        )
        print(f"Classifier saved-state read: {perf_counter() - started:.3f}s "
              f"(cache: {cache_loader.cache.root_directory})", flush=True)
        if stored_state is not None:
            started = perf_counter()
            classifier.restore_state(stored_state)
            print(f"Classifier weights restored: {perf_counter() - started:.3f}s", flush=True)
            started = perf_counter()
            print("Checking saved classifier against cached embeddings", flush=True)
            try:
                first_ref = next(iter(corpus.iter_refs()), None)
                if first_ref is not None and corpus.load_refs((first_ref,)).embedding_dimension != classifier.embedding_dimension:
                    raise ValueError("Saved classifier embedding dimension does not match the corpus")
            finally:
                print(f"Classifier cache dimension check: {perf_counter() - started:.3f}s", flush=True)

        learner = ActiveLearner(
            corpus=corpus,
            classifier=classifier,
            parameters=classifier_definition.active_learning_parameters,
            imported_examples=classifier_definition.imported_examples,
        )
        for item in classifier_definition.labels:
            learner.label(item.ref, item.label)

        return _PreparedContext(
            classifier_id=classifier_definition.classifier_id,
            pipeline_name=pipeline_definition.name,
            embedding_space=space,
            cache_root=str(cache_loader.cache.root_directory),
            corpus=corpus,
            learner=learner,
        )

    def _invalidate_pending_prepare(self):
        self._prepare_request_id += 1

    def _invalidate_pending_round(self):
        self._round_request_id += 1
        self._round_learner = None
        self.model.round_running = False

    def refresh_view(self):
        # Skips and detection-side edits also change review dispositions.
        # Navigation/progress heartbeats are no-ops when counts are unchanged.
        definition = self.model.selected_classifier
        if definition is not None:
            updated = with_current_review(definition, self.model)
            if updated != definition:
                try:
                    replacements = tuple(updated if item.classifier_id == updated.classifier_id else item
                                         for item in self.model.classifier_definitions)
                    self.classifier_store.save(replacements)
                    self.model.replace_classifier(updated)
                except (OSError, TypeError, ValueError) as exc:
                    self.model.round_error = f"Could not save review statistics: {exc}"
        self.view.render(self.model)
        self.workspace_state_changed.emit()

    def shutdown(self):
        self.prepare_jobs.shutdown()
        self.round_jobs.shutdown()

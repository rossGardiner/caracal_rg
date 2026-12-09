"""Controller for the Active Learning tab."""

from dataclasses import dataclass, replace
from copy import copy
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
from src import ClassifierDialogs
from src.BinaryEmbeddingClassifier import BinaryEmbeddingClassifier
from src.EmbeddingCacheLoader import EmbeddingCacheLoader
from src.EmbeddingCorpus import EmbeddingSpaceKey
from src.EmbeddingCorpusLoader import EmbeddingCorpusLoader
from src.EmbeddingsCreator import EmbeddingsCreator
from src.LatestJobRunner import LatestJobRunner
from src.LearningMetrics import LearningRound
from src.LearningEdits import commit_definition, set_labels, skip_candidate
from src.ReviewSession import ReviewSession
from src.ImportedPositiveExamples import import_audio, MAX_CLASSIFIER_BYTES
from src.ModelLibrary import (ModelLibrary, compatible, training_compatible, pipeline_signature, signature_key,
                              import_shared_model, refinement_definition)
from src.PipelineController import PipelineController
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

    The controller never owns embedding vectors persistently and never performs
    audio playback.
    """

    import_finished = Signal(str)
    import_failed = Signal(str)
    progress_changed = Signal()
    review_changed = Signal()  # navigation and skip changes, not classifier inference state
    workspace_state_changed = Signal()  # selected/updated classifier info for Detections

    def __init__(
        self,
        *,
        model: ActiveLearningModel,
        dialog_parent,
        pipeline_factory: PipelineFactory,
        pipeline_definitions: tuple[PipelineDefinition, ...],
        classifier_store: ActiveLearningClassifierStore,
        parent=None,
    ):
        super().__init__(parent)

        self.model = model
        self.dialog_parent = dialog_parent
        self.pipeline_factory = pipeline_factory
        self.classifier_store = classifier_store
        self._definitions = {}
        self.recording_context = None
        self._prepare_request_id = 0
        self._round_request_id = 0
        self._import_request_id = 0
        self._round_learner = None
        self._working_learner = None

        self.prepare_jobs = LatestJobRunner(
            name="active-learning-prepare-jobs",
            parent=self,
        )
        self.prepare_jobs.ready.connect(self._prepare_ready)
        self.prepare_jobs.failed.connect(self._prepare_failed)

        self.round_jobs = LatestJobRunner(
            name="active-learning-round-jobs",
            parent=self, exclusive=True,
        )
        self.round_jobs.ready.connect(self._round_ready)
        self.round_jobs.failed.connect(self._round_failed)
        self.round_jobs.progress.connect(self._round_progress)

        self.import_jobs = LatestJobRunner(name="classifier-import", parent=self, exclusive=True)
        self.import_jobs.ready.connect(self._import_ready)
        self.import_jobs.failed.connect(self._import_failed)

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
        if self.is_busy or classifier_id == self.model.selected_classifier_id:
            return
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

    def set_recording_context(self, context):
        self.recording_context = context
        self._invalidate_pending_prepare()
        self.model.clear_prepared_context()
        if self.model.selected_classifier is not None:
            self.model.status = ActiveLearningStatus.SELECTED
            self.model.error = None
        self.refresh_view()

    def can_train_here(self, item):
        context = self.recording_context
        return bool(context and training_compatible(item, context.space, context.signature))

    def can_infer_here(self, item):
        context = self.recording_context
        return bool(item and context and compatible(item, context.space, context.signature))

    def _require_idle(self):
        if self.is_busy:
            raise RuntimeError('Finish the current learning operation first')
        self.classifier_store.assert_current()

    def _publish_new(self, item, state=None, *, revision=None):
        definitions = self.model.classifier_definitions + (item,)
        if state is None:
            self.classifier_store.save(definitions)
        else:
            self.classifier_store.commit_model(definitions, item.classifier_id, state, revision=revision)
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.model.add_classifier(item)
        self.refresh_view()
        return item

    def create_classifier_from_audio(self, name, pipeline_name, examples):
        """Publish a new bound classifier only after its imported data is saved."""
        self._require_idle()
        if any(item.name == name.strip() for item in self.model.classifier_definitions):
            raise ValueError('Classifier name already exists')
        examples = tuple(examples)
        if not examples or self.recording_context is None:
            raise ValueError('Prepare recordings and import positive audio first')
        context = self.recording_context
        item = ActiveLearningClassifierDefinition.create(name).with_binding(
            pipeline_name=pipeline_name, embedding_space=context.space)
        item = replace(item, imported_examples=examples, pipeline_signature=context.signature)
        return self._publish_new(item)

    def add_shared_model(self, source):
        """Start an exclusive import; publish the result through queued Qt slots."""
        if self.is_busy:
            raise RuntimeError('Finish the current learning operation first')
        context = self.recording_context
        definition = self._definitions.get(PipelineController.GUIDED_PIPELINE_NAME)
        job = partial(import_shared_model, source, self.classifier_store,
                      self.model.classifier_definitions,
                      context_signature=context.signature if context else None,
                      pipeline_definition=definition.copy() if definition else None,
                      factory=self.pipeline_factory)
        self._import_request_id += 1
        self.model.library_import_running = True
        try:
            if not self.import_jobs.submit(self._import_request_id, job):
                raise RuntimeError('Classifier import worker is closed')
        except Exception:
            self.model.library_import_running = False
            raise
        self.refresh_view()

    @Slot(int, object)
    def _import_ready(self, request_id, result):
        if request_id != self._import_request_id:
            return
        self.model.library_import_running = False
        item, created = result
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        if created:
            self.model.add_classifier(item)
        else:
            self.model.select_classifier(item.classifier_id)
        self.refresh_view()
        self.import_finished.emit(item.classifier_id)

    @Slot(int, str)
    def _import_failed(self, request_id, message):
        if request_id != self._import_request_id:
            return
        self.model.library_import_running = False
        self.refresh_view()
        self.import_failed.emit(message)

    def create_refinement(self):
        """Preserve the shared model and create an editable, local training copy."""
        self._require_idle()
        source = self.model.selected_classifier
        if not self.can_infer_here(source) or source.weights_stale:
            raise ValueError('A compatible, up-to-date fitted classifier is required')
        state = self.classifier_store.load_model_state(source.classifier_id)
        if state is None:
            raise ValueError('Classifier has no fitted weights')
        item = refinement_definition(source, self.model.classifier_definitions,
                                     self.recording_context.space, PipelineController.GUIDED_PIPELINE_NAME,
                                     revision=self.classifier_store.model_state_signature(source.classifier_id))
        # A refinement starts with weights, not the previous recording references.
        from src.ModelLibrary import validate_state
        return self._publish_new(item, validate_state(state, item.classifier_parameters.hidden_dimension))

    @Slot()
    def export_shared_classifier(self):
        from PySide6.QtWidgets import QFileDialog, QMessageBox
        from src.ModelLibrary import FILTER, EXTENSION
        from src.ErrorDialogs import show_error
        item = self.model.selected_classifier
        if item is None or self.is_busy:
            return
        try:
            self._require_idle()
            state = self.classifier_store.load_model_state(item.classifier_id)
            if state is None or item.weights_stale or not item.pipeline_signature:
                raise ValueError('No up-to-date portable fitted weights')
            filename, _ = QFileDialog.getSaveFileName(self.dialog_parent, 'Export classifier',
                                                     item.name.replace('/', '_').replace('\\', '_') + EXTENSION, FILTER)
            if not filename:
                return
            if not filename.lower().endswith(EXTENSION):
                filename += EXTENSION
            ModelLibrary.export(filename, item, state, self.classifier_store.model_state_signature(item.classifier_id))
            QMessageBox.information(self.dialog_parent, 'Classifier exported', 'Share this file with another user. It contains weights and preprocessing identity, not recordings or training labels.')
        except Exception as exc:
            show_error(self.dialog_parent, 'Export classifier', str(exc))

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
            or not self.can_train_here(definition)
            or self.model.status is ActiveLearningStatus.PREPARING
            or self.model.round_running
        ):
            return

        pipeline_name = self.model.selected_pipeline_name
        pipeline = self._definitions.get(pipeline_name)
        importer = None if pipeline is None else partial(
            import_audio, self.pipeline_factory, pipeline.copy(), definition.embedding_space)
        selected = ClassifierDialogs.prompt_classifier_parameters(self.dialog_parent,
            definition, importer=importer, budget=MAX_CLASSIFIER_BYTES, show_imports=show_imports,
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
            self.classifier_store.save(replacements,
                clear_model_id=definition.classifier_id if architecture_changed else None)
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
        if definition is None or self.is_busy:
            return
        if not ClassifierDialogs.confirm_delete_classifier(self.dialog_parent, definition.name):
            return

        self._invalidate_pending_prepare()
        self._invalidate_pending_round()

        try:
            remaining = tuple(item for item in self.model.classifier_definitions
                              if item.classifier_id != definition.classifier_id)
            self.classifier_store.save(remaining)
            self.model.remove_classifier(definition.classifier_id)
        except (OSError, TypeError, ValueError) as exc:
            self.model.error = f"Could not delete classifier: {exc}"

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
        if self.model.library_import_running:
            return
        classifier_definition = self.model.selected_classifier
        if classifier_definition is None:
            self.model.error = (
                "Select or create a classifier before preparing active learning"
            )
            self.refresh_view()
            return

        if not self.can_train_here(classifier_definition):
            self.model.set_failed('Use a compatible pipeline and create a refinement for these recordings.')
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
                self.recording_context,
            ),
        )

    @Slot()
    def run_round(self, *, find_examples=True, train=True):
        if self.is_busy:
            return
        if not self.model.is_ready:
            self.model.round_error = (
                "Prepare a training pipeline before running active learning"
            )
            self.refresh_view()
            return

        if train and not self.model.positive_label_count:
            self.model.round_error = (
                "Add at least one positive example before running a round"
            )
            self.refresh_view()
            return

        try:
            self.classifier_store.assert_current()
            if not self.can_train_here(self.model.selected_classifier):
                raise ValueError('Classifier does not belong to this training corpus')
        except (OSError, ValueError) as exc:
            self.model.round_error = str(exc)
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
        # Keep the published learner intact until the round has completed and
        # been saved. fit() swaps in a new network rather than training the old
        # network in place; only the lightweight wrappers need copying.
        self._round_learner = learner
        working = copy(learner)
        working.classifier = copy(learner.classifier)
        self._working_learner = working
        self.model.start_round()
        self.refresh_view()

        self.round_jobs.submit(
            request_id,
            partial(
                working.run_round,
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
    def label_current_candidate_positive(self):
        return self._label_current_candidate(BinaryLabel.POSITIVE)

    @Slot()
    def label_current_candidate_negative(self):
        return self._label_current_candidate(BinaryLabel.NEGATIVE)

    @Slot()
    def skip_current_candidate(self):
        success, message = skip_candidate(self.model, self.classifier_store)
        if success:
            self.review_changed.emit()
        return success, message

    @Slot()
    def previous_candidate(self):
        if self.model.round_running:
            return
        self.move_review(self.model.review_index - 1)

    def move_review(self, index):
        if self.is_busy:
            return
        previous = self.model.review_index
        self.model.move_review(index)
        if self.model.review_index != previous:
            self.review_changed.emit()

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
            commit_definition(self.model, self.classifier_store, definition)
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
        self.progress_changed.emit()

    @Slot(int, object)
    def _round_ready(self, request_id: int, result):
        if request_id != self._round_request_id:
            return
        if self.model.learner is not self._round_learner:
            return
        if not isinstance(result, ActiveLearningRoundResult):
            self._working_learner = None
            self._round_learner = None
            self.model.set_round_failed(
                "Active learning returned an invalid round result"
            )
            self.refresh_view()
            return

        try:
            definition = self.model.selected_classifier
            trained = result.training is not None
            updated = replace(definition,
                              learning_history=definition.learning_history + (LearningRound.from_result(definition, result),),
                              learning_probes=result.probe_refs,
                              learning_label_edits=0 if trained else definition.learning_label_edits,
                              weights_stale=False if trained else definition.weights_stale)
            if result.review_queue:
                ReviewSession.for_round(updated, result.review_queue)
            if trained:
                state = self._working_learner.classifier.export_state()
                replacements = tuple(updated if item.classifier_id == definition.classifier_id else item
                                     for item in self.model.classifier_definitions)
                self.classifier_store.commit_model(replacements, definition.classifier_id, state)
                self.model.replace_classifier(updated)
            else:
                commit_definition(self.model, self.classifier_store, updated)
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            message = f"Round completed, but classifier could not be saved: {exc}"
            self._working_learner = None
            self._round_learner = None
            self.model.set_round_failed(message)
            self.refresh_view()
            return

        self.model.learner = self._working_learner
        self._working_learner = None
        self._round_learner = None
        self.model.set_round_result(result)
        self.refresh_view()

    @Slot(int, str)
    def _round_failed(self, request_id: int, message: str):
        if request_id != self._round_request_id:
            return
        if self.model.learner is not self._round_learner:
            return

        self._working_learner = None
        self._round_learner = None
        self.model.set_round_failed(f"Could not run active learning: {message}")
        self.refresh_view()

    def _label_current_candidate(self, label: BinaryLabel):
        candidate = self.model.current_candidate
        if candidate is None:
            return False, 'No review candidate selected.'
        return self.set_labels(self.model.selected_classifier_id, (candidate.ref,),
                               self.model.bound_embedding_space, label, advance_review=True)

    def set_labels(self, classifier_id, refs, embedding_space, label, *, advance_review=False):
        success, changed, message = set_labels(
            self.model, self.classifier_store, classifier_id, refs, embedding_space,
            label, advance_review=advance_review)
        if success:
            if changed:
                self.refresh_view()
            else:
                self.review_changed.emit()
        return success, message

    def scan_corpus_job(self, classifier_definition):
        """Capture the current project's corpus, never the original training path."""
        context = self.recording_context
        if not self.can_infer_here(classifier_definition):
            raise ValueError('Classifier requires a different embedding pipeline')
        definition = self._definitions[PipelineController.GUIDED_PIPELINE_NAME].copy()
        return lambda: self._resolve_classifier_corpus(definition, classifier_definition, context=context, inference=True)[2]

    def _resolve_classifier_corpus(self, pipeline_definition, classifier_definition, *, context, inference=False):
        # Preparing a classifier uses cached vectors only. Do not construct an
        # ONNX session just to identify their embedding space; playback and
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

        signature = signature_key(pipeline_signature(pipeline_definition, self.pipeline_factory))
        if context is None or context.space != space or context.signature != signature:
            raise ValueError('The prepared recording inventory or model has changed. Refresh preparation.')
        valid = compatible if inference else training_compatible
        if not valid(classifier_definition, space, signature):
            raise ValueError('Classifier is incompatible with this corpus')

        started = perf_counter()
        corpus = EmbeddingCorpusLoader(cache_loader.cache, recording_ids=context.packets).load(space)
        print(f"Classifier corpus setup: {perf_counter() - started:.3f}s "
              f"(cache: {cache_loader.cache.root_directory})", flush=True)
        return space, cache_loader, corpus

    def _prepare_definition(
        self,
        pipeline_definition: PipelineDefinition,
        classifier_definition: ActiveLearningClassifierDefinition,
        context,
    ):
        space, cache_loader, corpus = self._resolve_classifier_corpus(
            pipeline_definition, classifier_definition, context=context,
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
        self._working_learner = None
        self.model.round_running = False

    def refresh_view(self):
        """Notify observers only; rendering and navigation never save labels."""
        self.workspace_state_changed.emit()

    @property
    def is_busy(self):
        return (self.model.library_import_running or self.model.status is ActiveLearningStatus.PREPARING
                or self.model.round_running)

    @property
    def background_jobs(self):
        return (self.prepare_jobs, self.round_jobs, self.import_jobs)

    def shutdown(self):
        self._import_request_id += 1
        self.model.library_import_running = False
        self.import_jobs.shutdown()
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.blockSignals(True)
        self.prepare_jobs.shutdown()
        self.round_jobs.shutdown()

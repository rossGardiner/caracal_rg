"""Controller for the Active Learning tab."""

from dataclasses import dataclass, replace
from copy import copy
from functools import partial
from threading import Event
from time import perf_counter

from PySide6.QtCore import QObject, Signal, Slot

from src.ActiveLearner import (
    ActiveLearner,
    ActiveLearningProgress,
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
from src.EmbeddingCorpus import EmbeddingSpaceKey, RefExclusions
from src.ConfidenceIndex import ConfidenceIndex
from src.CachedEmbeddingSource import open_embedding_corpus
from src.EmbeddingsCreator import EmbeddingsCreator
from src.LatestJobRunner import LatestJobRunner
from src import ClassifierOperations as operations
from src.ImportedPositiveExamples import import_audio, MAX_CLASSIFIER_BYTES
from src.ModelLibrary import (compatible, training_compatible,
                              import_shared_model)
from src.ProcessingIdentity import signature_key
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


def _indexed_round(job):
    scores = ConfidenceIndex()
    try:
        result, updated = job(score_callback=scores.add)
        return result, updated, scores.finish()
    except Exception:
        scores.close()
        raise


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

    confidence_ready = Signal(object, str)
    classifier_added = Signal(str)
    import_failed = Signal(str)
    model_library_ready = Signal(object)
    label_edit_finished = Signal(bool, str)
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
        model_library_root=None,
        parent=None,
    ):
        super().__init__(parent)

        self.model = model
        self.dialog_parent = dialog_parent
        self.pipeline_factory = pipeline_factory
        self.classifier_store = classifier_store
        from src.ModelLibrary import published_library_root
        self.model_library_root = published_library_root() if model_library_root is None else model_library_root
        self._definitions = {}
        self.recording_context = None
        self._prepare_request_id = 0
        self._round_request_id = 0
        self._library_request_id = 0
        self._round_learner = None
        self._working_learner = None
        self._library_completion = None
        self._deferred_context = ()
        self._deferred_pipelines = None

        self._scores = None
        self._score_key = None
        self._score_catalog = None
        self._score_request = 0
        self._score_cancel = Event()
        self.confidence_jobs = LatestJobRunner(name="confidence-browser", parent=self)
        self.confidence_jobs.ready.connect(self._scores_ready)
        self.confidence_jobs.failed.connect(self._scores_failed)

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

        self.library_jobs = LatestJobRunner(name="classifier-library", parent=self, exclusive=True)
        self.library_jobs.ready.connect(self._library_ready)
        self.library_jobs.failed.connect(self._library_failed)

        self.set_pipeline_definitions(pipeline_definitions)

    @Slot(object)
    def set_pipeline_definitions(self, definitions):
        definitions = tuple(definitions)
        if self.model.round_running:
            self._deferred_pipelines = definitions
            return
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
        if self.model.round_running:
            self._deferred_context = (context,)
            return
        if self.recording_context is context:
            return
        self._discard_scores()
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

    def _submit_library(self, operation, job, completion):
        self._require_idle()
        self._library_request_id += 1
        self._library_completion = completion
        self.model.library_operation_running = True
        self.model.library_operation = operation
        try:
            if not self.library_jobs.submit(self._library_request_id, job):
                raise RuntimeError('Classifier library worker is closed')
        except Exception:
            self.model.library_operation_running = False
            self.model.library_operation = ''
            self._library_completion = None
            raise
        self.refresh_view()

    def _publish_new(self, result):
        item, created = result
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        if created:
            self.model.add_classifier(item)
        else:
            self.model.select_classifier(item.classifier_id)
        return item.classifier_id

    def create_classifier_from_audio(self, name, pipeline_name, examples):
        """Create a classifier seeded with positive audio."""
        examples = tuple(examples)
        if not examples:
            raise ValueError('Import positive audio first')
        self._create_untrained_classifier(name, pipeline_name, examples)

    def create_classifier_random(self, name, pipeline_name):
        """Create an untrained classifier for random review, without seed audio."""
        self._create_untrained_classifier(name, pipeline_name, ())

    def _create_untrained_classifier(self, name, pipeline_name, examples):
        self._require_idle()
        if any(item.name == name.strip() for item in self.model.classifier_definitions):
            raise ValueError('Classifier name already exists')
        context = self.recording_context
        if context is None:
            raise ValueError('Prepare recordings first')
        item = ActiveLearningClassifierDefinition.create(name).with_binding(
            pipeline_name=pipeline_name, embedding_space=context.space)
        item = replace(item, imported_examples=examples, pipeline_signature=context.signature)
        self._submit_library("Creating classifier", partial(operations.save_new, self.classifier_store,
                             self.model.classifier_definitions, item), self._publish_new)

    def add_shared_model(self, source, *, working_name=None):
        """Start an exclusive import; publish the result through queued Qt slots."""
        if self.is_busy:
            raise RuntimeError('Finish the current learning operation first')
        context = self.recording_context
        job = partial(import_shared_model, source, self.classifier_store,
                      self.model.classifier_definitions,
                      context_signature=context.signature if context else None,
                      working_name=working_name,
                      working_space=context.space if context else None,
                      working_pipeline=PipelineController.GUIDED_PIPELINE_NAME)
        self._submit_library("Importing classifier", job, self._publish_new)

    def browse_model_library(self):
        from src.ModelLibrary import available_models
        context = self.recording_context
        job = partial(available_models, self.model_library_root,
                      context.signature if context else None)
        self._submit_library('Reading model library', job, self._model_library_loaded)

    def _model_library_loaded(self, entries):
        self.model_library_ready.emit(entries)

    def publish_selected_classifier(self, name):
        item = self.model.selected_classifier
        if item is None or self.is_busy:
            return
        if (not self.classifier_store.cached_model_revision(item.classifier_id)
                or item.weights_stale or not item.pipeline_signature):
            raise ValueError('Train the classifier on its latest labels before publishing')
        self._submit_library('Saving to model library', partial(operations.publish_model,
                             self.classifier_store, item, name, self.model_library_root), self._model_published)

    def _model_published(self, destination):
        from PySide6.QtWidgets import QMessageBox
        QMessageBox.information(self.dialog_parent, 'Saved to model library',
            f'{destination.stem} is available in the model library.\n'
            'Your project classifier is unchanged.')

    @Slot(int, object)
    def _library_ready(self, request_id, result):
        if request_id != self._library_request_id:
            return
        completion, self._library_completion = self._library_completion, None
        self.model.library_operation_running = False
        self.model.library_operation = ''
        new_classifier_id = completion(result) if completion is not None else None
        self.refresh_view()
        if new_classifier_id is not None:
            self.classifier_added.emit(new_classifier_id)

    @Slot(int, str)
    def _library_failed(self, request_id, message):
        if request_id != self._library_request_id:
            return
        operation = self.model.library_operation
        self.model.library_operation_running = False
        self.model.library_operation = ''
        self._library_completion = None
        self.refresh_view()
        if operation == "Importing classifier":
            self.import_failed.emit(message)
        else:
            from src.ErrorDialogs import show_error
            if operation == "Saving review decision":
                self.label_edit_finished.emit(False, message)
            show_error(self.dialog_parent, operation, message)
            if operation == "Reading model library":
                # Audio-based creation is still available if the library cannot be read.
                self.model_library_ready.emit(())

    def create_refinement(self):
        self._require_idle()
        source = self.model.selected_classifier
        if not self.can_infer_here(source) or source.weights_stale:
            raise ValueError('A compatible, up-to-date fitted classifier is required')
        self._submit_library("Creating training copy", partial(operations.refine,
            self.classifier_store, self.model.classifier_definitions, source,
            self.recording_context.space, PipelineController.GUIDED_PIPELINE_NAME), self._publish_new)

    def select_training_run(self, revision, *, run_number=None):
        definition = self.model.selected_classifier
        if definition is None or self.is_busy:
            return

        def publish(updated):
            self.model.review_sessions.pop(updated.classifier_id, None)
            self._apply_classifier_change(updated)

        self._submit_library("Selecting training run", partial(self.classifier_store.select_revision,
            definition, revision, run_number=run_number), publish)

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
            or self.is_busy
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
            or self.is_busy
        ):
            return

        self._submit_library("Saving classifier settings", partial(operations.save_settings, self.classifier_store,
            self.model.classifier_definitions, definition, selected, pipeline_name), self._apply_classifier_change)

    def _apply_classifier_change(self, updated):
        if updated is self.model.selected_classifier:
            return
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.model.replace_classifier(updated)
        self.model.clear_prepared_context()
        self.model.status = (ActiveLearningStatus.SELECTED if self.model.selected_pipeline_name is not None
                             else ActiveLearningStatus.UNCONFIGURED)
        self.model.error = None

    @Slot()
    def delete_selected_classifier(self):
        definition = self.model.selected_classifier
        if definition is None or self.is_busy:
            return
        if not ClassifierDialogs.confirm_delete_classifier(self.dialog_parent, definition.name):
            return

        remaining = tuple(item for item in self.model.classifier_definitions
                          if item.classifier_id != definition.classifier_id)
        self._submit_library("Deleting classifier", partial(self.classifier_store.save, remaining),
                             lambda _: self.model.remove_classifier(definition.classifier_id))

    @Slot(str)
    def select_pipeline(self, name: str):
        if self.is_busy:
            return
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
        if self.is_busy:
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
    def run_round(self, *, find_examples=True, train=True, preferred_bins=None):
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
            if not self.can_train_here(self.model.selected_classifier):
                raise ValueError('Classifier does not belong to this training corpus')
        except (OSError, ValueError) as exc:
            self.model.round_error = str(exc)
            self.refresh_view()
            return
        learner = self.model.learner
        if not train and self.model.positive_label_count and (
                not learner.classifier.is_fitted or self.model.selected_classifier.weights_stale):
            self.model.round_error = "Train the latest labels before finding examples."
            self.refresh_view()
            return
        try:
            catalog = self.model.partitions
            held_out = catalog.training_exclusions(self.model.selected_classifier_id, self.recording_context)
            partition_number = dict(catalog.stability).get(self.model.selected_classifier_id)
            reference = catalog.get(partition_number).refs if partition_number is not None else ()
        except ValueError as exc:
            self.model.round_error = str(exc)
            self.refresh_view()
            return
        self.cancel_confidence_request()
        self._round_request_id += 1
        request_id = self._round_request_id
        # Keep the published learner intact until the round has completed and
        # been saved. fit() swaps in a new network rather than training the old
        # network in place; only the lightweight wrappers need copying.
        self._round_learner = learner
        working = copy(learner)
        working.classifier = copy(learner.classifier)
        working.excluded_refs = held_out
        working.reference_partition = reference
        self._working_learner = working
        self.model.start_round()
        self.refresh_view()

        job = partial(
            operations.run_and_commit_round, self.classifier_store, self.model.classifier_definitions,
            self.model.selected_classifier, working,
            find_examples=find_examples, train=train, test_partitions=catalog.tests,
            preferred_bins=preferred_bins,
            progress_callback=partial(self.round_jobs.report_progress, request_id),
        )
        try:
            if not self.round_jobs.submit(request_id, partial(_indexed_round, job)):
                raise RuntimeError("Learning worker is closed")
        except Exception as exc:
            self._round_failed(request_id, str(exc))

    @Slot()
    def find_examples(self, *, preferred_bins=None):
        self.run_round(train=False, preferred_bins=preferred_bins)

    @Slot()
    def label_current_candidate_positive(self):
        return self._label_current_candidate(BinaryLabel.POSITIVE)

    @Slot()
    def label_current_candidate_negative(self):
        return self._label_current_candidate(BinaryLabel.NEGATIVE)

    @Slot()
    def skip_current_candidate(self):
        return self._start_label_edit(None)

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

        # Trainable classifiers already have an explicit binding. Preparation
        # is a read-only latest-request-wins operation, never a library write.
        definition = self.model.selected_classifier
        if (definition.embedding_space != prepared.embedding_space
                or definition.pipeline_name != prepared.pipeline_name):
            self.model.set_failed("Classifier binding changed during preparation")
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
        result, updated, scores = result
        self._discard_scores()
        self.model.replace_classifier(updated)
        self._scores = scores
        self._score_key = self.confidence_key
        self._score_catalog = self.model.partitions
        self.model.learner = self._working_learner
        self._working_learner = None
        self._round_learner = None
        self.model.set_round_result(result)
        self._apply_deferred_context()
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
        self._apply_deferred_context()
        self.refresh_view()

    def _apply_deferred_context(self):
        pipelines, self._deferred_pipelines = self._deferred_pipelines, None
        context, self._deferred_context = self._deferred_context, ()
        if pipelines is not None:
            self.set_pipeline_definitions(pipelines)
        if context:
            self.set_recording_context(context[0])

    def _label_current_candidate(self, label: BinaryLabel):
        candidate = self.model.current_candidate
        if candidate is None:
            return False, 'No review candidate selected.'
        return self.set_labels(self.model.selected_classifier_id, (candidate.ref,),
                               self.model.bound_embedding_space, label, advance_review=True)

    def set_labels(self, classifier_id, refs, embedding_space, label, *, advance_review=False):
        return self._start_label_edit((classifier_id, tuple(refs), embedding_space, label),
                                      advance_review=advance_review)

    def _start_label_edit(self, args, *, advance_review=False):
        if self.is_busy:
            return False, 'Wait for the current learning operation to finish.'
        if args is not None and args[3] is not None:
            try:
                held_out = self.model.partitions.training_exclusions(args[0], self.recording_context)
                if any(ref in held_out for ref in args[1]):
                    return False, 'Choose chunks from the classifier’s selected Train partitions.'
            except ValueError as exc:
                return False, str(exc)
        snapshot = copy(self.model)
        snapshot.review_sessions = dict(self.model.review_sessions)
        original_learner = snapshot.learner

        def publish(result):
            edited, changed, message = result
            self.model.classifier_definitions = edited.classifier_definitions
            self.model.review_sessions = edited.review_sessions
            if self.model.learner is original_learner:
                self.model.learner = edited.learner
            self.model.round_error = edited.round_error
            self.review_changed.emit()
            self.label_edit_finished.emit(True, message)

        try:
            self._submit_library("Saving review decision", partial(operations.edit_snapshot, snapshot,
                self.classifier_store, args, advance_review=advance_review, context=self.recording_context), publish)
        except Exception as exc:
            return False, str(exc)
        return True, 'Saving review decision…'

    @property
    def confidence_key(self):
        """The plotted run remains fixed while the user reviews its examples."""
        item = self.model.selected_classifier
        if item is None or not item.current_run:
            return None
        row = item.learning_history[item.current_run - 1]
        if not any(row.confidence_counts):
            return None
        return (item.classifier_id, item.current_run, row.timestamp,
                id(self.model.partitions), id(self.recording_context))

    def cancel_confidence_request(self):
        self._score_request += 1
        self._score_cancel.set()

    def _discard_scores(self):
        self.cancel_confidence_request()
        if self._scores is not None:
            self._scores.close()
        self._scores = self._score_key = self._score_catalog = None

    def request_confidence_scores(self):
        """Use the scored snapshot, or rebuild a saved histogram's rows off the GUI thread."""
        item = self.model.selected_classifier
        key = self.confidence_key
        catalog = self.model.partitions
        if not key or self.is_busy or not self.can_train_here(item):
            self.confidence_ready.emit(None, 'Select a run with matching recordings.')
            return
        if self._scores is not None and self._score_key == key and self._score_catalog is catalog:
            self.confidence_ready.emit(self._scores, self._scores.error)
            return

        self._discard_scores()
        pipeline = self._definitions.get(item.pipeline_name or PipelineController.GUIDED_PIPELINE_NAME)
        if pipeline is None:
            self.confidence_ready.emit(None, 'The training pipeline is unavailable.')
            return
        pipeline = pipeline.copy()
        context = self.recording_context
        self._score_key = key
        self._score_catalog = catalog
        cancelled = self._score_cancel = Event()

        def check_cancelled(*_):
            if cancelled.is_set():
                raise InterruptedError('Chunk browser closed')

        def rebuild():
            check_cancelled()
            learner = self._prepare_definition(pipeline, item, context).learner
            held_out = catalog.training_exclusions(item.classifier_id, context)
            reserved = RefExclusions(frozenset(item.learning_probes.global_refs), held_out)
            return ConfidenceIndex.rebuild(learner.eligible_scores(reserved, check_cancelled))

        self.confidence_jobs.submit(self._score_request, rebuild)

    @Slot(int, object)
    def _scores_ready(self, request, scores):
        if (request != self._score_request
                or self._score_key != self.confidence_key
                or self._score_catalog is not self.model.partitions):
            scores.close()
            return
        self._scores = scores
        self.confidence_ready.emit(scores, scores.error)

    @Slot(int, str)
    def _scores_failed(self, request, error):
        if request == self._score_request:
            self.confidence_ready.emit(None, error)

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
        print(f"Classifier processing hash: {perf_counter() - started:.3f}s ({embedding_hash})", flush=True)
        if embedding_hash != pipeline_hash:
            raise ValueError(
                "Active Learning requires the EmbeddingsCreator to be the "
                "final hash-affecting stage in the selected pipeline"
            )

        space = EmbeddingSpaceKey(
            pipeline_hash=embedding_hash,
            embedding_name=embeddings_creator.embedding_name,
        )

        signature = signature_key(embeddings_creator.processing_signature)
        if context is None or context.space != space or context.signature != signature:
            raise ValueError('The prepared recording inventory or model has changed. Refresh preparation.')
        valid = compatible if inference else training_compatible
        if not valid(classifier_definition, space, signature):
            raise ValueError('Classifier is incompatible with this corpus')

        started = perf_counter()
        # Training and inference consume the prepared embedding snapshot only.
        # Explicit inventory refresh owns source-file revalidation.
        cache_loader.cache.bind_recordings(context.packets.values())
        corpus = open_embedding_corpus(cache_loader.cache, space, recording_ids=context.packets)
        print(f"Classifier corpus setup: {perf_counter() - started:.3f}s "
              f"(cache: {cache_loader.cache.path})", flush=True)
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
              f"(cache: {cache_loader.cache.path})", flush=True)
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
            cache_root=str(cache_loader.cache.path),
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
        return (self.model.library_operation_running or self.model.status is ActiveLearningStatus.PREPARING
                or self.model.round_running)

    @property
    def background_jobs(self):
        return (self.prepare_jobs, self.round_jobs, self.library_jobs, self.confidence_jobs)

    def shutdown(self):
        self._library_request_id += 1
        self.model.library_operation_running = False
        self._library_completion = None
        self._discard_scores()
        self.confidence_jobs.shutdown()
        self.library_jobs.shutdown()
        self._invalidate_pending_prepare()
        self._invalidate_pending_round()
        self.blockSignals(True)
        self.prepare_jobs.shutdown()
        self.round_jobs.shutdown()

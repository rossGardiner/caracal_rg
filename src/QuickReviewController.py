"""Coordinate the standalone pop-out for active learning and detection audio."""

from functools import partial

from PySide6.QtCore import QObject, Slot
from PySide6.QtWidgets import QMessageBox

from src.LatestJobRunner import LatestJobRunner
from src.LearningActions import review_start_index
from src.QuickReviewAudio import ReviewChunk


class QuickReviewController(QObject):
    """Present one persistent review batch or a read-only audio preview.

    Audio is fetched from a shared recording context. Selection changes invalidate old
    worker results, so late reads cannot show/label a different candidate.
    """

    def __init__(self, *, view, active_learning_controller, parent=None):
        super().__init__(parent)
        self.view = view
        self.active_learning = active_learning_controller
        self.context = None
        self._request_id = 0
        self._selection_key = None
        self._detection = None  # (embedding space, reference) or active-learning mode

        self.jobs = LatestJobRunner(name="quick-review-audio", parent=self)
        self.jobs.ready.connect(self._chunk_ready)
        self.jobs.failed.connect(self._chunk_failed)
        self.view.positive_requested.connect(self.label_positive)
        self.view.negative_requested.connect(self.label_negative)
        self.view.skip_requested.connect(self.skip)
        self.view.back_requested.connect(self.back)
        self.view.closed.connect(self._window_closed)
        self.view.finish_requested.connect(self.view.close)
        self.active_learning.workspace_state_changed.connect(self.refresh)
        self.active_learning.review_changed.connect(self.refresh)

    def set_recording_context(self, context):
        if self.context is context:
            return
        self.context = context
        self._reset_selection()
        self.refresh(force=True)

    @Slot()
    def show(self):
        model = self.active_learning.model
        if self.active_learning.is_busy or not model.review_queue:
            return
        self._detection = None
        index = review_start_index(model)
        if model.review_index != index:
            self.active_learning.move_review(index)
        self.view.set_detection_mode(False)
        self.view.finish_button.show()
        self._show_window()

    def show_detection(self, space, ref):
        """Listen to a detection without modifying the active-learning queue."""
        self._detection = (space, ref)
        self.view.set_detection_mode(True)
        self.view.finish_button.hide()
        self._show_window()

    def show_training_example(self, space, ref):
        self.show_detection(space, ref)
        self.view.setWindowTitle("Training example audio")

    def show_recording_preview(self, space, ref):
        self.show_detection(space, ref)
        self.view.setWindowTitle("Recording preview")

    def _show_window(self):
        self.view.show()
        self.view.raise_()
        self.view.activateWindow()
        self.refresh(force=True)

    def refresh(self, *, force=False):
        if not self.view.isVisible():
            return
        if self._detection is not None:
            self._refresh_detection(force=force)
            return
        model = self.active_learning.model
        counts = model.review_summary
        self.view.set_review_progress(counts.total, counts.positive, counts.negative, counts.skipped)
        self.view.set_back_enabled(
            not self.active_learning.is_busy
            and model.can_go_previous_candidate
        )
        candidate = model.current_candidate
        if candidate is None or self.active_learning.is_busy:
            self._reset_selection()
            if model.library_operation_running:
                status = model.library_operation + "…"
            elif model.round_running:
                status = "Learning round running…"
            elif model.review_queue and candidate is None:
                status = (f"End of batch — {counts.remaining} unreviewed. Close and resume to revisit them."
                          if counts.remaining else "Review queue complete.")
            else:
                status = "Prepare a classifier and run a learning round to review candidates."
            self.view.set_candidate_summary("Quick Review")
            self.view.clear_chunk(status, can_skip=False, busy=self.active_learning.is_busy)
            return

        position = model.review_position
        label = model.current_candidate_label
        if label is not None:
            disposition = f"Label: {label.name.title()}"
        elif model.current_candidate_is_skipped:
            disposition = "Skipped"
        else:
            disposition = "Unreviewed"
        score = ('Random example' if candidate.probability is None else
                 f'score {candidate.probability:.3f}')
        self.view.set_candidate_summary(
            f"Candidate {position[0]} / {position[1]}  ·  "
            f"{candidate.ref.recording_id}  ·  chunk {candidate.ref.chunk_index}  ·  "
            f"{score}  ·  {disposition}"
        )
        self._request_chunk(model.bound_embedding_space, candidate.ref,
                            model.review_session.identity,
                            can_skip=True, force=force)

    def _refresh_detection(self, *, force=False):
        space, ref = self._detection
        catalog = self.active_learning.model.partitions
        try:
            number = catalog.membership(self.context).get(ref, 0) if self.context and self.context.space == space else None
        except ValueError:
            number = None
        if isinstance(number, tuple):
            number = ", ".join(map(str, number))
        suffix = f"  ·  partition {number}" if number is not None else ""
        self.view.set_candidate_summary(f"{ref.recording_id}  ·  chunk {ref.chunk_index}{suffix}")
        self._request_chunk(space, ref, "detection", can_skip=False, force=force)

    def _request_chunk(self, space, ref, selection, *, can_skip, force):
        context = self.context
        key = (selection, space, ref, id(context))
        if key == self._selection_key and not force:
            return
        self._request_id += 1
        self._selection_key = key
        if context is None or context.space != space:
            self.view.clear_chunk("The matching recording inventory is unavailable.",
                                  can_skip=can_skip)
            return
        self.view.clear_chunk("Loading spectrogram and audio…", can_skip=can_skip, busy=True)
        self.jobs.submit(self._request_id, partial(context.load_chunk, ref))

    @Slot(int, object)
    def _chunk_ready(self, request_id, chunk):
        if request_id != self._request_id or not self.view.isVisible():
            return
        if self._detection is not None:
            space, ref = self._detection
            if (isinstance(chunk, ReviewChunk) and chunk.ref == ref
                    and self.context is not None and self.context.space == space):
                self.view.set_chunk(chunk)
            return
        candidate = self.active_learning.model.current_candidate
        if (not isinstance(chunk, ReviewChunk) or candidate is None
                or candidate.ref != chunk.ref or self.context is None
                or self.context.space != self.active_learning.model.bound_embedding_space):
            return
        self.view.set_chunk(chunk)

    @Slot(int, str)
    def _chunk_failed(self, request_id, message):
        if request_id != self._request_id or not self.view.isVisible():
            return
        self.view.clear_chunk(
            f"Could not load {'review' if self._detection is None else 'detection'} audio: {message}",
            can_skip=self._detection is None,
        )

    def _can_label_loaded(self):
        if self._detection is not None:
            return False
        model = self.active_learning.model
        candidate = model.current_candidate
        return (
            self.view.isVisible() and not self.active_learning.is_busy and candidate is not None
            and self.context is not None and self.context.space == model.bound_embedding_space
            and self.view.loaded_ref == candidate.ref
        )

    @Slot()
    def label_positive(self):
        if self._can_label_loaded():
            self._report_edit(self.active_learning.label_current_candidate_positive())

    @Slot()
    def label_negative(self):
        if self._can_label_loaded():
            self._report_edit(self.active_learning.label_current_candidate_negative())

    @Slot()
    def skip(self):
        if self._detection is None and self.view.isVisible():
            # Skipping never deletes a previously saved training label.
            self._report_edit(self.active_learning.skip_current_candidate())

    def _report_edit(self, result):
        if result is not None and not result[0]:
            QMessageBox.warning(self.view, 'Could not save review', result[1])

    @Slot()
    def back(self):
        model = self.active_learning.model
        if (self._detection is None and self.view.isVisible() and not self.active_learning.is_busy and model.can_go_previous_candidate):
            # Do not clear a label just because the user revisits an example.
            self.active_learning.previous_candidate()

    @Slot()
    def _window_closed(self):
        self._reset_selection()

    def _reset_selection(self):
        self._request_id += 1
        self._selection_key = None

    @property
    def background_jobs(self):
        return (self.jobs,)

    def shutdown(self):
        self._reset_selection()
        self.view.stop_audio()
        self.jobs.shutdown()

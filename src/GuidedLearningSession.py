"""UI-independent orchestration for one guided active-learning session.

Human labels remain owned by ActiveLearningController. This only decides when
to prepare, train, review or finish; it never starts a worker itself.
"""


class GuidedLearningSession:
    def __init__(self, classifier_id):
        self.classifier_id = classifier_id
        self.phase = 'preparing'
        self.finish_requested = False
        self.review_labels = ()
        self.message = ''

    def finish(self):
        self.finish_requested = True

    def abort(self, message):
        return self._stop(message)

    def _stop(self, message):
        self.phase = 'finished'
        self.message = message
        return 'finish'

    def _train(self, *, final=False):
        self.phase = 'final' if final else 'training'
        return 'train'

    def advance(self, model):
        if self.phase == 'finished':
            return None
        if model.selected_classifier_id != self.classifier_id:
            return self._stop('Classifier selection changed. Learning stopped.')
        if model.round_error or model.error:
            return self._stop(model.round_error or model.error)
        if model.round_running or model.status.name == 'PREPARING':
            return None
        if not model.is_ready:
            return self._stop('Could not prepare this classifier.')
        definition = model.selected_classifier
        if self.phase == 'preparing':
            if self.finish_requested:
                return self._stop('Learning stopped.')
            if not model.can_run_round:
                return self._stop('Add positive audio or a fitted model before training.')
            return self._train()
        if self.phase in ('training', 'final'):
            if model.last_round_result is None:
                return self._stop('Learning round did not complete.')
            if self.finish_requested or self.phase == 'final' or not model.review_queue:
                return self._completed(definition)
            self.review_labels = definition.labels
            self.phase = 'reviewing'
            return 'review'
        if self.phase == 'reviewing':
            if not self.finish_requested and model.current_candidate is not None:
                return None
            changed = definition.labels != self.review_labels
            if self.finish_requested:
                # A partial review must be fitted before detections can use it.
                if definition.weights_stale and model.positive_label_count and model.can_run_round:
                    return self._train(final=True)
                return self._completed(definition)
            if changed and model.can_run_round:
                return self._train()
            # All skipped, or no new labels: don't rescore the same queue forever.
            return self._completed(definition)
        return None

    def _completed(self, definition):
        if definition.weights_stale:
            return self._stop('Learning paused: label a positive example before the updated classifier can be used for detections.')
        return self._stop('Learning complete. Your classifier is ready to scan.')

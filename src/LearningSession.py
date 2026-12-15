"""UI-independent orchestration of one explicitly requested learning action."""


class LearningSession:
    def __init__(self, classifier_id, *, train=True, preferred_bins=None):
        self.classifier_id = classifier_id
        self.train = train
        self.preferred_bins = preferred_bins
        self.phase = 'preparing'
        self.message = ''

    def abort(self, message):
        self.phase = 'finished'
        self.message = message
        return 'finish'

    def advance(self, model):
        if self.phase == 'finished':
            return None
        if model.selected_classifier_id != self.classifier_id:
            return self.abort('Classifier selection changed.')
        if model.round_error or model.error:
            return self.abort(model.round_error or model.error)
        if model.round_running or model.status.name == 'PREPARING':
            return None
        if not model.is_ready:
            return self.abort('Could not prepare this classifier.')
        if self.phase == 'preparing':
            if self.train and not model.positive_label_count:
                return self.abort('Add positive examples before training.')
            if not self.train and model.positive_label_count and not model.learner.classifier.is_fitted:
                return self.abort('Train the classifier before finding examples.')
            self.phase = 'running'
            return 'train' if self.train else 'find'
        if model.last_round_result is None:
            return self.abort('Learning round did not complete.')
        if self.preferred_bins is not None and model.review_queue:
            counts = model.last_round_result.confidence_counts
            if counts:
                matches = sum(counts[self.preferred_bins.start:self.preferred_bins.stop])
                total = len(model.review_queue)
                return self.abort(f'Review batch ready. {min(matches, total):,} of {total:,} in the selected range.')
        return self.abort('Review batch ready.' if model.review_queue else 'No review candidates found.')

"""Durable definition for one named active-learning classifier."""

from dataclasses import asdict, dataclass, replace
from uuid import uuid4

from src.ActiveLearner import ActiveLearningParameters, BinaryLabel
from src.BinaryEmbeddingClassifier import BinaryClassifierParameters
from src.EmbeddingCorpus import EmbeddingRef, EmbeddingSpaceKey
from src.LearningMetrics import LearningRound, ProbeRefs
from src.ImportedPositiveExamples import ImportedPositiveExamples, MAX_CLASSIFIER_BYTES


@dataclass(frozen=True, order=True)
class LabelledEmbedding:
    """One durable human label attached to an embedding reference."""

    ref: EmbeddingRef
    label: BinaryLabel

    def __post_init__(self):
        if not isinstance(self.ref, EmbeddingRef):
            raise TypeError("ref must be an EmbeddingRef")
        if not isinstance(self.label, BinaryLabel):
            raise TypeError("label must be a BinaryLabel")

    def to_dict(self):
        return {
            "recording_id": self.ref.recording_id,
            "chunk_index": self.ref.chunk_index,
            "label": self.label.name,
        }

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise TypeError("Labelled embedding must be an object")

        try:
            label = BinaryLabel[str(payload["label"])]
            ref = EmbeddingRef(
                recording_id=str(payload["recording_id"]),
                chunk_index=int(payload["chunk_index"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid labelled embedding") from exc

        return cls(ref=ref, label=label)


@dataclass(frozen=True)
class ActiveLearningClassifierDefinition:
    """Persistent configuration and human labels for one binary detector.

    This object deliberately contains no corpus, PyTorch module, review queue,
    cache object, or Qt state. Project-local review sessions are stored separately.  The durable
    binding is the ``EmbeddingSpaceKey``; ``pipeline_name`` is only the last
    pipeline definition used to resolve that space for the UI.
    """

    classifier_id: str
    name: str
    pipeline_name: str | None = None
    embedding_space: EmbeddingSpaceKey | None = None
    classifier_parameters: BinaryClassifierParameters = BinaryClassifierParameters()
    active_learning_parameters: ActiveLearningParameters = ActiveLearningParameters()
    labels: tuple[LabelledEmbedding, ...] = ()
    imported_examples: tuple[ImportedPositiveExamples, ...] = ()
    # Retain previous weights as a training starting point, but do not use
    # them for new detections until the current labels have been fitted.
    weights_stale: bool = False
    learning_history: tuple[LearningRound, ...] = ()
    learning_probes: ProbeRefs = ProbeRefs()
    learning_label_edits: int = 0
    # Canonical processing description underlying the embedding-space hash.
    pipeline_signature: str | None = None
    description: str = ""
    author: str = ""
    parent_model: str | None = None
    parent_revision: str | None = None
    active_run: int | None = None  # None follows the most recently appended row.

    def __post_init__(self):
        if self.pipeline_signature is not None:
            from src.ProcessingIdentity import signature_key
            import json
            if signature_key(json.loads(self.pipeline_signature)) != self.pipeline_signature:
                raise ValueError("Invalid portable pipeline signature")
        classifier_id = str(self.classifier_id).strip()
        name = str(self.name).strip()
        if not classifier_id:
            raise ValueError("classifier_id cannot be empty")
        if not name:
            raise ValueError("classifier name cannot be empty")

        pipeline_name = self.pipeline_name
        if pipeline_name is not None:
            pipeline_name = str(pipeline_name).strip()
            if not pipeline_name:
                pipeline_name = None

        if self.embedding_space is not None and not isinstance(
            self.embedding_space,
            EmbeddingSpaceKey,
        ):
            raise TypeError("embedding_space must be an EmbeddingSpaceKey or None")
        if not isinstance(self.classifier_parameters, BinaryClassifierParameters):
            raise TypeError(
                "classifier_parameters must be BinaryClassifierParameters"
            )
        if not isinstance(self.active_learning_parameters, ActiveLearningParameters):
            raise TypeError(
                "active_learning_parameters must be ActiveLearningParameters"
            )

        if not isinstance(self.weights_stale, bool):
            raise TypeError("weights_stale must be a boolean")
        if not isinstance(self.learning_label_edits, int) or self.learning_label_edits < 0:
            raise ValueError("Invalid learning label edit count")
        history = tuple(self.learning_history)
        if not all(isinstance(row, LearningRound) for row in history) or not isinstance(self.learning_probes, ProbeRefs):
            raise TypeError("Invalid learning history")
        object.__setattr__(self, "learning_history", history)
        if type(self.current_run) is not int or not 0 <= self.current_run <= len(history):
            raise ValueError("Invalid active run")
        for number, parent in enumerate(self.run_parents, 1):
            if type(parent) is not int or not 0 <= parent < number:
                raise ValueError("A run must follow an earlier run or start a new path")
        labels = tuple(self.labels)
        if not all(isinstance(item, LabelledEmbedding) for item in labels):
            raise TypeError("labels must contain LabelledEmbedding objects")

        imports = tuple(self.imported_examples)
        if any(not isinstance(item, ImportedPositiveExamples) or item.space != self.embedding_space for item in imports):
            raise ValueError("Imported examples must match the classifier embedding space")
        if len({item.digest for item in imports}) != len(imports) or len({item.dimension for item in imports}) > 1:
            raise ValueError("Duplicate or incompatible imported examples")
        if sum(len(item.data) for item in imports) > MAX_CLASSIFIER_BYTES:
            raise ValueError("Imported training data is too large")
        object.__setattr__(self, "imported_examples", imports)

        refs = tuple(item.ref for item in labels)
        if len(set(refs)) != len(refs):
            raise ValueError("A classifier cannot contain duplicate labelled refs")

        object.__setattr__(self, "classifier_id", classifier_id)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "pipeline_name", pipeline_name)
        labels = tuple(sorted(labels))
        object.__setattr__(self, "labels", labels)
        # Derived indexes, not a second persisted label store. Build once with
        # the definition (normally in a worker) rather than scan on every paint.
        object.__setattr__(self, "_label_index", {item.ref: item.label for item in labels})
        object.__setattr__(self, "_positive_labels", tuple(item for item in labels if item.label is BinaryLabel.POSITIVE))
        object.__setattr__(self, "_negative_labels", tuple(item for item in labels if item.label is BinaryLabel.NEGATIVE))

    @classmethod
    def create(cls, name: str):
        return cls(
            classifier_id=uuid4().hex,
            name=name,
        )

    @property
    def human_positive_count(self):
        return len(self._positive_labels)

    @property
    def imported_count(self):
        return sum(item.count for item in self.imported_examples)

    @property
    def positive_count(self):
        return self.human_positive_count + self.imported_count

    @property
    def negative_count(self):
        return len(self.labels) - self.human_positive_count

    def label_for(self, ref: EmbeddingRef):
        if not isinstance(ref, EmbeddingRef):
            raise TypeError("ref must be an EmbeddingRef")
        return self._label_index.get(ref)

    def labels_for(self, label):
        """Return an immutable view of the requested category."""
        if label is None:
            return self.labels
        if label is BinaryLabel.POSITIVE:
            return self._positive_labels
        if label is BinaryLabel.NEGATIVE:
            return self._negative_labels
        raise ValueError("Unknown label category")

    @property
    def current_run(self):
        return len(self.learning_history) if self.active_run is None else self.active_run

    @property
    def run_parents(self):
        return tuple(index if row.parent_run is None else row.parent_run
                     for index, row in enumerate(self.learning_history))

    @property
    def run_path(self):
        """Original run numbers, oldest first, without unrelated branches."""
        parents = self.run_parents
        path = []
        number = self.current_run
        while number:
            path.append(number)
            number = parents[number - 1]
        return tuple(reversed(path))

    @property
    def current_training_run(self):
        """The weights in use can precede several score-only rounds."""
        return next((n for n in reversed(self.run_path) if self.learning_history[n - 1].epochs), 0)

    @property
    def training_parents(self):
        """Connect each saved model to its nearest trained ancestor in one pass."""
        model_at = [0]
        parents = {}
        for number, parent in enumerate(self.run_parents, 1):
            ancestor = model_at[parent]
            if self.learning_history[number - 1].epochs:
                parents[number] = ancestor
                ancestor = number
            model_at.append(ancestor)
        return parents

    def with_binding(
        self,
        *,
        pipeline_name: str,
        embedding_space: EmbeddingSpaceKey,
    ):
        """Bind once to an embedding space; equivalent pipelines may be reused."""

        if not isinstance(embedding_space, EmbeddingSpaceKey):
            raise TypeError("embedding_space must be an EmbeddingSpaceKey")

        if (
            self.embedding_space is not None
            and self.embedding_space != embedding_space
        ):
            raise ValueError(
                "Classifier is already bound to a different embedding space"
            )

        return replace(
            self,
            pipeline_name=str(pipeline_name),
            embedding_space=embedding_space,
        )

    def with_parameters(self, *, classifier_parameters, active_learning_parameters):
        """Return a validated definition with updated, durable model settings."""

        return replace(
            self,
            classifier_parameters=classifier_parameters,
            active_learning_parameters=active_learning_parameters,
        )

    def with_label(self, ref: EmbeddingRef, label: BinaryLabel | None):
        """Return a classifier definition with one human label updated.

        Labels are training examples, not entries in the transient review queue.
        Passing None removes an existing label. Unchanged labels are a no-op.
        """
        return self.with_labels_bulk((ref,), label)

    def with_labels_bulk(self, refs, label: BinaryLabel | None):
        """Update many training examples in one immutable replacement.

        No-op changes keep object identity. The input can be a set spanning
        several pages; duplicate refs are harmless. Changes never touch the
        review queue or classifier scores.
        """
        if label is not None and not isinstance(label, BinaryLabel):
            raise TypeError("label must be BinaryLabel or None")
        refs = set(refs)
        if any(not isinstance(ref, EmbeddingRef) for ref in refs):
            raise TypeError("refs must contain EmbeddingRef objects")
        if not refs:
            return self
        previous = {item.ref: item.label for item in self.labels}
        changed = sum(previous.get(ref) is not label for ref in refs)
        if not changed:
            return self
        for ref in sorted(refs, key=lambda ref: (ref.recording_id, ref.chunk_index)):
            if label is None:
                previous.pop(ref, None)
            else:
                previous[ref] = label
        return replace(self, labels=tuple(
            LabelledEmbedding(ref=ref, label=current)
            for ref, current in previous.items()
        ), learning_label_edits=self.learning_label_edits + changed)

    def to_dict(self):
        space = None
        if self.embedding_space is not None:
            space = {
                "pipeline_hash": self.embedding_space.pipeline_hash,
                "embedding_name": self.embedding_space.embedding_name,
            }

        return {
            "classifier_id": self.classifier_id,
            "name": self.name,
            "pipeline_name": self.pipeline_name,
            "embedding_space": space,
            "classifier_parameters": asdict(self.classifier_parameters),
            "active_learning_parameters": asdict(
                self.active_learning_parameters
            ),
            "labels": [item.to_dict() for item in self.labels],
            "imported_examples": [item.to_dict() for item in self.imported_examples],
            "weights_stale": self.weights_stale,
            "learning_history": [row.to_dict() for row in self.learning_history],
            "active_run": self.active_run,
            "learning_probes": self.learning_probes.to_dict(),
            "learning_label_edits": self.learning_label_edits,
            "pipeline_signature": self.pipeline_signature,
            "description": self.description,
            "author": self.author,
            "parent_model": self.parent_model,
            "parent_revision": self.parent_revision,
        }

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict):
            raise TypeError("Classifier definition must be an object")

        space_payload = payload.get("embedding_space")
        if space_payload is None:
            space = None
        else:
            if not isinstance(space_payload, dict):
                raise ValueError("embedding_space must be an object or null")
            try:
                space = EmbeddingSpaceKey(
                    pipeline_hash=str(space_payload["pipeline_hash"]),
                    embedding_name=str(space_payload["embedding_name"]),
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Invalid embedding_space") from exc

        try:
            classifier_parameters = BinaryClassifierParameters(
                **payload.get("classifier_parameters", {})
            )
            active_learning_parameters = ActiveLearningParameters(
                **payload.get("active_learning_parameters", {})
            )
            labels = tuple(
                LabelledEmbedding.from_dict(item)
                for item in payload.get("labels", [])
            )
            return cls(
                classifier_id=str(payload["classifier_id"]),
                name=str(payload["name"]),
                pipeline_name=payload.get("pipeline_name"),
                embedding_space=space,
                classifier_parameters=classifier_parameters,
                active_learning_parameters=active_learning_parameters,
                labels=labels,
                imported_examples=tuple(ImportedPositiveExamples.from_dict(item) for item in payload.get("imported_examples", [])),
                weights_stale=payload.get("weights_stale", False),
                learning_history=tuple(LearningRound.from_dict(row) for row in payload.get("learning_history", ())),
                active_run=payload.get("active_run"),
                learning_probes=ProbeRefs.from_dict(payload.get("learning_probes", {})),
                learning_label_edits=payload.get("learning_label_edits", 0),
                pipeline_signature=payload.get("pipeline_signature"),
                description=payload.get("description", ""),
                author=payload.get("author", ""),
                parent_model=payload.get("parent_model"),
                parent_revision=payload.get("parent_revision"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid classifier definition") from exc

"""Portable fitted heads, independent of project-specific embedding hashes."""
import json
from pathlib import Path
from dataclasses import dataclass
import os
import re
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED, BadZipFile
import tempfile

from src.BinaryEmbeddingClassifier import BinaryClassifierParameters, BinaryEmbeddingClassifier
from src.ResourcePaths import resource_path
from src.ApplicationIdentity import STORAGE_DIRECTORY
from src.ProcessingIdentity import signature_key

FORMAT = 'audio-analysis-shared-classifier'
MAX_WEIGHTS = 64 * 1024 * 1024
MAX_METADATA = 1024 * 1024
EXTENSION = '.audioclassifier'
FILTER = f'Classifier packages (*{EXTENSION})'


def compatible(definition, space, signature):
    # Legacy in-memory/test definitions without a portable signature may only
    # operate on their exact cache space. Portable heads always require the
    # same canonical processing description, including model content.
    return bool(space and (definition.pipeline_signature == signature
                if definition.pipeline_signature is not None else definition.embedding_space == space))


def training_compatible(definition, space, signature):
    return bool(definition and compatible(definition, space, signature)
                and definition.embedding_space == space)



def validate_state(state, hidden_dimension):
    import torch
    if not isinstance(state, dict) or not isinstance(state.get('model_state'), dict):
        raise ValueError('Invalid fitted classifier')
    dimension = state.get('embedding_dimension')
    if type(dimension) is not int or not 0 < dimension <= 65536:
        raise ValueError('Invalid embedding dimension')
    if hidden_dimension is not None and (type(hidden_dimension) is not int or not 0 < hidden_dimension <= 65536):
        raise ValueError('Invalid hidden dimension')
    expected = ({'network.weight': (1, dimension), 'network.bias': (1,)}
                if hidden_dimension is None else
                {'network.0.weight': (hidden_dimension, dimension), 'network.0.bias': (hidden_dimension,),
                 'network.2.weight': (1, hidden_dimension), 'network.2.bias': (1,)})
    if sum(shape[0] * (shape[1] if len(shape) > 1 else 1) * 4 for shape in expected.values()) > MAX_WEIGHTS:
        raise ValueError('Classifier architecture exceeds size limit')
    tensors = state['model_state']
    if set(tensors) != set(expected):
        raise ValueError('Unexpected classifier tensor names')
    for name, shape in expected.items():
        value = tensors[name]
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or tuple(value.shape) != shape or value.numel() * 4 > MAX_WEIGHTS
                or value.dtype != torch.float32
                or not torch.isfinite(value).all().item()):
            raise ValueError('Invalid classifier tensor: ' + name)
    # Strip training provenance from shared inference heads; labels stay in their original project.
    state = {'embedding_dimension': dimension, 'model_state': tensors, 'training_result': None}
    BinaryEmbeddingClassifier(BinaryClassifierParameters(hidden_dimension=hidden_dimension)).restore_state(state)
    return state


class ModelLibrary:
    """Portable inference package codec, shared by export and the published library."""

    @staticmethod
    def _metadata(raw):
        if len(raw) > MAX_METADATA:
            raise ValueError('Model metadata too large')
        data = json.loads(raw)
        if (not isinstance(data, dict) or data.get('format') != FORMAT
                or data.get('version') not in (1, 2)
                or not isinstance(data.get('name'), str) or not data['name'].strip()
                or 'hidden_dimension' not in data or type(data.get('embedding_dimension')) is not int):
            raise ValueError('Invalid shared classifier metadata')
        signature_key(data.get('pipeline'))
        for key in ('author', 'description', 'model_id', 'revision'):
            if key in data and not isinstance(data[key], str):
                raise ValueError('Invalid classifier metadata: ' + key)
        if data['version'] == 2 and any(not re.fullmatch(r'[0-9a-f]{32}', data.get(key, ''))
                                        for key in ('model_id', 'revision')):
            raise ValueError('Invalid model or revision identity')
        return data

    @classmethod
    def read_metadata(cls, source):
        """Read only package metadata; never deserialize model weights."""
        source = Path(source)
        if source.is_dir():
            path = source / 'metadata.json'
            with path.open('rb') as handle:
                return cls._metadata(handle.read(MAX_METADATA + 1))
        with ZipFile(source) as archive:
            if sorted(archive.namelist()) != ['metadata.json', 'weights.pt']:
                raise ValueError('Unexpected classifier package members')
            if archive.getinfo('metadata.json').file_size > MAX_METADATA:
                raise ValueError('Model metadata too large')
            return cls._metadata(archive.read('metadata.json'))

    @classmethod
    def load(cls, source):
        """Read a single package or the previous two-file directory format."""
        import torch
        source = Path(source)
        if source.is_dir():
            metadata, weights = source / 'metadata.json', source / 'weights.pt'
            if metadata.stat().st_size > MAX_METADATA or not 0 < weights.stat().st_size <= MAX_WEIGHTS:
                raise ValueError('Invalid model package size')
            data, raw = cls._metadata(metadata.read_bytes()), weights.read_bytes()
        else:
            with ZipFile(source) as archive:
                if sorted(archive.namelist()) != ['metadata.json', 'weights.pt']:
                    raise ValueError('Unexpected classifier package members')
                if archive.getinfo('metadata.json').file_size > MAX_METADATA or not 0 < archive.getinfo('weights.pt').file_size <= MAX_WEIGHTS:
                    raise ValueError('Invalid model package size')
                data, raw = cls._metadata(archive.read('metadata.json')), archive.read('weights.pt')
        # Torch's ZIP serialization can itself contain compressed entries.
        with ZipFile(BytesIO(raw)) as weights_archive:
            if sum(item.file_size for item in weights_archive.infolist()) > MAX_WEIGHTS:
                raise ValueError('Uncompressed classifier weights exceed size limit')
        state = validate_state(torch.load(BytesIO(raw), map_location='cpu', weights_only=True), data['hidden_dimension'])
        if state['embedding_dimension'] != data['embedding_dimension']:
            raise ValueError('Embedding dimension mismatch')
        return data, state

    @classmethod
    def export(cls, path, definition, state, revision, *, overwrite=True):
        """Write an atomic, path-independent inference-only package."""
        import torch
        if definition.weights_stale or definition.pipeline_signature is None or state is None:
            raise ValueError('A fitted, up-to-date classifier with a portable pipeline is required')
        state = validate_state(state, definition.classifier_parameters.hidden_dimension)
        data = {'format': FORMAT, 'version': 2, 'name': definition.name,
                'description': definition.description, 'author': definition.author,
                'model_id': definition.classifier_id, 'revision': revision,
                'embedding_dimension': state['embedding_dimension'],
                'hidden_dimension': definition.classifier_parameters.hidden_dimension,
                'pipeline': json.loads(definition.pipeline_signature)}
        raw = json.dumps(data, allow_nan=False, indent=2).encode('utf-8')
        cls._metadata(raw)
        buffer = BytesIO()
        torch.save(state, buffer)
        if buffer.tell() > MAX_WEIGHTS:
            raise ValueError('Classifier weights exceed package size limit')
        path = Path(path).expanduser()
        fd, name = tempfile.mkstemp(prefix='.classifier-', suffix='.tmp', dir=path.parent)
        os.close(fd)
        temp = Path(name)
        try:
            with ZipFile(temp, 'w', compression=ZIP_DEFLATED) as archive:
                archive.writestr('metadata.json', raw)
                archive.writestr('weights.pt', buffer.getvalue())
            if overwrite:
                temp.replace(path)
            else:
                # Atomic no-clobber publication, even across application instances.
                os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)
        return path


def unique_name(definitions, name):
    names = {item.name for item in definitions}
    result, suffix = name, 2
    while result in names:
        result, suffix = f'{name} ({suffix})', suffix + 1
    return result


def imported_definition(data, definitions, *, space=None, pipeline_name=None):
    from dataclasses import replace
    from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
    item = ActiveLearningClassifierDefinition.create(unique_name(definitions, data['name']))
    original_id = data.get('model_id')
    if original_id and all(existing.classifier_id != original_id for existing in definitions):
        item = replace(item, classifier_id=original_id)
    return replace(item, pipeline_signature=signature_key(data['pipeline']),
                   classifier_parameters=BinaryClassifierParameters(hidden_dimension=data['hidden_dimension']),
                   embedding_space=space, pipeline_name=pipeline_name if space else None,
                   author=data.get('author', ''), description=data.get('description', ''),
                   parent_model=original_id if original_id != item.classifier_id else None,
                   parent_revision=data.get('revision'))


def refinement_definition(source, definitions, space, pipeline_name, *, revision=None):
    """A new local training dataset warm-started from a shared head."""
    from dataclasses import replace
    from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
    item = ActiveLearningClassifierDefinition.create(unique_name(definitions, source.name + ' — refinement'))
    return replace(item, pipeline_signature=source.pipeline_signature, embedding_space=space,
                   pipeline_name=pipeline_name, classifier_parameters=source.classifier_parameters,
                   active_learning_parameters=source.active_learning_parameters,
                   author=source.author, description=source.description,
                   parent_model=source.classifier_id, parent_revision=revision)


def import_shared_model(source, store, definitions, *, context_signature=None,
                        pipeline_definition=None, factory=None, working_name=None,
                        working_space=None, working_pipeline=None):
    """Load and commit an inference head without touching GUI or runtime state.

    Run as an exclusive job. The caller owns publication of the returned
    definition on the GUI thread. Store generation checks protect the snapshot.
    """
    store.assert_current()
    print("Classifier import: reading and validating weights", flush=True)
    data, state = ModelLibrary.load(source)
    print("Classifier import: checking pipeline compatibility", flush=True)
    if data['version'] == 1:
        raise ValueError('Legacy model packages use the previous processing pipeline; retrain with the new pipeline')
    model_id, revision = data.get('model_id'), data.get('revision')
    if working_name is not None:
        from dataclasses import replace
        from src.ActiveLearningClassifierDefinition import ActiveLearningClassifierDefinition
        working_name = working_name.strip()
        if not working_name or any(item.name == working_name for item in definitions):
            raise ValueError('Choose a unique classifier name')
        if (working_space is None or not working_pipeline or not context_signature
                or signature_key(data['pipeline']) != context_signature):
            raise ValueError('This model requires a different prepared embedding pipeline')
        # Always make a new editable working classifier. Never select or mutate
        # the model that was published.
        item = imported_definition(data, definitions)
        item = replace(item, classifier_id=ActiveLearningClassifierDefinition.create(working_name).classifier_id,
                       name=working_name, embedding_space=working_space, pipeline_name=working_pipeline,
                       parent_model=model_id, parent_revision=revision)
        revision = None  # Working copies receive independent revisions.
    elif revision:
        for existing in definitions:
            current = store.model_state_signature(existing.classifier_id)
            if ((current == revision and existing.classifier_id == model_id)
                    or (current and existing.embedding_space is None and existing.parent_model == model_id
                        and existing.parent_revision == revision)):
                store.assert_current()
                return existing, False
    if working_name is None:
        item = imported_definition(data, definitions)
        # Import another revision as a separate copy, not an overwrite.
        if item.classifier_id != model_id:
            revision = None
    print("Classifier import: saving project classifier", flush=True)
    store.commit_model(definitions + (item,), item.classifier_id, state, revision=revision)
    print("Classifier import: project classifier saved", flush=True)
    return item, True


@dataclass(frozen=True)
class PublishedModel:
    source: Path
    name: str
    compatible: bool
    revision: str = ""


def published_library_root():
    """Application-wide published models, never inside a project directory."""
    root = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local' / 'share')
    return root / STORAGE_DIRECTORY / 'models'


def published_models(root, context_signature, pipeline_definition, factory, *, bundled=None):
    """Discover shareable packages, not editable SQLite classifier definitions.

    Called by a background worker. Reading metadata does not load model weights.
    Legacy packages are displayed as incompatible with the new processing.
    """
    root = Path(root)
    paths = []
    if root.exists():
        paths.extend(path for path in root.iterdir() if not path.name.startswith('.')
                     and (path.is_dir() or path.suffix.lower() == EXTENSION))
    bundled = resource_path('assets/models/lion') if bundled is None else Path(bundled)
    if bundled.is_dir():
        paths.append(bundled)
    entries = []
    for path in paths:
        try:
            data = ModelLibrary.read_metadata(path)
            matches = bool(data['version'] != 1 and context_signature
                           and signature_key(data['pipeline']) == context_signature)
            entries.append(PublishedModel(path, data['name'], matches, data.get('revision', '')))
        except (OSError, ValueError, TypeError, KeyError, BadZipFile) as exc:
            print(f'Skipping invalid model library entry {path}: {exc}', flush=True)
    return tuple(sorted(entries, key=lambda entry: (entry.name.casefold(), str(entry.source))))

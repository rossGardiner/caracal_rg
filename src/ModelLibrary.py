"""Portable fitted heads, independent of project-specific embedding hashes."""
import hashlib
import json
from pathlib import Path
import os
import re
from io import BytesIO
from functools import lru_cache
from zipfile import ZipFile, ZIP_DEFLATED
import tempfile

from src.BinaryEmbeddingClassifier import BinaryClassifierParameters, BinaryEmbeddingClassifier
from src.ResourcePaths import resource_path

FORMAT = 'audio-analysis-shared-classifier'
MAX_WEIGHTS = 64 * 1024 * 1024
MAX_METADATA = 1024 * 1024
EXTENSION = '.audioclassifier'
FILTER = f'Classifier packages (*{EXTENSION})'


@lru_cache(maxsize=16)
def _model_digest(path, size, mtime_ns, ctime_ns):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def signature_key(stages):
    if not isinstance(stages, list) or not stages or any(
            not isinstance(stage, dict) or set(stage) != {'type', 'parameters'}
            or not isinstance(stage['parameters'], dict) for stage in stages):
        raise ValueError('Invalid portable pipeline signature')
    return json.dumps(stages, sort_keys=True, separators=(',', ':'), allow_nan=False)


def compatible(definition, space, signature):
    # Legacy in-memory/test definitions without a portable signature may only
    # operate on their exact cache space. Portable heads always require the
    # same preprocessing and model content, even if the cache hash matches.
    return bool(space and (definition.pipeline_signature == signature
                if definition.pipeline_signature is not None else definition.embedding_space == space))


def training_compatible(definition, space, signature):
    return bool(definition and compatible(definition, space, signature)
                and definition.embedding_space == space)



def pipeline_signature(definition, factory, *, legacy=False):
    """Compare signal-processing settings, not recording/cache locations."""
    stages = []
    kinds = [stage.stage_type for stage in definition.stages]
    if not kinds or kinds[0] not in ('caracal_streamer', 'generic_audio_source'):
        raise ValueError('Unsupported audio source')
    if sum(kind in ('caracal_streamer', 'generic_audio_source') for kind in kinds) != 1:
        raise ValueError('Unsupported audio source arrangement')
    if kinds.count('embedding_cache_loader') != 1 or kinds.count('embeddings_creator') != 1:
        raise ValueError('Expected one embedding model and cache lookup')
    for stage in definition.stages:
        kind = stage.stage_type
        parameters = factory.get_stage_type(kind).validated_parameters(stage)
        if kind in ('caracal_streamer', 'generic_audio_source', 'speedometer',
                    'embedding_cache_loader', 'embedding_cache_saver'):
            continue
        if kind == 'audio_buffer_loader':
            if legacy:
                parameters = {'chunk_duration_s': parameters['chunk_duration_s']}
        elif kind == 'embeddings_creator':
            path = parameters.pop('model_path')
            parameters.pop('use_cuda')
            bundled = resource_path('assets/perch_v2.onnx')
            is_bundled = str(path).replace('\\', '/') == 'assets/perch_v2.onnx' or Path(path).expanduser().resolve() == bundled
            if legacy and is_bundled:
                parameters['model_identity'] = 'bundled:perch_v2'
            else:
                resolved = bundled if is_bundled else Path(path).expanduser().resolve()
                stat = resolved.stat()
                parameters['model_identity'] = 'sha256:' + _model_digest(str(resolved), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        elif kind not in ('high_pass_filter', 'resampler'):
            raise ValueError('Unsupported preprocessing stage: ' + kind)
        stages.append({'type': kind, 'parameters': parameters})
    if not stages or stages[0]['type'] != 'audio_buffer_loader' or stages[-1]['type'] != 'embeddings_creator':
        raise ValueError('Unsupported embedding pipeline arrangement')
    return stages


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
    """Portable inference package codec; the SQLite store is the only library."""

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
    def export(cls, path, definition, state, revision):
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
            temp.replace(path)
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
                        pipeline_definition=None, factory=None):
    """Load and commit an inference head without touching GUI or runtime state.

    Run as an exclusive job. The caller owns publication of the returned
    definition on the GUI thread. Store generation checks protect the snapshot.
    """
    store.assert_current()
    print("Classifier import: reading and validating weights", flush=True)
    data, state = ModelLibrary.load(source)
    print("Classifier import: checking pipeline compatibility", flush=True)
    if data['version'] == 1:
        if (not context_signature or pipeline_definition is None
                or data['pipeline'] != pipeline_signature(pipeline_definition, factory, legacy=True)):
            raise ValueError('Legacy model packages require the matching prepared pipeline')
        data = dict(data, pipeline=json.loads(context_signature))
    model_id, revision = data.get('model_id'), data.get('revision')
    if revision:
        for existing in definitions:
            current = store.model_state_signature(existing.classifier_id)
            if ((current == revision and existing.classifier_id == model_id)
                    or (current and existing.embedding_space is None and existing.parent_model == model_id
                        and existing.parent_revision == revision)):
                store.assert_current()
                return existing, False
    item = imported_definition(data, definitions)
    # Import another revision as a separate copy, not an overwrite.
    if item.classifier_id != model_id:
        revision = None
    print("Classifier import: saving library revision", flush=True)
    store.commit_model(definitions + (item,), item.classifier_id, state, revision=revision)
    print("Classifier import: library revision saved", flush=True)
    return item, True

"""Portable fitted heads, independent of project-specific embedding hashes."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

from src.ApplicationIdentity import STORAGE_DIRECTORY
from src.BinaryEmbeddingClassifier import BinaryClassifierParameters, BinaryEmbeddingClassifier
from src.ResourcePaths import resource_path

FORMAT = 'audio-analysis-shared-classifier'
MAX_WEIGHTS = 64 * 1024 * 1024


def pipeline_signature(definition, factory):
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
            parameters = {'chunk_duration_s': parameters['chunk_duration_s']}
        elif kind == 'embeddings_creator':
            path = parameters.pop('model_path')
            parameters.pop('use_cuda')
            bundled = resource_path('assets/perch_v2.onnx')
            if str(path).replace('\\', '/') == 'assets/perch_v2.onnx' or Path(path).expanduser().resolve() == bundled:
                parameters['model_identity'] = 'bundled:perch_v2'
            else:
                with Path(path).expanduser().open('rb') as handle:
                    parameters['model_identity'] = 'sha256:' + hashlib.file_digest(handle, 'sha256').hexdigest()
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
    def __init__(self, root=None):
        if root is None:
            from PySide6.QtCore import QStandardPaths
            base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.GenericDataLocation)
            if not base:
                raise OSError('No application data directory')
            root = Path(base) / STORAGE_DIRECTORY / 'models'
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def seed_bundled_models(self):
        source = resource_path('assets/models/lion')
        # Never overwrite an existing library model or reinstall after explicit removal.
        if source.is_dir() and not (self.root / 'lion').exists() and not (self.root / '.lion-installed').exists():
            if not any(data['name'] == 'Lion' for _, data in self.entries()):
                self.import_directory(source, directory_name='lion')
            (self.root / '.lion-installed').touch()

    @staticmethod
    def metadata(directory):
        path = Path(directory) / 'metadata.json'
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('Model metadata too large')
        data = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or data.get('format') != FORMAT or data.get('version') != 1
                or not isinstance(data.get('name'), str) or not data['name'].strip()
                or not isinstance(data.get('pipeline'), list) or 'hidden_dimension' not in data
                or type(data.get('embedding_dimension')) is not int):
            raise ValueError('Invalid shared classifier metadata')
        return data

    @classmethod
    def load(cls, directory):
        import torch
        data = cls.metadata(directory)
        path = Path(directory) / 'weights.pt'
        if not 0 < path.stat().st_size <= MAX_WEIGHTS:
            raise ValueError('Invalid classifier file size')
        state = validate_state(torch.load(path, map_location='cpu', weights_only=True), data['hidden_dimension'])
        if state['embedding_dimension'] != data['embedding_dimension']:
            raise ValueError('Embedding dimension mismatch')
        return data, state

    def entries(self):
        result = []
        for directory in sorted(self.root.iterdir()):
            if directory.is_dir() and not directory.name.startswith('.'):
                try:
                    result.append((directory, self.metadata(directory)))
                except (OSError, ValueError, TypeError):
                    continue
        return result

    def import_directory(self, source, directory_name=None):
        data, state = self.load(source)
        return self.save(data, state, directory_name=directory_name)

    def save(self, data, state, directory_name=None):
        import torch
        state = validate_state(state, data['hidden_dimension'])
        if data['embedding_dimension'] != state['embedding_dimension']:
            raise ValueError('Embedding dimension mismatch')
        target = self.root / (directory_name or uuid4().hex)
        if target.exists() or any(meta['name'] == data['name'] for _, meta in self.entries()):
            raise FileExistsError(data['name'])
        temp = Path(tempfile.mkdtemp(prefix='.import-', dir=self.root))
        try:
            (temp / 'metadata.json').write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
            torch.save(state, temp / 'weights.pt')
            self.load(temp)
            temp.rename(target)
        finally:
            if temp.exists():
                shutil.rmtree(temp)
        return target

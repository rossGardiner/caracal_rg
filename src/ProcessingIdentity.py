"""Canonical, portable processing descriptions. Paths are locators, not keys."""
import hashlib
import json
from pathlib import Path
from functools import lru_cache

from src.ResourcePaths import resource_path


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity(value):
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()


def signature_key(stages):
    if not isinstance(stages, list) or not stages or any(
            not isinstance(stage, dict) or set(stage) != {'type', 'parameters'}
            or not isinstance(stage['parameters'], dict) for stage in stages):
        raise ValueError('Invalid portable pipeline signature')
    return canonical_json(stages)


def file_stamp(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


@lru_cache(maxsize=16)
def _model_digest(path, stamp):
    with open(path, 'rb') as f:
        result = hashlib.file_digest(f, 'sha256').hexdigest()
    if file_stamp(path) != stamp:
        raise OSError(f'Model changed while hashing: {path}')
    return result


def model_path(path):
    if str(path).replace('\\', '/') == 'assets/perch_v2.onnx':
        return resource_path('assets/perch_v2.onnx')
    return Path(path).expanduser().resolve()


def processing_signature(definition, factory):
    """One authoritative description used by the factory, store and library.

    Version numbers are semantic: bump when a stage's numerical behaviour
    changes. The selected execution provider is not a different model; small
    floating-point differences are possible across inference backends.
    """
    result = []
    kinds = [stage.stage_type for stage in definition.stages]
    for stage in definition.stages:
        kind = stage.stage_type
        p = factory.get_stage_type(kind).validated_parameters(stage)
        if kind in {'caracal_streamer', 'generic_audio_source', 'speedometer',
                    'embedding_cache_loader', 'embedding_cache_saver'}:
            continue
        if kind == 'audio_buffer_loader':
            # The factory forces generic sources to use the generic decoder.
            if kinds[0] == 'generic_audio_source':
                p['is_caracal'] = False
            p.update(implementation_version=1, generic_mono=(kinds[0] == 'generic_audio_source'))
        elif kind == 'high_pass_filter':
            p.update(implementation_version=2, method='sosfiltfilt',
                     padtype='odd', padlen='min(default, samples-1)')
        elif kind == 'resampler':
            p.update(implementation_version=1, res_type='soxr_hq')
        elif kind == 'embeddings_creator':
            path = model_path(p.pop('model_path'))
            p.pop('use_cuda')
            p.update(model_identity='sha256:' + _model_digest(str(path), file_stamp(path)),
                     implementation_version=1, output_index=0)
        else:
            raise ValueError(f'Unsupported processing stage: {kind}')
        result.append({'type': kind, 'parameters': p})
    if not result or result[0]['type'] != 'audio_buffer_loader' or result[-1]['type'] != 'embeddings_creator':
        raise ValueError('Unsupported embedding pipeline arrangement')
    if sum(s['type'] == 'embeddings_creator' for s in result) != 1:
        raise ValueError('Expected one embedding model')
    return result

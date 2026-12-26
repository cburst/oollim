"""Portable per-construct profiles assembled from verified, trained bundles."""
import hashlib
import json
import shutil
from pathlib import Path
from .common import ROOT, OollimError, atomic_json, sha
from .scoring import FAMILIES

CONSTRUCTS = ('accuracy', 'fluency', 'prosody')
METHODS = ('MSE', '1G-S', '1G-AMAE', '5G-AMAE', '3RB-C', '3RB-A')
CURRENT_LEADERS = {
    c: ('aesopkoreanocean', 'MSE', 'new')
    for c in CONSTRUCTS
}
LAYER_LABELS = {
    'accuracy': {'old': 'Final layers', 'new': 'XEUS final / XLS-R 16 / PX 15'},
    'fluency': {'old': 'Final layers', 'new': 'XEUS 17 / PX final'},
    'prosody': {'old': 'Final layers', 'new': 'XLS-R final / XEUS final / PX 17'},
}
GROUP_LABELS = {
    'accuracy': {'old': 'XEUS + PhoneticXeus + IPA', 'new': 'XEUS + XLS-R + PhoneticXeus + IPA'},
    'fluency': {'old': 'XEUS + XLS-R', 'new': 'XEUS + PhoneticXeus'},
    'prosody': {'old': 'XEUS + XLS-R', 'new': 'XLS-R + XEUS + PhoneticXeus + IPA'},
}

def current_leaders_path():
    return ROOT / 'models/exhaustive/raw-aesopkoreanocean/family.json'


def construct_bundle_path(construct, family, method, layers):
    if ((construct=="prosody" and layers=="new" and method!="MSE") or construct not in CONSTRUCTS or family not in FAMILIES or method not in METHODS
            or layers not in LAYER_LABELS[construct]):
        raise ValueError('Choose a trained family, ridge method, and layer configuration.')
    if method == 'MSE':
        return ROOT / 'models/scalar-v2' / layers / family / 'family.json'
    return ROOT / 'models/layer-options-v1' / layers / method / family / 'family.json'


def compose_profile(sources, destination):
    """Copy one head per construct; identity is independent of temporary paths."""
    from .engine import load_bundle
    if set(sources) != set(CONSTRUCTS):
        raise ValueError('A custom profile requires accuracy, fluency, and prosody bundles.')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cfg = {'schema_version': 'oollim-family-v2', 'feature_protocol': 'pinned-layers-v1', 'family': 'custom', 'selection': 'per-construct',
           'heads': {}, 'files': {}, 'constructs': {}, 'reference_required': True,
           'max_duration_seconds': 120}
    for construct in CONSTRUCTS:
        source = Path(sources[construct]).resolve()
        original = load_bundle(source)
        name = original['heads'][construct]
        for suffix in ('.npz', '.json'):
            source_name = str(Path(name).with_suffix(suffix))
            target_name = construct + suffix
            src = source.parent / source_name
            expected = original['files'][source_name]
            if sha(src) != expected:
                raise OollimError('E_MODEL_CHECKSUM', 'A scoring asset changed while assembling the profile.',
                                 'Restore the original bundle and retry.')
            shutil.copyfile(src, destination / target_name)
            if sha(destination / target_name) != expected:
                raise OollimError('E_MODEL_CHECKSUM', 'A scoring asset could not be copied intact.',
                                 'Check the available disk space and retry.')
            cfg['files'][target_name] = expected
        cfg['heads'][construct] = construct + '.npz'
        cfg['constructs'][construct] = {
            'family': original['family'], 'selection': original.get('selection', 'legacy'),
            'model_version': original['model_version'], 'bundle_sha256': sha(source),
        }
    identity = hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    cfg['configuration_sha256'] = identity
    cfg['model_version'] = 'custom-' + identity[:16]
    result = destination / 'family.json'
    atomic_json(result, cfg)
    load_bundle(result)
    return result

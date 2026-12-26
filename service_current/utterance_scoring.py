"""Current-leaders adapter; all extraction and prediction use the desktop engine."""
import json
import math, os
from pathlib import Path
from oollim_app.common import sha
from oollim_app.scoring import FAMILIES as SOURCES, bundle_path as source_path
FAMILIES=tuple(mode+'-'+f for mode in ('raw','calibrated','nested') for f in SOURCES)
DEFAULT='raw-aesopkoreanocean'
def bundle_path(profile):
    mode,f=profile.split('-',1)
    return source_path(f,mode)

PROFILE='exhaustive-v1-'+DEFAULT
DEVICE = os.getenv('OOLLIM_DEVICE','cpu')
if DEVICE not in ('cpu','cuda:0'):
    raise ValueError('Use cpu or cuda:0')
_CACHE = {} if DEVICE=='cuda:0' else None
CONTRACT = 'oollim-utterance-assessment-v1'
ROOT = Path(__file__).resolve().parents[1]
BUNDLE = bundle_path(DEFAULT)

def family_hashes():
    return json.loads(Path(__file__).with_name('profile.json').read_text())

def model_metadata(family=DEFAULT):
    p=bundle_path(family)
    cfg=json.loads(p.read_text())
    models={}
    for c,h in cfg['heads'].items():
        head=p.parent/h
        meta=json.loads(head.with_suffix('.json').read_text())
        models[c]=dict(family=family,blocks=meta['blocks'],alpha=meta['selected_alpha'],
            checkpoint_sha256=sha(head),metadata_sha256=sha(head.with_suffix('.json')),
            bundle_sha256=sha(p),calibration_embedded=True)
    return models

def load_heads():
    from oollim_app.engine import load_bundle
    pinned=family_hashes()
    if set(pinned)!=set(FAMILIES):raise ValueError('Incomplete API manifest')
    for f in FAMILIES:
        p=bundle_path(f)
        cfg=load_bundle(p)
        if sha(p)!=pinned[f] or cfg['family']!=f or cfg['model_version']!='exhaustive-v1-'+f:
            raise ValueError('Unexpected scoring bundle '+f)
    return load_bundle(BUNDLE)

def result_table(scores, duration):
    row = {}
    for construct in ('accuracy', 'fluency', 'prosody'):
        score = scores[construct]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            raise ValueError('Nonfinite or invalid ridge prediction')
        raw = score * 10
        bounded = min(100., max(0., raw))
        row.update({construct+'_raw_score': raw, construct+'_score': bounded,
                    construct+'_clipped': raw != bounded})
    return dict(schema_version=CONTRACT, provider='oollim',device=DEVICE, profile=PROFILE,
                state='completed', granularity='utterance', segmentation='none',
                duration_seconds=duration, utterance=row, models=model_metadata(),
                score_scale={'minimum':0, 'maximum':100, 'display':'clipped to 0..100',
                             'raw':'unclipped ridge prediction multiplied by 10'},
                method='whole_supplied_audio_with_supplied_reference',
                warnings=['Scores are ridge predictions, not probabilities or percentages.',
                          'Sentence and word clips, if requested by the website, are separately scored experimental estimates.'])

def run(folder, threads=4):
    import fcntl
    from oollim_app.common import RESOURCES
    from oollim_app.engine import assess, load_bundle
    folder = Path(folder)
    load_heads()
    chosen=json.loads((folder/'status.json').read_text()).get('family',DEFAULT)
    features={}
    profiles=FAMILIES if chosen=='all' else (chosen,)
    required={b for f in profiles for m in model_metadata(f).values() for b in m['blocks']}
    primary=DEFAULT if chosen=='all' else chosen
    # Share the existing inference lock with historical research services.
    with (RESOURCES/('oollim-gpu-inference.lock' if _CACHE is not None else 'oollim-cpu-inference.lock')).open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        result = assess(folder/'upload', (folder/'reference.txt').read_text(),
                        bundle_path(primary), folder, lambda *args: None, threads=threads,cuda_cache=_CACHE,feature_sink=features, extra_blocks=required)
    response=result_table(result['scores'],result['duration_seconds'])
    response.update(reference_status=result['reference_status'], family=chosen, family_hashes=family_hashes())
    response['models']=model_metadata(primary)
    if chosen!='all':return response
    from pronunciation.fusion import UnifiedScorer,DIMENSIONS
    import numpy as np
    outputs={}
    for family in (FAMILIES if chosen=='all' else [chosen]):
        path=bundle_path(family)
        cfg=load_bundle(path)
        values={}
        for j,c in enumerate(DIMENSIONS):
            head=UnifiedScorer(path.parent/cfg['heads'][c])
            x=np.concatenate([features[b] for b in head.blocks],axis=1)
            values[c]=float(head.predict_features(x)[0,j])
        outputs[family]=result_table(values,result['duration_seconds'])['utterance']
    if chosen=='all':
        if outputs[DEFAULT]!=response['utterance']:raise ValueError('Pooled output mismatch')
        response['families']=outputs
    return response

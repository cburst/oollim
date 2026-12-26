import csv
import json
from pathlib import Path
from statistics import mean
import pytest
from oollim_app.profiles import current_leaders_path
from oollim_app.scoring import FAMILIES, bundle_path
from oollim_app.engine import load_bundle
from service_current.utterance_scoring import BUNDLE, load_heads, model_metadata

def table(name):
    with (Path(__file__).parents[1]/'results/scalar-v2'/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def test_equal_corpus_selection():
    all_rows = table('all')
    assert len(all_rows)==468
    for chosen in table('selected'):
        groups={}
        for r in all_rows:
            if r['construct']==chosen['construct']:
                groups.setdefault(r['blocks'],{})[r['corpus']]=float(r['cv_mse'])
        assert len(groups)==52
        assert all(set(g)=={'korean','aesop','speechocean'} for g in groups.values())
        assert chosen['blocks']==min(groups,key=lambda k:mean(groups[k].values()))
        assert float(chosen['cv_mse'])==pytest.approx(mean(groups[chosen['blocks']].values()))

def test_release_models():
    assert BUNDLE==current_leaders_path()
    load_heads()
    selected={r['construct']:r['blocks'].split('+') for r in table('selected')}
    assert all(m['family']=='raw-aesopkoreanocean' for m in model_metadata().values())
    fits={(r['family'],r['construct']):float(r['alpha']) for r in table('development')}
    assert len(fits)==21
    for family in FAMILIES:
        p=bundle_path(family,'scalar_mse')
        cfg=load_bundle(p)
        for c,h in cfg['heads'].items():
            meta=json.loads((p.parent/h).with_suffix('.json').read_text())
            assert meta['blocks']==selected[c]
            assert meta['selected_alpha']==fits[family,c]

def test_frozen_public_profiles():
    from service_current.utterance_scoring import family_hashes
    root=Path(__file__).resolve().parents[1]
    with (root/'results/exhaustive/all-leaders.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==66 and len(family_hashes())==21
    for mode in ('raw','calibrated','nested'):
        for family in FAMILIES:
            p=bundle_path(family,mode)
            profile=mode+'-'+family
            cfg=load_bundle(p)
            assert profile in family_hashes() and cfg['family']==profile
            for c,h in cfg['heads'].items():
                candidates=[r for r in rows if (r['mode'],r['family'],r['construct'])==(mode,family,c)]
                assert len(candidates)==1+int(family=='aesopkoreanocean' and c=='accuracy')
                meta=json.loads((p.parent/h).with_suffix('.json').read_text())
                assert meta['training']['leader']==min(candidates,key=lambda r:r['blocks'])
                assert meta['blocks']==meta['training']['leader']['blocks'].split('+')

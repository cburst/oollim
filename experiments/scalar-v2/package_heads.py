"""Build all deployment bundles from public CV outputs. No external results."""
from fit import *
from oollim_app.engine import load_bundle
from pronunciation.fusion import UnifiedScorer
dest=repo/'models/scalar-v2'
groups[:]=[('new',[i],r['blocks'].split('+')) for i,r in enumerate(csv.DictReader(open('../equal/selected.csv')))]
for i,family in enumerate(FAMILIES):
 for rep in ['new']:
  log(f'{i+1}/7 {family} {rep}')
  d=dest/rep/family;d.mkdir(exist_ok=True,parents=True)
  cfg=dict(schema_version='oollim-family-v2',feature_protocol='pinned-layers-v1',family=family,selection='scalar_mse',model_version='scalar-v2-'+rep+'-'+family,heads={},files={},reference_required=True,max_duration_seconds=120)
  for j,c in enumerate(CONSTRUCTS):
   ix=j
   a=np.load(f'heads/{family}-{ix}.npz')
   assert list(a['blocks'])==groups[ix][2]
   col=0
   row=json.loads(str(a['rows']))[col]
   assert row['construct']==c and row['family']==family and row['alpha']==grid[48-a['loss'][col,::-1].argmin()]
   p=d/(c+'.npz');meta=json.loads((repo/'configs/extractor.json').read_text())
   meta.pop('config',None)
   blocks=list(a['blocks'])
   # The historical container stores three columns. Each file supplies exactly one target.
   coef=np.zeros((len(a['mean']),3));coef[:,j]=a['coef'][:,col]
   b=np.zeros(3);b[j]=a['intercept'][col]
   np.savez(p,coef=coef,intercept=b,scaler_mean=a['mean'],scaler_scale=a['scale'],block_gain=a['gain'])
   meta.update(blocks=blocks,block_widths={k:17 if k=='ipa' else 2048 for k in blocks},target_scale='0..10 mapped source scores',selected_alpha=row['alpha'],checkpoint_sha256=digest(p),training=dict(**row,selected_construct=c,method='scalar_mse',cv='five speaker folds',family_sources=FAMILIES[family]))
   p.with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
   cfg['heads'][c]=p.name
   for fp in (p,p.with_suffix('.json')):cfg['files'][fp.name]=digest(fp)
   probe=np.random.default_rng(42).normal(size=(2,len(coef)))
   expected=((probe-a['mean'])/a['scale']*a['gain'])@a['coef'][:,col]+a['intercept'][col]
   assert np.allclose(UnifiedScorer(p).predict_features(probe)[:,j],expected,atol=1e-8,rtol=1e-10)
  (d/'family.json').write_text(json.dumps(cfg,indent=2)+'\n')
  load_bundle(d/'family.json')
manifest=repo/'packaging/source-files.json'
files=set(json.loads(manifest.read_text()))|{'oollim_app/cuda_runtime.py'}|{p.relative_to(repo).as_posix() for p in dest.rglob('*') if p.is_file()}
manifest.write_text(json.dumps(sorted(files),indent=2)+'\n')
log(f'7 selected bundles verified at {dest}')
d=dest/'new'/'aesopkoreanocean'
profile={}
for c in CONSTRUCTS:
 meta=json.loads((d/(c+'.json')).read_text())
 profile[c]=dict(family=d.name,method='scalar_mse',layers='selected',checkpoint_sha256=digest(d/(c+'.npz')),metadata_sha256=digest(d/(c+'.json')),blocks=meta['blocks'],bundle_sha256=digest(d/'family.json'),alpha=meta['selected_alpha'])
(repo/'service_current/profile.json').write_text(json.dumps(profile,indent=2)+'\n')
log('Updated API profile checksums')

"""Run in the public extraction workspace after exhaustive.py."""
from fit import *
from source_report import score
from oollim_app.engine import load_bundle
from pronunciation.fusion import UnifiedScorer
import argparse
if not __debug__: raise RuntimeError('Assertions required')
parser=argparse.ArgumentParser()
parser.add_argument('--results',type=Path,default=repo/'results/exhaustive')
src=parser.parse_args().results
dest=repo/'models/exhaustive'
dims=list(CONSTRUCTS)
leaders={}
for r in csv.DictReader(open(src/'all-leaders.csv')):
 key=r['mode'],r['family'],r['construct']
 assert int(r['rank'])==1
 if key not in leaders or r['blocks']<leaders[key]['blocks']:leaders[key]=r
assert len(leaders)==63
metrics={}
for mode in ['raw','calibrated','nested']:
 log('Checking '+mode)
 for r in csv.DictReader(open(src/mode/'corpus-metrics.csv')):
  k=mode,r['family'],r['construct']
  if r['blocks']==leaders[k]['blocks']:metrics[k,r['corpus']]=r
assert len(metrics)==189
cs={}
keys=set(b for r in leaders.values() for b in r['blocks'].split('+'))
for n in FAMILIES['aesopkoreanocean']:
 log('Loading public features '+n)
 c=cs[n]=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
 x={'ipa':c['features']['ipa']}
 for e in ('xlsr','xeus','phoneticxeus'):
  p=Path('equal')/f'{n}-{e}.npz' if n!='speechocean' else Path('screen')/('xlsr-layers-v1/extraction/speechocean-pooled.npz' if e=='xlsr' else f'all-encoder-layers-v1/{e}/pooled.npz')
  with np.load(p) as z:
   assert list(z['recording_ids'])==[r['recording_id'] for r in c['rows']]
   for k in keys:
    if k.startswith(e+':'):x[k]=z[k.split(':')[1]]
 c['features']=x
def features(n,blocks,train):
 c=cs[n]
 return np.hstack([c['features'][b][c['train']==train] for b in blocks])
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
bank={}
lines=['# Public development leaders','','Each row specifies one deployed profile. Entries show the selected blocks and macro points out of 300. See [all first places](all-leaders.csv) for penalties, calibration coefficients, metrics and ties. The three-source accuracy ties use XEUS baseline by lexical block order.','','|Profile|Accuracy|Fluency|Prosody|','|---|---|---|---|']
for mode in ('raw','calibrated','nested'):
 for f,names in FAMILIES.items():
  profile=mode+'-'+f
  log(f'{len(lines)-5}/21 {profile}')
  d=dest/profile;d.mkdir(parents=True,exist_ok=True)
  cfg=dict(schema_version='oollim-family-v2',feature_protocol='pinned-layers-v1',family=profile,selection=mode,model_version='exhaustive-v1-'+profile,heads={},files={},reference_required=True,max_duration_seconds=120)
  cells=[profile]
  for j,c in enumerate(dims):
   key=mode,f,c
   r=leaders[key];blocks=r['blocks'].split('+')
   cells.append(r['blocks']+' '+format(float(r['total']),'.3f'))
   a=float(r['alpha']);s=float(r['slope']);b=float(r['intercept'])
   cache=f,r['blocks'],a
   if cache not in bank:
    x=np.vstack([features(n,blocks,True) for n in names])
    y=np.vstack([cs[n]['targets'][cs[n]['train']] for n in names])
    w=np.concatenate([np.full(sum(cs[n]['train']),1/(len(names)*sum(cs[n]['train']))) for n in names])
    g=np.concatenate([np.full(cs[names[0]]['features'][k].shape[1],np.sqrt(2048/cs[names[0]]['features'][k].shape[1])) for k in blocks])
    mu,sd,ym,coefs=weighted_fit(x,y,w,[a],g)
    bank[cache]=mu,sd,ym,coefs[a],g
   mu,sd,ym,coef,g=bank[cache]
   p=d/(c+'.npz')
   z=np.zeros_like(coef);z[:,j]=coef[:,j]*s
   intercept=np.zeros(3);intercept[j]=ym[j]*s+b
   np.savez(p,coef=z,intercept=intercept,scaler_mean=mu,scaler_scale=sd,block_gain=g)
   meta=json.loads((repo/'configs/extractor.json').read_text());meta.pop('config',None)
   meta.update(blocks=blocks,block_widths={k:17 if k=='ipa' else 2048 for k in blocks},target_scale='0..10 mapped source scores',selected_alpha=a,checkpoint_sha256=digest(p),training=dict(leader=r,family_sources=names,calibration_embedded=True))
   dump(p.with_suffix('.json'),meta)
   cfg['heads'][c]=p.name
   for fp in (p,p.with_suffix('.json')):cfg['files'][fp.name]=digest(fp)
   head=UnifiedScorer(p)
   for n,v in cs.items():
    pred=head.predict_features(features(n,blocks,False))[:,j]
    observed=score(v['targets'][~v['train'],j],pred)
    for m,value in observed.items():
     target=float(metrics[key,n][m])
     assert abs(value-target)<1e-6,(key,n,m,value,target)
  dump(d/'family.json',cfg);load_bundle(d/'family.json')
  lines.append('| '+' | '.join(cells)+' |')
(src/'LEADERS.md').write_text('\n'.join(lines)+'\n')
log('Verified 63 heads against 189 public development evaluations at '+str(dest))

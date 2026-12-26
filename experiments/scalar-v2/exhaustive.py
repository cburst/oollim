"""Exhaustive public ridge study. Run with Python 3.11 from the prepared cache directory."""
import argparse,statistics as st,html,math
from fit import *
from source_report import score
import hashlib,fcntl,itertools
from scipy.linalg import solve
from collections import defaultdict
if not __debug__:raise RuntimeError('Validation requires assertions')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--work',type=Path,default=Path('exhaustive'))
parser.add_argument('--report-only',action='store_true')
parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
args=parser.parse_args()
work=args.work.resolve()
work.mkdir(exist_ok=True,parents=True)
lock=open(work/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
allnames=FAMILIES['aesopkoreanocean']
cs={};seen=set();sig=[args.device,np.__version__]
if args.device=="cuda":
 import torch
 sig.extend([str(torch.__version__),torch.version.cuda])
 if not args.report_only:
  log("FP64 CUDA ridge | "+torch.cuda.get_device_name(0))
  torch.cuda.set_per_process_memory_fraction(.28)
def track(p):
 sig.append(digest(p));return p
def options(e):
 indices=[8,12,14,16,19,22,24] if e=='xlsr' else [6,10,11,13,15,17,19]
 return [None,e+':baseline']+[e+':block'+str(i) for i in indices]
spec={}
for group in itertools.product(*(options(e) for e in ('xlsr','xeus','phoneticxeus'))):
 if not any(group):continue
 for extra in ([],['ipa']):
  spec['+'.join([k for k in group if k]+extra)]=range(3)
assert len(spec)==1456
keys=set(k for b in spec for k in b.split('+'))
for n in allnames:
 log('Validating '+n)
 c=cs[n]=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
 sig.append(c['manifest_sha256'])
 f=c['fold']=folds(c)
 for field in ['audio_sha256','speaker_id']:
  groups={}
  for r,i in zip(c['rows'],f):
   k=r[field];assert groups.setdefault(k,i)==i
  if field=='audio_sha256':
   assert not seen.intersection(groups);seen.update(groups)
 x={'ipa':c['features']['ipa']}
 for e in ('xlsr','xeus','phoneticxeus'):
  p=Path('equal')/f'{n}-{e}.npz' if n!='speechocean' else Path('screen')/('xlsr-layers-v1/extraction/speechocean-pooled.npz' if e=='xlsr' else f'all-encoder-layers-v1/{e}/pooled.npz')
  with np.load(track(p)) as z:
   assert list(z['recording_ids'])==[r['recording_id'] for r in c['rows']]
   for k in keys:
    if k.startswith(e+':'):x[k]=z[k.split(':')[1]]
 assert all(np.isfinite(a).all() for a in x.values())
 c['features']=x
sig.extend([digest(__file__),digest(Path(sys.modules['fit'].__file__)),digest(Path(sys.modules['source_report'].__file__))])
tag=hashlib.sha256(str(sig).encode()).hexdigest()
cache=work/tag;cache.mkdir(exist_ok=True)
(work/'current').write_text(tag)
def stack(names,k):
 return np.vstack([cs[n]['features'][k] for n in names])
dev=np.concatenate([np.full(sum(c['fold']<0),i) for i,c in enumerate(cs.values())])
vy=np.vstack([c['targets'][c['fold']<0] for c in cs.values()])
vx={k:np.vstack([c['features'][k][c['fold']<0] for c in cs.values()]) for k in keys}
def fixed(x,y,w,g,xv,alphas):
 mu=w@x;sd=np.sqrt(w@((x-mu)**2));sd[sd<1e-8]=1
 z=(x-mu)/sd*g*np.sqrt(w[:,None]);u=(xv-mu)/sd*g
 ym=w@y;t=(y-ym)*np.sqrt(w[:,None])
 gram=z@z.T;cross=u@z.T;diag=np.diag_indices(len(z));orig=gram[diag].copy()
 ans=np.empty((len(u),len(alphas)))
 for a in sorted(set(alphas)):
  cols=np.flatnonzero(np.asarray(alphas)==a)
  gram[diag]=orig+a
  ans[:,cols]=cross@solve(gram,t[:,cols],assume_a='pos')+ym[cols]
 return ans

if args.device=="cuda":
 def gpu(a):
  return torch.as_tensor(a,dtype=torch.float64,device="cuda")
 def path(x,y,w,g,xv,alphas=None):
  y,w,g=gpu(y),gpu(w),gpu(g)
  # Advanced indexing supplies a private training matrix for this fold.
  z=x
  mu=w@z
  z.sub_(mu)
  sd=(w@z.square()).sqrt()
  sd[sd<1e-8]=1
  scale=g/sd
  sw=w.sqrt()[:,None]
  z.mul_(scale).mul_(sw)
  u=(gpu(xv)-mu)*scale
  ym=w@y
  t=(y-ym)*sw
  if len(z)<=z.shape[1]:
   d,q=torch.linalg.eigh(z@z.T)
   l=(u@z.T)@q
   r=q.T@t
  else:
   d,q=torch.linalg.eigh(z.T@z)
   l=u@q
   r=q.T@(z.T@t)
  if alphas is not None:
   return (l@(r/(d.clamp_min(0)[:,None]+gpu(alphas)))+ym).cpu().numpy()
  beta=r[:,:,None]/(d.clamp_min(0)[:,None,None]+gpu(grid))
  return ((l@beta.flatten(1)).reshape(len(u),y.shape[1],-1)+ym[None,:,None]).cpu().numpy()
 fixed=path

def evaluate(family):
 names=FAMILIES[family]
 f=np.concatenate([cs[n]['fold'] for n in names])
 y=np.vstack([cs[n]['targets'] for n in names])
 labels=np.concatenate([np.full(len(cs[n]['fold']),i) for i,n in enumerate(names)])
 def weights(t):
  l=labels[t];return 1/(len(names)*np.bincount(l)[l])
 for step,(b,dims) in enumerate(spec.items(),1):
  dest=cache/f'{family}-{step:03}.json'
  if dest.exists():
   existing=json.loads(dest.read_text())
   assert len(existing)==27 and all(v['blocks']==b and v['family']==family for v in existing)
   continue
  js=sorted(dims);blocks=b.split('+')
  msg=f'{family} {step}/{len(spec)}'
  log(msg+' '+b)
  x=np.hstack([stack(names,k) for k in blocks]).astype(float)
  g=np.concatenate([np.full(cs[names[0]]['features'][k].shape[1],np.sqrt(2048/cs[names[0]]['features'][k].shape[1])) for k in blocks])
  if args.device=="cuda":x=gpu(x)
  target=y[:,js]
  tr=f>=0
  inner=np.full((5,5,len(js),len(grid)),np.nan)
  # Each unordered pair shares one fit. Each excluded fold is scored separately.
  for a,bfold in itertools.combinations(range(5),2):
   t=tr&(f!=a)&(f!=bfold);v=(f==a)|(f==bfold)
   assert not (t&v).any() and np.all((t|v)==tr)
   raw=path(x[t],target[t],weights(t),g,x[v])
   for outer,val in [(a,bfold),(bfold,a)]:
    mask=f[v]==val
    train=tr&(f!=outer)
    wi=weights(train)[f[train]==val]
    inner[outer,val]=np.einsum('i,ijk->jk',wi,(raw[mask]-target[f==val,:,None])**2)
  assert np.isfinite(inner).all(axis=(2,3)).sum()==20
  losses=np.nansum(inner,axis=1)
  penalties=grid[len(grid)-1-losses[:,:,::-1].argmin(2)]
  cv=np.full((len(f),3,len(grid)),np.nan)
  for outer in range(5):
   t=tr&(f!=outer);v=f==outer
   assert not (t&v).any() and set(f[t])==set(range(5))-{outer}
   cv[v]=path(x[t],target[t],weights(t),g,x[v])
  assert np.isfinite(cv[tr]).all() and np.isnan(cv[~tr]).all()
  w=weights(tr)
  errors=np.einsum('i,ijk->jk',w,(cv[tr]-target[tr,:,None])**2)
  ix=len(grid)-1-errors[:,::-1].argmin(1)
  alphas=grid[ix].tolist()
  ordinary=cv[tr][:,np.arange(3),ix]
  nested=np.empty_like(ordinary)
  for outer in range(5):
   nested[f[tr]==outer]=cv[f==outer][:,np.arange(3),len(grid)-1-losses[outer,:,::-1].argmin(1)]
  maps={'raw':(np.zeros(3),np.ones(3))}
  for mode,oof in [('calibrated',ordinary),('nested',nested)]:
   mx=w@oof;my=w@target[tr]
   slope=(w@((oof-mx)*(target[tr]-my)))/(w@((oof-mx)**2))
   offset=my-mx*slope
   assert np.isfinite(slope).all() and np.allclose(w@(oof*slope+offset),my)
   maps[mode]=(offset,slope)
  pred=fixed(x[tr],target[tr],w,g,np.hstack([vx[k] for k in blocks]),alphas)
  result=[]
  for j,d in enumerate(CONSTRUCTS):
   for ci,n in enumerate(allnames):
    mask=dev==ci
    for mode,(offset,slope) in maps.items():
     metrics=score(vy[mask,j],pred[mask,j]*slope[j]+offset[j])
     result.append(dict(family=family,construct=d,blocks=b,mode=mode,alpha=alphas[j],
      cv_mse=errors[j,ix[j]],slope=slope[j],intercept=offset[j],corpus=n,in_training=n in names,
      n=int(mask.sum()),**{f'outer_{q+1}_alpha':penalties[q,j] for q in range(5)},**metrics))
  tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False));tmp.replace(dest)
 log(f'{family} complete')
base=cache
def write(p,t):
 tmp=p.with_suffix('.tmp');tmp.write_text(t);tmp.replace(p)
def table(p,rows):
 tmp=p.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 tmp.replace(p)
def report(cache,mode,trial=False):
 out=base/('check' if trial else 'results')/mode;out.mkdir(exist_ok=True,parents=True)
 rows=[];ranges=defaultdict(list);metrics=['spearman','qwk','mae']
 for index,p in enumerate(sorted(cache.glob('*.json')),1):
  if index%1000==0:log(f'{mode} reporting {index}/10192')
  for r in json.loads(p.read_text()):
   if trial and r['family']!='aesop':continue
   rows.append(r)
   assert r['n']==dict(aesop=36,speechocean=500,korean=636)[r['corpus']]
   for m in metrics:
    v=r[m];assert math.isfinite(v)
    ranges[r['construct'],r['corpus'],m].append(v)
 n=1 if trial else 7
 assert len(rows)==n*39312 and len(ranges)==27 and all(len(v)==n*4368 for v in ranges.values())
 bounds={k:(min(v),max(v)) for k,v in ranges.items()}
 groups=defaultdict(list)
 for r in rows:
  if r['mode']!=mode:continue
  for m in metrics:
   a,b=bounds[r['construct'],r['corpus'],m]
   assert b>a
   r[m+'_points']=100*((b-r[m]) if m=='mae' else (r[m]-a))/(b-a)
  r['total']=sum(r[m+'_points'] for m in metrics)
  groups[r['family'],r['construct'],r['blocks']].append(r)
 assert len(groups)==4368*n
 ranks=defaultdict(list)
 for (family,d,b),rr in groups.items():
  assert len({r['corpus'] for r in rr})==len(rr)==3 and len({r['alpha'] for r in rr})==1
  a=dict(mode=mode,family=family,construct=d,blocks=b,alpha=rr[0]['alpha'],slope=rr[0]['slope'] if mode!='raw' else 1.,intercept=rr[0]['intercept'] if mode!='raw' else 0.)
  for k in ['total',*metrics,*(m+'_points' for m in metrics)]:a[k]=st.mean(r[k] for r in rr)
  assert 0<=a['total']<=300 and abs(a['total']-sum(a[m+'_points'] for m in metrics))<1e-9
  for r in rr:a[r['corpus']+'_total']=r['total']
  ranks[d,family].append(a)
 assert len(ranks)==3*n
 leaders=[];allrows=[]
 for k,values in sorted(ranks.items()):
  assert len(values)==1456
  values.sort(key=lambda x:(-x['total'],x['blocks']))
  for j,a in enumerate(values):
   a['rank']=values[j-1]['rank'] if j and values[j-1]['total']==a['total'] else j+1
   a['gap_to_first']=values[0]['total']-a['total']
   if a['rank']==1:leaders.append(a)
  allrows.extend(values)
 leaders.sort(key=lambda r:(r['construct'],-r['total']))
 rows=[r for r in rows if r['mode']==mode];table(out/'corpus-metrics.csv',rows);table(out/'ranking.csv',allrows);table(out/'leaders.csv',leaders)
 s="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Oollim · Public development comparison</title>
 <style>body{font:16px system-ui;color:#183248;margin:4% auto;max-width:1180px;padding:1em}table{font-size:14px;width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #cbd7df;text-align:right}td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}th{background:#17415a;color:white}h2{margin-top:2em}p{max-width:90ch;line-height:1.55}small{color:#43617a}</style>
 <h1>Oollim · Public development comparison</h1>
 <p>One row per training family and construct, with exact ties retained. Each development corpus has one third of the weight. Within a corpus and construct, each metric spans 0–100 across all candidates. Higher Spearman and QWK and lower MAE earn more points. The total averages the three corpus sums. Raw metrics are arithmetic means across corpora.</p>
 <p>Each scalar penalty was tuned by training-fold MSE. Development scores guide selection and may be optimistic. Korean fluency and prosody share a reference target. All eight cached representations per encoder were eligible.</p>"""
 names=dict(aesop='J-AESOP',korean='Korean',speechocean='SpeechOcean',aesopocean='J-AESOP + SpeechOcean',koreanocean='Korean + SpeechOcean',koreanaesop='Korean + J-AESOP',aesopkoreanocean='All three')
 for d in ['accuracy','fluency','prosody']:
  s+=f'<h2>{d.title()}</h2><table><tr><th>Training</th><th>Features</th><th>ρ</th><th>QWK</th><th>MAE</th><th>Total / 300</th></tr>'
  for a in leaders:
   if a['construct']!=d:continue
   features=html.escape(a['blocks'].replace(':baseline',' final').replace(':block',' ').replace('+',' + '))
   s+=f"<tr><td>{names[a['family']]}</td><td>{features}</td><td>{a['spearman']:.3f}</td><td>{a['qwk']:.3f}</td><td>{a['mae']:.3f}</td><td><b>{a['total']:.2f}</b></td></tr>"
  s+='</table>'
 title='Out of the box' if mode=='raw' else ('Nested penalty selection and calibration' if mode=='nested' else 'Out-of-fold linear calibration')
 s=s.replace('Public development comparison',title).replace('across all candidates','across raw and both calibrated candidate sets together')
 write(out/'leaders.html',s+'<p><small>MAE in 0–10 score units. QWK uses bounded scores rounded to integer points on a 0–100 scale.</small></p></html>')
 write(out/'complete.json',json.dumps(dict(cache=cache.name,comparisons=len(groups),metrics=len(rows),leaders=len(leaders),trial=trial)))
 log(f'Checked {len(groups)} comparisons, {len(rows)} corpus rows. Results in {out}')
def both(trial=False):
 for mode in ['raw','calibrated','nested']:report(cache,mode,trial)
 out=base/('check' if trial else 'results')
 winners=[]
 for mode in ['raw','calibrated','nested']:
  with (out/mode/'leaders.csv').open() as f:winners.extend(csv.DictReader(f))
 table(out/'all-leaders.csv',winners)
 log('Saved combined leaders '+str(out))

log(f'Public grid validated | {len(spec)} combinations x 7 families | {cache}')
if not args.report_only:
 for family in ('aesop','speechocean','korean','aesopocean','koreanaesop','koreanocean','aesopkoreanocean'):
  for attempt in range(4):
   try:
    evaluate(family);break
   except (OSError,MemoryError,np.linalg.LinAlgError,torch.cuda.OutOfMemoryError if args.device=="cuda" else MemoryError) as exc:
    if attempt==3:raise
    log(f'{type(exc).__name__} retry from checkpoint in {10*2**attempt}s')
    time.sleep(10*2**attempt)
assert len(list(cache.glob('*.json')))==10192
both()
log(f'Complete | 275184 metric rows | {base}/results')

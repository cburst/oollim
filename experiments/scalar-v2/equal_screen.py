"""Select layers on equal-corpus training CV, then evaluate on disjoint development speakers."""
from fit import *
from itertools import combinations,product
work=Path('equal')
enc=('xlsr','xeus','phoneticxeus')
names=('speechocean','aesop','korean')
sets={}
def setup(n):
 global inputs,cache,y,f,tr,dev
 if n not in sets:
  log('Checking '+n)
  c=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
  inputs={'ipa':c['features']['ipa']}
  sig=[c['manifest_sha256'],digest(Path(__file__).with_name('fit.py')),digest(__file__)]
  for e in enc:
   p=work/f'{n}-{e}.npz' if n!='speechocean' else Path('screen')/('xlsr-layers-v1/extraction/speechocean-pooled.npz' if e=='xlsr' else f'all-encoder-layers-v1/{e}/pooled.npz')
   sig.append(digest(p))
   with np.load(p) as z:
    assert list(z['recording_ids'])==[r['recording_id'] for r in c['rows']]
    for k in z.files:
     if k=='baseline' or k.startswith('block'):
      a=z[k];assert a.shape==(len(c['rows']),2048) and np.isfinite(a).all()
      inputs[e+':'+k]=a
    log(f"{n} {e} baseline RMS difference {np.mean((z['baseline']-c['features'][e])**2)**.5:.6g}")
  assert len(inputs)==25
  import hashlib
  cache=work/(n+'-'+hashlib.sha256(str(sig).encode()).hexdigest()[:16])
  cache.mkdir(exist_ok=True)
  sets[n]=(inputs,cache,c['targets'],folds(c))
 inputs,cache,y,f=sets[n];tr=f>=0;dev=~tr
def run(spec):
 name='+'.join(spec);p=cache/(name.replace(':','-')+'.json')
 if p.exists():return json.loads(p.read_text())
 log(f'{len(list(cache.glob("*.json")))} configuration {name}')
 x=np.hstack([inputs[k] for k in spec]).astype(float)
 g=np.hstack([np.full(inputs[k].shape[1],np.sqrt(2048/inputs[k].shape[1])) for k in spec])
 cv=np.zeros((len(y),3,len(grid)))
 for i in range(5):
  t=tr&(f!=i);v=f==i
  cv[v]=path(x[t],y[t],np.ones(t.sum())/t.sum(),g,x[v])
 loss=np.mean((cv[tr]-y[tr,:,None])**2,axis=0);idx=48-loss[:,::-1].argmin(1)
 assert np.isfinite(loss).all()
 pred=path(x[tr],y[tr],np.ones(tr.sum())/tr.sum(),g,x[dev])
 rows=[]
 for j,b in enumerate(idx):
  err=pred[:,j,b]-y[dev,j]
  rows.append(dict(construct=CONSTRUCTS[j],blocks=name,alpha=grid[b],cv_mse=loss[j,b],dev_mse=np.mean(err**2),dev_mae=np.mean(abs(err)),dev_rho=spearmanr(pred[:,j,b],y[dev,j]).statistic))
 tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(p)
 return rows

def save(name,rows):
 with (work/name).open('w',newline='') as fp:
  w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 log(f'Saved {len(rows)} to {work/name}')
def macro(rows):
 groups={}
 for r in rows:groups.setdefault((r['construct'],r['blocks']),[]).append(r)
 out=[]
 for (dim,b),rr in groups.items():
  assert sorted(r['corpus'] for r in rr)==sorted(names)
  out.append(dict(construct=dim,blocks=b,**{k:np.mean([r[k] for r in rr]) for k in ('cv_mse','dev_mse','dev_mae','dev_rho')}))
 return out
single=[]
for n in names:
 setup(n)
 single.extend(dict(corpus=n,**r) for k in inputs if k!='ipa' for r in run([k]))
save('single.csv',single)
means=macro(single)
rows=[]
for j,dim in enumerate(CONSTRUCTS):
 best={e:min((r for r in means if r['construct']==dim and r['blocks'].startswith(e+':block')),key=lambda r:(r['cv_mse'],int(r['blocks'].split('block')[1])))['blocks'] for e in enc}
 log(f'{dim} training shortlist {best}')
 for n in names:
  setup(n)
  for size in [1,2,3]:
   for subset in combinations(enc,size):
    for spec in product(*[(e+':baseline',best[e]) for e in subset]):
     for ipa in [(),('ipa',)]:rows.append(dict(corpus=n,**run(spec+ipa)[j]))
assert len(rows)==468
save('all.csv',rows)
m=macro(rows)
save('macro.csv',m)
selected=[min((r for r in m if r['construct']==d),key=lambda r:(r['cv_mse'],r['blocks'])) for d in CONSTRUCTS]
save('selected.csv',selected)
save('by-corpus.csv',[r for r in rows if any(r['construct']==s['construct'] and r['blocks']==s['blocks'] for s in selected)])

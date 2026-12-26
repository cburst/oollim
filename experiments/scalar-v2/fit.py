from progress import *
import numpy as np, json,csv
from reproduce.train import FAMILIES,CONSTRUCTS,load_corpus,digest,weighted_fit
from scipy.stats import spearmanr
grid=np.logspace(-6,6,49)
groups=[('old',[0],['xeus','phoneticxeus','ipa']),('old',[1,2],['xeus','xlsr']),('new',[0],['xeus:baseline','xlsr:block16','phoneticxeus:block17','ipa']),('new',[1],['xeus:block17','xlsr:block16'])]
def folds(c):
 speakers={}
 for i,r in enumerate(c['rows']):
  if c['train'][i]:speakers.setdefault(r['speaker_id'],[]).append(i)
 rng=np.random.default_rng(42)
 keys=sorted(speakers);rng.shuffle(keys)
 f=np.full(len(c['rows']),-1);sizes=np.zeros(5,int)
 for s in sorted(keys,key=lambda s:-len(speakers[s])):
  j=int(sizes.argmin());f[speakers[s]]=j;sizes[j]+=len(speakers[s])
 assert sizes.min()>0
 return f
def path(x,y,w,g,xv):
 mu=w@x;sd=np.sqrt(w@((x-mu)**2));sd[sd<1e-8]=1
 z=(x-mu)/sd*g*np.sqrt(w[:,None]);u=(xv-mu)/sd*g
 ym=w@y;t=(y-ym)*np.sqrt(w[:,None])
 if len(z)<=z.shape[1]:
  d,q=np.linalg.eigh(z@z.T);l=(u@z.T)@q;r=q.T@t
 else:
  d,q=np.linalg.eigh(z.T@z);l=u@q;r=q.T@(z.T@t)
 return (l@(r[:,:,None]/(np.maximum(d,0)[:,None,None]+grid)).reshape(len(d),-1)).reshape(len(u),y.shape[1],-1)+ym[None,:,None]
def run():
 log('Checking 3 manifests and fold separation')
 cs={};seen=set()
 with np.load('layers.npz') as a:
  for n in FAMILIES['aesopkoreanocean']:
   c=cs[n]=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
   assert c['manifest_sha256']==a[n]
   c['fold']=folds(c)
   hashes={}
   for r,f in zip(c['rows'],c['fold']):
    h=r['audio_sha256'];assert h not in seen and hashes.setdefault(h,f)==f
   seen.update(hashes)
   for k in a.files:
    if k.startswith(n+'_'):c['features'][k[len(n)+1:]]=a[k].astype(float)
 dest=Path('heads');dest.mkdir(exist_ok=True)
 protocol=dict(grid=grid.tolist(),seed=42,train_code=digest(__file__),layers=digest('layers.npz'),sources={n:c['manifest_sha256'] for n,c in cs.items()},folds={n:c['fold'].tolist() for n,c in cs.items()},groups=groups)
 pj=Path('protocol.json')
 if pj.exists():assert json.loads(pj.read_text())==json.loads(json.dumps(protocol))
 pj.write_text(json.dumps(protocol))
 table=[]
 for k,(family,names) in enumerate(FAMILIES.items()):
  f=np.concatenate([cs[n]['fold'] for n in names])
  corpus=np.concatenate([np.full(len(cs[n]['fold']),i) for i,n in enumerate(names)])
  def weights(mask):
   labels=corpus[mask]
   return 1/(len(names)*np.bincount(labels)[labels])
  for p,(rep,js,blocks) in enumerate(groups):
   label=f'{k*len(groups)+p+1}/{len(FAMILIES)*len(groups)} {family} {rep} {js}'
   file=dest/f'{family}-{p}.npz'
   if file.exists():
    with np.load(file) as a:table.extend(json.loads(str(a['rows'])))
    log(label+' cached');continue
   x=np.vstack([np.hstack([cs[n]['features'][b] for b in blocks]) for n in names])
   y=np.vstack([cs[n]['targets'][:,js] for n in names])
   g=np.concatenate([np.full(v.shape[1],np.sqrt(2048/v.shape[1])) for v in [cs[names[0]]['features'][b] for b in blocks]])
   cv=np.zeros((len(f),len(js),len(grid)))
   for j in range(5):
    log(label+f' fold {j+1}/5')
    tr=(f>=0)&(f!=j);va=f==j
    cv[va]=path(x[tr],y[tr],weights(tr),g,x[va])
   tr=f>=0;va=f<0
   loss=np.einsum('i,ijk->jk',weights(tr),(cv[tr]-y[tr,:,None])**2)
   assert np.isfinite(loss).all()
   ix=48-loss[:,::-1].argmin(1)
   alphas=grid[ix].tolist()
   mu,sd,ym,coefs=weighted_fit(x[tr],y[tr],weights(tr),alphas,g)
   coef=np.column_stack([coefs[a][:,i] for i,a in enumerate(alphas)])
   pred=((x[va]-mu)/sd*g)@coef+ym
   rows=[]
   for i,j in enumerate(js):
    m=[corpus[va]==l for l in range(len(names))]
    rows.append(dict(family=family,representation=rep,construct=CONSTRUCTS[j],alpha=alphas[i],boundary=bool(ix[i] in (0,48)),cv_mse=loss[i,ix[i]],dev_mse=np.mean([np.mean((pred[t,i]-y[va][t,i])**2) for t in m]),dev_rho=np.mean([spearmanr(pred[t,i],y[va][t,i]).statistic for t in m]),dev_mae=np.mean([np.mean(abs(pred[t,i]-y[va][t,i])) for t in m])))
   np.savez(dest/'tmp.npz',rows=json.dumps(rows),coef=coef,mean=mu,scale=sd,gain=g,intercept=ym,blocks=blocks,loss=loss)
   (dest/'tmp.npz').replace(file);table.extend(rows)
   log(label+' saved '+str(alphas))
 with open('development.csv','w',newline='') as s:
  w=csv.DictWriter(s,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
 log(f'Finished {len(table)} models, development.csv')
if __name__=='__main__':run()

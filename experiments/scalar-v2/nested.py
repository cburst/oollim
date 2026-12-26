from fit import *
from reproduce.train import ALPHAS,HISTORICAL_ALPHAS
from scipy.stats import rankdata
out=Path('source-only');out.mkdir(exist_ok=True)
wide=sorted(set([float(10**v) for v in np.arange(-6,3.01,.5)]+ALPHAS+HISTORICAL_ALPHAS))
def fine(a):return list(a*np.logspace(-.5,.5,9))
pen=np.array(sorted(set(grid)|set(wide)|set(b for a in wide for b in fine(a))))
rules=['MSE','1G-S','1G-AMAE','5G-AMAE','3RB-C','3RB-A']
def predict(x,y,tr,va,g,alphas):
 mean=x[tr].mean(0);sd=x[tr].std(0);sd[sd<1e-8]=1
 n=tr.sum();z=(x[tr]-mean)*(g/sd/np.sqrt(n));v=(x[va]-mean)*(g/sd)
 ym=y[tr].mean(0);t=(y[tr]-ym)/np.sqrt(n)
 d,q=np.linalg.eigh(z@z.T)
 right=(q.T@t)[:,:,None]/(np.maximum(0,d)[:,None,None]+alphas)
 return (((v@z.T)@q)@right.reshape(n,-1)).reshape(len(v),3,-1)+ym[None,:,None]
def choose(pred,y,j):
 cand={}
 for ratio,(a,p) in pred.items():
  yt=y[:,j]
  yy=rankdata(yt);yy-=yy.mean()
  s=rankdata(p[:,j],axis=0);s-=s.mean(0)
  rho=yy@s/(np.linalg.norm(yy)*np.linalg.norm(s,axis=0))
  mae=np.mean(abs(p[:,j]-yt[:,None]),axis=0)
  acc=np.mean(abs(p[:,0]-y[:,0,None]),axis=0)
  mse=np.mean((p[:,j]-yt[:,None])**2,axis=0)
  assert np.isfinite(rho).all()
  for i,b in enumerate(a):cand[ratio,b]=(mse[i],rho[i],mae[i],acc[i])
 def best(opts,method):
  def key(pair):
   r,b=pair;mse,rho,mae,acc=cand[pair]
   if method=='MSE':return (mse,-b)
   if method in ('3RB-C','1G-S'):return (-rho,mae,r!=1,-b)
   return (acc,r!=1,-b)
  return min(opts,key=key)
 for rule,values in zip(rules,[grid,ALPHAS,ALPHAS,HISTORICAL_ALPHAS,wide,wide]):
  k=best([(1,a) for a in values],rule)
  if rule.startswith('3RB'):
   k=best([(1,a) for a in wide+fine(k[1])],rule)
   if j:k=best([k]+[(r,a) for r in pred for a in wide],rule)
  yield rule,k
def split(c,mask):
 f=folds(dict(rows=c['rows'],train=mask))
 assert set(f[mask])==set(range(5))
 for key in ['speaker_id','audio_sha256']:
  known={}
  for row,fold in zip(c['rows'],f):assert known.setdefault(row[key],fold)==fold
 return f
def run():
 for n in ['aesop','speechocean','korean']:
  c=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
  y=c['targets'];outer=split(c,np.ones(len(y),bool))
  for k in range(5):
   tr=outer!=k;va=~tr;inner=split(c,tr)
   for label,js,bs in groups[:2]:
    tag=f'{n}-{k}-{js[0]}'
    file=out/(tag+'.npz')
    if file.exists():
     cached=np.load(file);assert str(cached['code'])==digest(__file__) and str(cached['source'])==c['manifest_sha256'] and np.array_equal(cached['inner'],inner) and np.array_equal(cached['outer'],outer)
     log(tag+' cached');continue
    x=np.hstack([c['features'][b] for b in bs]);width=x.shape[1]
    g=np.concatenate([np.full(c['features'][b].shape[1],np.sqrt(2048/c['features'][b].shape[1])) for b in bs])
    ratios=[1] if js==[0] else [1,.25,4]
    gains={r:g*np.r_[np.full(2048,r**.25),np.full(width-2048,r**-.25)] for r in ratios}
    preds={}
    for r in ratios:
     alphas=pen if r==1 else np.array(wide)
     cv=np.zeros((len(y),3,len(alphas)))
     for f in range(5):
      log(f'{tag} outer {k+1}/5 ratio {r} inner {f+1}/5')
      mask=inner==f
      cv[mask]=predict(x,y,tr&~mask,mask,gains[r],alphas)
     preds[r]=(alphas,cv[tr])
    choices={(j,m):v for j in js for m,v in choose(preds,y[tr],j)}
    result=np.empty((len(js),len(rules),va.sum()))
    for r in ratios:
     aa=sorted(set(a for rr,a in choices.values() if rr==r))
     if not aa:continue
     p=predict(x,y,tr,va,gains[r],np.array(aa))
     for (j,m),(rr,a) in choices.items():
      if rr==r:result[js.index(j),rules.index(m)]=p[:,j,aa.index(a)]
    assert np.isfinite(result).all()
    np.savez(out/'tmp.npz',pred=result,source=c['manifest_sha256'],outer=outer,inner=inner,choices=np.array([[choices[j,m] for m in rules] for j in js]),code=digest(__file__))
    (out/'tmp.npz').replace(file);log(tag+' saved')
 log('Finished all 30 outer fold feature fits')
if __name__=='__main__':run()

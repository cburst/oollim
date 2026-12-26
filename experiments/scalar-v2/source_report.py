from nested import *
def write(name,rows):
 with open(out/name,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 log(f'Wrote {len(rows)} rows to {out/name}')
def score(y,p):
 a=np.floor(np.clip(y*10,0,100)+.5);b=np.floor(np.clip(p*10,0,100)+.5)
 return dict(mse=np.mean((p-y)**2),mae=np.mean(abs(p-y)),spearman=spearmanr(y,p).statistic,pearson=np.corrcoef(y,p)[0,1],qwk=1-np.mean((a-b)**2)/(a.var()+b.var()+(a.mean()-b.mean())**2))
def main(dev):
 table=[];tuning=[];changes=[];foldreport=[]
 historical=json.loads((repo/'results/seven-families-v1.json').read_text())
 for n in ['speechocean','korean','aesop']:
  c=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
  mask=~c['train'] if dev else np.ones(len(c['rows']),bool)
  y=c['targets'][mask]
  sp=np.array([r['speaker_id'] for r in c['rows']])[mask]
  ids,ix=np.unique(sp,return_inverse=True);ix=ix.ravel()
  log(f'{n} {len(ids)} test speakers, {len(y)} rows')
  pp=np.full((3,6,len(y)),np.nan)
  if dev:
   for j,construct in enumerate(CONSTRUCTS):
    a=np.load('heads/'+n+'-'+str(min(j,1))+'.npz')
    x=np.hstack([c['features'][b][mask] for b in a['blocks']])
    pp[j,0]=(((x-a['mean'])/a['scale']*a['gain'])@a['coef']+a['intercept'])[:,max(j-1,0)]
    for l,m in enumerate(rules[1:],1):
     p=repo/'models/layer-options-v1/old'/m/n/construct
     meta=json.loads(p.with_suffix('.json').read_text());assert meta['blocks']==list(a['blocks'])
     b=np.load(p.with_suffix('.npz'))
     pp[j,l]=(((x-b['scaler_mean'])/b['scaler_scale']*b['block_gain'])@b['coef']+b['intercept'])[:,j]
    prior=next(v for v in historical if v['family']==v['evaluation_corpus']==n and v['construct']==construct)
    vals=score(y[:,j],pp[j,1])
    log(f"{n} {construct} 1G-S vs archive MAE difference {vals['mae']-prior['mae']:.7f}")
  else:
   f=split(c,mask)
   for k in range(5):
    tr=f!=k;va=f==k
    foldreport.append(dict(corpus=n,fold=k+1,train_rows=tr.sum(),test_rows=va.sum(),train_speakers=len(set(sp[tr])),test_speakers=len(set(sp[va])),speaker_overlap=len(set(sp[va])&set(sp[tr]))))
    for _,js,_ in groups[:2]:
     a=np.load(out/f'{n}-{k}-{js[0]}.npz')
     assert str(a['code'])==digest(Path(__file__).with_name('nested.py')) and np.array_equal(a['outer'],f) and np.array_equal(a['inner'],split(c,tr))
     for i,j in enumerate(js):
      pp[j][:,va]=a['pred'][i]
      for m,(ratio,b) in zip(rules,a['choices'][i]):
       tuning.append(dict(corpus=n,construct=CONSTRUCTS[j],fold=k+1,rule=m,alpha=b,ratio=ratio))
  assert np.isfinite(pp).all()
  rng=np.random.default_rng(42)
  counts=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=5000)
  den=counts@np.bincount(ix)
  for j,construct in enumerate(CONSTRUCTS):
   for l,rule in enumerate(rules):
    vals=score(y[:,j],pp[j,l])
    table.append(dict(corpus=n,construct=construct,rule=rule,speakers=len(ids),rows=len(y),**vals))
    if l and not dev:
     d=(y[:,j]-pp[j,0])**2-(y[:,j]-pp[j,l])**2
     low,high=np.quantile((counts@np.bincount(ix,weights=d))/den,[.025,.975])
     changes.append(dict(corpus=n,construct=construct,comparison=rule,mse_delta=d.mean(),low=low,high=high))
 write('historical-dev.csv' if dev else 'nested-test.csv',table)
 if not dev:
  write('choices.csv',tuning);write('folds.csv',foldreport);write('differences.csv',changes)
if __name__=='__main__':main('--dev' in sys.argv)

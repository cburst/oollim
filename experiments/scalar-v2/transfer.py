from source_report import *
cs={n:load_corpus(root/'ablation-mac-v1'/n/'manifest.json') for n in ('speechocean','korean','aesop')}
rows=[]
for source,training in cs.items():
 for n,c in cs.items():
  if n==source:continue
  assert not {r['audio_sha256'] for r in training['rows']} & {r['audio_sha256'] for r in c['rows']}
  log(f'{source} to {n} frozen predictions on target development speakers')
  mask=~c['train'];y=c['targets'][mask]
  for j,construct in enumerate(CONSTRUCTS):
   with np.load('heads/'+source+'-'+str(min(j,1))+'.npz') as a:
    x=np.hstack([c['features'][b][mask] for b in a['blocks']])
    predictions=[(((x-a['mean'])/a['scale']*a['gain'])@a['coef']+a['intercept'])[:,max(j-1,0)]]
    for l,m in enumerate(rules[1:],1):
     p=repo/'models/layer-options-v1/old'/m/source/construct
     assert json.loads(p.with_suffix('.json').read_text())['blocks']==list(a['blocks'])
     with np.load(p.with_suffix('.npz')) as b:
      predictions.append((((x-b['scaler_mean'])/b['scaler_scale']*b['block_gain'])@b['coef']+b['intercept'])[:,j])
   for method,pred in zip(rules,predictions):
    vals=score(y[:,j],pred)
    rows.append(dict(source=source,target=n,construct=construct,rule=method,rows=len(pred),**vals))
assert len(rows)==108
write('transfer.csv',rows)

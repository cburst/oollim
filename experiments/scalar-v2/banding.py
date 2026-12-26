"""Matched MSE ablation. Only the relative penalties vary."""
from nested import *
from source_report import score,write
rows=[];detail=[]
for n in ['aesop','speechocean','korean']:
 c=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
 y=c['targets'];outer=split(c,np.ones(len(y),bool))
 x=np.hstack([c['features'][e] for e in ['xeus','xlsr']])
 assert x.shape==(len(y),4096)
 predictions=np.zeros((len(y),2,2))
 for k in range(5):
  tr=outer!=k;va=~tr;inner=split(c,tr)
  ratios=(1,.25,4)
  options=[]
  for ratio in ratios:
   g=np.r_[np.full(2048,ratio**.25),np.full(2048,ratio**-.25)]
   cv=np.zeros((len(y),2,len(grid)))
   for f in range(5):
    log(f'{n} outer {k+1}/5 ratio {ratio} inner {f+1}/5')
    mask=inner==f
    cv[mask]=predict(x,y,tr&~mask,mask,g,grid)[:,1:]
   mse=np.mean((cv[tr]-y[tr,1:,None])**2,0)
   assert np.isfinite(mse).all()
   options.append((mse,g))
  for j in range(2):
   for b in range(2):
    loss,i,z=min((loss[j,z],i,-z) for i,(loss,g) in enumerate(options if b else options[:1]) for z in range(49))
    alpha=grid[-z]
    predictions[va,j,b]=predict(x,y,tr,va,options[i][1],np.array([alpha]))[:,j+1,0]
    detail.append(dict(corpus=n,construct=CONSTRUCTS[j+1],fold=k+1,method=['scalar','banded'][b],ratio=ratios[i],alpha=alpha,inner_mse=loss))
 for j in range(2):
  for b in range(2):
   rows.append(dict(corpus=n,construct=CONSTRUCTS[j+1],method=['scalar','banded'][b],**score(y[:,j+1],predictions[:,j,b])))
write('matched-banding.csv',rows);write('matched-choices.csv',detail)

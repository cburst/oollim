"""Run from a fresh output directory adjacent to equal/ and screen/."""
import fit
from fit import *
specs=list(csv.DictReader(open('../equal/selected.csv')))
assert [r['construct'] for r in specs]==list(CONSTRUCTS)
fit.groups[:]=[('new',[i],r['blocks'].split('+')) for i,r in enumerate(specs)]
arrays={}
for n in FAMILIES['aesopkoreanocean']:
 log('Checking '+n)
 c=load_corpus(root/'ablation-mac-v1'/n/'manifest.json')
 arrays[n]=c['manifest_sha256']
 for e in ('xlsr','xeus','phoneticxeus'):
  p=Path('../equal')/f'{n}-{e}.npz' if n!='speechocean' else Path('../screen')/('xlsr-layers-v1/extraction/speechocean-pooled.npz' if e=='xlsr' else f'all-encoder-layers-v1/{e}/pooled.npz')
  with np.load(p) as z:
   assert list(z['recording_ids'])==[r['recording_id'] for r in c['rows']]
   for k in set(b for _,_,blocks in fit.groups for b in blocks if b.startswith(e+':')):
    arrays[n+'_'+k]=z[k.split(':')[1]]
np.savez('layers.npz',**arrays)
arrays.clear()
fit.run()

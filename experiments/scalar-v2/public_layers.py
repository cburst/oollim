from progress import *
import runpy,io,hashlib,zipfile,gc
log('Loading public extraction code')
t=runpy.run_path(str(repo/'experiments/layer-transfer-v1/run.py'))
from common import *
import torch
BASE=Path(os.environ['OOLLIM_SOURCE_ROOT'])
t['xmod'].BASE=BASE
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.set_num_threads(2)
out=Path('equal')
out.mkdir(exist_ok=True)
for e in t['ENCODERS']:
 log('Loading '+e)
 cfg=t['phonetic_config']() if e=='phoneticxeus' else t['default_config'](e)
 cfg.directory=str(BASE/'resources'/('xlsr-300m' if e=='xlsr' else e))
 model=t[dict(xlsr='XlsrEncoder',xeus='XeusEncoder',phoneticxeus='PhoneticEncoder')[e]](cfg).eval().cuda()
 if e=='phoneticxeus':model.recognizer.model.cuda()
 for n in ('aesop','korean','speechocean'):
  p=out/f'{n}-{e}.npz'
  if n=='speechocean':
   p=Path('screen')/('xlsr-layers-v1/extraction/speechocean-pooled.npz' if e=='xlsr' else f'all-encoder-layers-v1/{e}/pooled.npz')
   p.parent.mkdir(exist_ok=True,parents=True)
  if p.exists():
   log(f'Cached {p}')
   continue
  c=load_corpus(root/"ablation-mac-v1"/n/"manifest.json");locs=t['xmod'].audio_rows(n,c)
  archive=zipfile.ZipFile(BASE/'resources/dropbox-download-v3/TS_PRN_en_NA_NA.zip') if n=='korean' else None
  vs=[];ids=[]
  for i,r in enumerate(c['rows']):
   if i%100==0:log(f'{n} {e} {i}/{len(c["rows"])}')
   ids.append(r['recording_id']);loc=locs[ids[-1]]
   data=archive.read(loc['member']) if archive else Path(loc['path']).read_bytes()
   assert hashlib.sha256(data).hexdigest()==r['audio_sha256']
   wave=t['read_audio'](io.BytesIO(data)).cuda()
   with torch.inference_mode():v,_=t['xmod'].instrument(model,wave,LAYERS) if e=='xlsr' else t['emod'].instrument(model,wave)
   vs.append(v)
  if archive:archive.close()
  with p.with_suffix('.tmp').open('wb') as fp:np.savez(fp,recording_ids=ids,**{k:np.stack([v[k] for v in vs]) for k in v})
  p.with_suffix('.tmp').replace(p);log(f'Saved {len(ids)} to {p}')
 del model
 gc.collect();torch.cuda.empty_cache()
log('Public extraction complete')

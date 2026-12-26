"""Whole-recording evaluation. Only --send submits to the local Oollim service."""
import os,sys,time,threading,csv,json,hashlib,ast,argparse,base64,subprocess,collections,re,fcntl,math,uuid
from pathlib import Path
from urllib import request,error
os.umask(0o077)
start=time.monotonic()
row,total=0,0
provider="runner"
state="loading"
def line(status,msg):
 s=int(time.monotonic()-start)
 print(f'[{s//3600:02}:{s//60%60:02}:{s%60:02}][{row}/{total}][{provider}][{status}] {msg}',flush=True)
def log(msg,status="in progress"):
 global state
 state=msg
 line(status,msg)
def beat():
 while True:
  time.sleep(10)
  line("in progress","waiting | "+state)
threading.Thread(target=beat,daemon=True).start()

import numpy as np,imageio_ffmpeg
from scipy.stats import spearmanr
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'evaluation/layer-release'))
from paired import metrics
home=Path.home()
p=argparse.ArgumentParser()
p.add_argument('--send',action='store_true')
p.add_argument('--cpu',action='store_true')
p.add_argument('--corpus',choices=['both','stella','icnale'],default='both')
p.add_argument('--downloads',type=Path,default=home/'Downloads')
p.add_argument('--study',type=Path,default=home/'DropboxM/speech/stats/data5.csv')
p.add_argument('--plan',type=Path)
p.add_argument('--out',type=Path)
p.add_argument('--token-file',type=Path)
p.add_argument('--fresh',action='store_true',help='Start with empty scores and fresh API request IDs')
p.add_argument('--units',action='store_true',help='Fresh whole and sentence scoring with matched OpenPronounce comparisons')
p.add_argument('--op',type=Path,help='Local OpenPronounce scores for this cohort')
a=p.parse_args()
if a.units and (a.corpus=='both' or (a.send and not a.fresh)):p.error('Select one corpus and use --fresh when sending')
if a.fresh and not a.send:p.error('--fresh requires --send')
total={'both':3815,'icnale':3510,'stella':305}[a.corpus]
base=a.downloads
def sha(b):return hashlib.sha256(b).hexdigest()
hashes={f.parent.name:sha(f.read_bytes()) for f in sorted((root/'models/exhaustive').glob('*/family.json'))}
if len(hashes)!=21:sys.exit('Expected 21 trained families.')
if hashes!=json.loads((root/'service_current/profile.json').read_text()):sys.exit('Wrong release manifest')
version=sha(('0.6.0-'+json.dumps(hashes,sort_keys=True)).encode())
out=a.out or base/'master'/'oollim-0.6.0'/version[:16]
out.mkdir(mode=0o700,parents=True,exist_ok=True)
lock=open(out/'run.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
dims=['accuracy','fluency','prosody']
def save(path,value):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(value,allow_nan=False));t.replace(path)
def table(path,rows):
 t=path.with_suffix('.tmp')
 with t.open('w',newline='') as f:
  if rows:
   w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 t.replace(path)
def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def stella():
 rows=[r for r in read(base/'stella305.csv') if r['URL'].strip()]
 ref=ast.literal_eval(next(l.split('=',1)[1] for l in (root/'handoff/layer-family-comparison-v1/evaluate_stella_layers.py').read_text().splitlines() if l.startswith('STELLA=')))
 files=[f for f in (base/'stella').rglob('*') if f.is_file() and not f.name.startswith('.')]
 seen=set()
 for i,r in enumerate(rows,1):
  ident=re.search(r'(?:/d/|[?&]id=)([\w-]+)',r['URL'])[1]
  f,=[f for f in files if ident in f.name]
  if f in seen:raise ValueError('Duplicate Stella file assignment')
  seen.add(f)
  human=[[float(r[f'h{j}-{d.title()}Score']) for j in range(1,4)] for d in dims]
  yield f,ref,dict(row=i,id=sha(ident.encode()),protocol='original',exclude=False),human
tasks_by_row={}
def icnale():
 rows=read(a.study)
 if a.plan:plan=a.plan
 else:plan,=[f for f in (base/'master/speechace_exchange').glob('96248846b78e*.json') if len(f.stem)==64]
 data=plan.read_bytes();doc=json.loads(data)
 if not (sha(data)==plan.stem and plan.stem.startswith('96248846b78e') or not a.send and doc.get('plan','').startswith('96248846b78e')):raise ValueError('Unexpected recovery plan')
 gs=collections.defaultdict(list)
 if len(rows)!=3510 or len(doc['items'])!=15890:raise ValueError('Unexpected cohort size')
 for t in doc['items']:
  i=t['row']
  if not 1<=i<=3510 or rows[i-1]['stats_learner_id']!=t['id']:raise ValueError('Assignment mismatch')
  gs[i].append(t)
 def reference(i):
  r=rows[i-1];name=r['stats_learner_id'];both=r['transcripts'].strip()
  k=next(j for j in range(len(both)//2,max(0,len(both)//2-12),-1) if both[:j]==both[-j:] and not both[j:-j].strip())
  path=base/'matched'/name/(name+'.txt')
  text=path.read_text(encoding='utf-8-sig').strip() if path.exists() else both[:k]
  if text.split()!=both[:k].split():raise ValueError(f'Text changed at {i}')
  return text
 for i,r in enumerate(rows,1):
  tasks=sorted(gs[i],key=lambda t:t['j']);q=tasks[0];ident=q['id'];protocol=q['protocol']
  tasks_by_row[i]=tasks
  source=i;whisper=protocol.endswith('whisper-only') or str(q.get('reference_source')).lower()=='whisper'
  if whisper:
   if tasks[0]['a'] or any(v['b']!=w['a'] for v,w in zip(tasks,tasks[1:])):raise ValueError('Partial Whisper passage')
   text=' '.join(t['text'] for t in tasks);source=0
  else:
   if q.get('reference_id') and q['reference_id']!=ident:
    source=q['reference_row']
    if not 1<=source<=3510 or rows[source-1]['stats_learner_id']!=q['reference_id']:raise ValueError('Bad alternate')
   text=reference(source)
  level=r['stats_cefr_level']
  yield base/'matched'/ident/(ident+'.wav'),text,dict(row=i,id=ident,protocol=protocol,reference_row=source,exclude=bool(q.get('exclude_proficiency')),level=level,whisper_end=tasks[-1]['b'] if whisper else 0),['A20','B11','B12','B20'].index(level)
def audio(path,meta):
 if 'level' not in meta:return path.read_bytes()
 def ff(*args):return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-hide_banner','-i',str(path),*args],capture_output=True,check=True,timeout=100)
 m=re.search(rb'mean_volume: ([-\d.]+) dB',ff('-af','volumedetect','-f','null','-').stderr)
 gain=max(0,-20-float(m[1])) if m else 0
 pcm=ff('-af',f'volume={gain}dB,afftdn','-ac','1','-ar','16000','-f','s16le','-').stdout
 if meta['whisper_end'] and meta['whisper_end']*2!=len(pcm):raise ValueError('Whisper duration mismatch')
 import wave,io
 b=io.BytesIO()
 with wave.open(b,'wb') as w:w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(pcm)
 return b.getvalue()
url='http://'+os.environ.get('OOLLIM_RESEARCH_HOST','127.0.0.1')+':'+('8782' if a.cpu else '8792')
client=request.build_opener(request.ProxyHandler({}))
def api(route,body=None,key=''):
 req=request.Request(url+route,body,headers={'Content-Type':'application/json','Authorization':'Bearer '+token,'Idempotency-Key':key})
 with client.open(req,timeout=90) as r:return json.load(r)
def evaluate(blob,text,key,attemptfile):
 body=json.dumps(dict(family='all',reference_text=text,audio=dict(content_base64=base64.b64encode(blob).decode()))).encode()
 digest=sha(text.strip().encode()+b'\0'+blob)
 for n in range(4):
  try:
   if not attemptfile.exists():save(attemptfile,dict(nonce=uuid.uuid4().hex))
   nonce=json.loads(attemptfile.read_text())['nonce']
   v=api('/v2/utterance-evaluations',body,key+nonce)
   end=time.monotonic()+3700
   while v['state'] in ('queued','running'):
    if time.monotonic()>end:raise TimeoutError()
    time.sleep(2);v=api('/v2/utterance-evaluations/'+v['evaluation_id'])
   if v['state']!='completed':
    attemptfile.unlink(missing_ok=True)
    raise ValueError(v.get('error',{}).get('code','failed'))
   r=v['result']
   if v['input_sha256']!=digest or r['family_hashes']!=hashes or r['family']!='all':raise SystemExit('Input or model mismatch. Stopped.')
   return dict(key=key,evaluation_id=v['evaluation_id'],device=r['device'],inferred=bool(r['reference_status'].get('inferred')),scores={f:[r['families'][f][d+'_raw_score'] for d in dims] for f in hashes})
  except (OSError,error.URLError) as e:
   if getattr(e,'code',0) in (401,403,422):raise SystemExit('Check API configuration')
   if n==3:raise
   log(f'{type(e).__name__} | {2**n}s','retry');time.sleep(2**n)
def export(name,passed,failed):
 table(out/(name+'-review.csv'),failed)
 results=[];summary=[]
 for m,y,z in passed:
  for f,s in z['scores'].items():results.append(dict(**m,family=f,release='0.6.0',evaluation_id=z.get('evaluation_id',''),device=z['device'],inferred=z['inferred'],**dict(zip(dims,s))))
 table(out/(name+'-scores.csv'),results)
 if len(passed)<3:return
 for j,d in enumerate(dims):
  subset=[x for x in passed if not x[0]['exclude']]
  if len(subset)<3:continue
  y=np.array([x[1] for x in subset]);pred=np.array([[x[2]['scores'][f][j] for f in hashes] for x in subset])
  if name=='stella':
   vals=metrics(y[None,:,j,:],pred[None])[0]
   for f,(rho,qwk,mae) in zip(['human',*hashes],vals):
    summary.append(dict(construct=d,family=f,n=len(y),rho=rho,qwk=qwk,mae=mae))
  else:
   for f,v in zip(hashes,pred.T):summary.append(dict(construct=d,family=f,n=len(y),rho=spearmanr(y,v).statistic))
 table(out/(name+'-summary.csv'),summary)
def main():
 global token,row,total,provider
 log(f'{a.corpus} | 21 profiles | '+('fresh' if a.fresh else 'resume' if a.send else 'offline audit'),'started')
 if a.send:
  path=a.token_file or next((f for f in [base/'client-token',base/'client-token.txt'] if f.is_file()),None)
  if not path:sys.exit('Supply --token-file with the local Oollim token path')
  token=path.read_text().strip()
  health=api('/v2/health')
  if health.get('release')!='0.6.0' or health.get('family_hashes')!=hashes or health.get('device')!=('cpu' if a.cpu else 'cuda:0'):sys.exit('Expected 21 matching model hashes and selected device. No audio sent.')
  log('0.6.0 | 21 model hashes verified')
 bad=0
 for name,fn,total in [('stella',stella,305),('icnale',icnale,3510)]:
  if a.corpus not in ('both',name):continue
  row=0;provider='runner';log(name+' matching')
  rows=list(fn())
  if len(rows)!=total:sys.exit('Wrong cohort size')
  if a.units:
   import units
   return units.run(sys.modules[__name__],name,rows)
  if a.fresh:
   previous=out/'previous'/uuid.uuid4().hex
   paths=[out/name,*(out.glob(name+'-*.csv'))]
   if name=='stella':paths.extend(out.glob('Stella305-*.html'));paths.extend(out.glob('Stella305-*.csv'))
   for old in paths:
    if old.exists():
     previous.mkdir(parents=True,exist_ok=True)
     old.rename(previous/old.name)
   save(out/(name+'-fresh.json'),dict(release='0.6.0',models=hashes,started=time.time()))
  if a.send:save(out/'models.json',hashes)
  folder=out/name;folder.mkdir(exist_ok=True)
  provider='oollim 0.6.0 WSL '+('CPU' if a.cpu else 'CUDA') if a.send else 'audit'
  passed=[];failed=[]
  try:
   for i,(path,text,m,y) in enumerate(rows,1):
    row=i
    if not a.send and (i%100==0 or i==1):log('checking inputs')
    try:
     if not path.is_file() or not text.strip() or not np.isfinite(y).all():raise ValueError('Input incomplete')
     if not a.send:continue
     key=sha((version+('cpu' if a.cpu else 'cuda')+name+str(i)+sha(path.read_bytes())+sha(text.encode())+'whole-v1').encode())
     target=folder/(key+'.json')
     if target.exists():
      z=json.loads(target.read_text());status='cached'
     else:
      log('whole','started')
      z=evaluate(audio(path,m),text,key,folder/(key+'.attempt'));status='finished'
     if z['device']!=('cpu' if a.cpu else 'cuda:0') or z['key']!=key or set(z['scores'])!=set(hashes) or any(len(v)!=3 or not np.isfinite(v).all() for v in z['scores'].values()):raise ValueError('Invalid scores')
     if status=='finished':save(target,z)
     passed.append((m,y,z));log('verified' if status=='finished' else 'previously verified',status)
    except Exception as e:
     reason=str(e) if type(e) is ValueError and re.fullmatch('[a-z_]{1,60}',str(e)) else type(e).__name__
     failed.append(dict(row=i,reason=reason));log(reason,'review')
     table(out/(name+'-review.csv' if a.send else name+'-audit.csv'),failed)
  finally:
   provider='runner'
   if a.send:export(name,passed,failed)
  bad+=len(failed)
  log(f'{len(passed)} verified | {len(failed)} review','finished')
 log(str(out),'finished')
 if bad:sys.exit(2)
if __name__=='__main__':main()

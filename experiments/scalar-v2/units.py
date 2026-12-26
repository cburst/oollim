"""Fresh whole and sentence evaluation. No speech data in the release."""
import csv,io,json,subprocess,uuid,wave
from collections import defaultdict
from scipy.stats import spearmanr
import numpy as np

def wav(pcm):
 b=io.BytesIO()
 with wave.open(b,'wb') as w:
  w.setparams((1,2,16000,0,'NONE','NONE'));w.writeframes(pcm)
 return b.getvalue()

def stella_clips(r,rows):
 root=r.base/'master/speech_evaluation_master'
 expected={}
 for t in json.loads((root/'study-sentences.json').read_text(encoding='utf-8-sig')):
  if t['vendor']=='tencent':continue
  k=t['recording'],t['sentence'];v=t['sha256'],t['reference']
  if expected.setdefault(k,v)!=v:raise ValueError('Conflicting Stella manifests')
 clips={}
 for i,(_,text,m,_) in enumerate(rows,1):
  d=root/'segments'/m['id'];special=i in (33,85,108,117)
  refs=[x.rstrip('.')+'.' for x in text.split('. ')]
  if len(refs)!=4:raise ValueError('Unexpected Stella passage')
  for j,ref in enumerate(refs,1):
   if special and j==1:continue
   h,refhash=expected[i,j]
   if r.sha(ref.encode())!=refhash:raise ValueError(f'Reference mismatch {i}/s{j}')
   for folder in ([d/'matched-305-v1'] if special else [d,d/'recovery-v1']):
    p=folder/f'sentence{j}.wav'
    if not p.is_file():continue
    blob=p.read_bytes()
    if r.sha(blob)!=h:
     pcm=subprocess.check_output([r.imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-xerror','-i',str(p),'-map','0:a:0','-ar','16000','-ac','1','-f','s16le','pipe:1'],timeout=90)
     blob=wav(pcm)
    if r.sha(blob)==h:break
   else:raise ValueError(f'No verified Stella clip {i}/s{j}')
   clips[i,j]=(ref,blob)
  if i%50==0 or i==305:r.log(f'{len(clips)}/1216 verified clips')
 if len(clips)!=1216:raise ValueError('Wrong Stella clip count')
 return clips

def units(r,name,i,path,text,m,clips):
 data=r.audio(path,m)
 if name=='stella':
  partial=i in (33,85,108,117)
  return [('whole',text,data)]+[(f's{j}',*clips[i,j]) for j in range(2 if partial else 1,5)],partial
 with wave.open(io.BytesIO(data)) as w:pcm=w.readframes(w.getnframes())
 tasks=r.tasks_by_row[i];last=0;seen=set();partial=False
 jobs=[('whole',text,data)]
 for t in tasks:
  a,b,j=t['a'],t['b'],t['j']
  if not last<=a<b<=len(pcm)//2 or j in seen:raise ValueError('Invalid boundaries')
  partial|=last!=a;last=b;seen.add(j)
  buf=pcm[2*a:2*b];blob=wav(buf);ref=t['text'];v=t['meta']
  if (r.sha(ref.encode()+b'\0'+buf),r.sha(ref.encode()),r.sha(blob))!=(v['digest'],v['reference_sha256'],v['audio_sha256']):raise ValueError('Frozen clip mismatch')
  jobs.append((f's{j}',ref,blob))
 return jobs,partial or last*2!=len(pcm)

def op_scores(r,name):
 path=r.a.op or r.base/'master/icnale_evaluation/lexical-v1/96248846b78e/pair-check/scores.csv'
 data={}
 with path.open(encoding='utf-8-sig') as f:
  for t in csv.DictReader(f):
   if name=='icnale' and (t['provider']!='openpronounce' or t['status'] not in ('cached','saved')):continue
   k=int(t['row']),t['unit']
   if k in data:raise ValueError('Duplicate OpenPronounce result')
   vals=np.array([float(t[d]) for d in r.dims])
   if np.isfinite(vals).all():data[k]=(t.get('recording'),t.get('source_digest'),vals)
 if name=='stella' and len(data)!=1521:raise ValueError('Incomplete Stella OpenPronounce archive')
 return data

def summarize(r,name,groups):
 rows=[]
 for (unit,system),samples in groups.items():
  keep=[x for x in samples if not x[0]['exclude']]
  if len(keep)<3:continue
  y=np.array([x[1] for x in keep]);x=np.array([x[2] for x in keep])
  keys=['openpronounce'] if system=='OpenPronounce' else list(r.hashes)
  for j,d in enumerate(r.dims):
   if name=='stella':
    vals=r.metrics(y[None,:,j,:],x[None,:,:,j])[0]
    for f,(rho,qwk,mae) in zip(['human',*keys],vals):
     if f=='human' and (unit,system)!=('whole','Oollim'):continue
     rows.append(dict(construct=d,system=system,unit=unit,family=f,n=len(keep),rho=rho,qwk=qwk,mae=mae))
   else:
    for f,p in zip(keys,x[:,:,j].T):
     rows.append(dict(construct=d,system=system,unit=unit,family=f,n=len(keep),rho=spearmanr(y,p).statistic))
 r.table(r.out/(name+'-summary.csv'),rows)

def run(r,name,rows):
 out=r.out;expected=1521 if name=='stella' else 19400
 clips=stella_clips(r,rows) if name=='stella' else None
 op=op_scores(r,name);r.log(f'{len(op)} archived OpenPronounce units')
 if name=='stella':
  req=set(clips)
  if set(op)!=({(i,'whole') for i in range(1,306)}|{(i,f's{j}') for i,j in req}):raise ValueError('OpenPronounce clip identifiers differ')
 session=uuid.uuid4().hex
 folder=out/name
 if r.a.send:
  for p in [folder,*out.glob(name+'-*.csv'),*out.glob('Stella305-*.*')]:
   if p.exists():
    backup=out/'previous'/session;backup.mkdir(parents=True,exist_ok=True);p.rename(backup/p.name)
  folder.mkdir();r.save(out/'models.json',r.hashes)
  r.save(out/(name+'-fresh.json'),dict(release='0.6.0',models=r.hashes,session=session,units=expected))
 groups=defaultdict(list);review=[];verified=0;checked=0
 def issue(i,u,msg):
  review.append(dict(row=i,unit=u,reason=msg));r.log(f'{u} | {msg}','review')
 def emit(m,y,u,system,arr,count,needed,partial):
  groups[u,system].append((m,y,arr,count,needed,partial))
 try:
  for i,(path,text,m,y) in enumerate(rows,1):
   r.row=i;r.provider='runner'
   try:
    jobs,partial=units(r,name,i,path,text,m,clips)
    if not jobs[0][2] or not text.strip() or not np.isfinite(y).all():raise ValueError('missing target')
   except Exception as exc:
    issue(i,'inputs',type(exc).__name__+' '+str(exc)[:80] if type(exc)==ValueError else type(exc).__name__)
    if i==1:raise
    continue
   checked+=len(jobs)
   if not r.a.send:
    for u,t,b in jobs:
     old=op.get((i,u))
     if not old or (name=='icnale' and (old[0]!=m['id'] or old[1]!=r.sha(t.encode()+b'\0'+b))):issue(i,u,'OpenPronounce missing or input mismatch')
    if i%50==0 or i==r.total:r.log(f'{checked}/{expected} inputs verified')
    continue
   r.provider='oollim 0.6.0 WSL '+('CPU' if r.a.cpu else 'CUDA')
   buffers=defaultdict(list);n=len(jobs)-1
   for unit,ref,blob in jobs:
    digest=r.sha(ref.encode()+b'\0'+blob)
    match=op.get((i,unit));other=None
    if match and (name=='stella' or (match[0]==m['id'] and match[1]==digest)):other=match[2][None,:]
    else:issue(i,unit,'OpenPronounce missing or input mismatch')
    results={}
    if other is not None:results['OpenPronounce']=other
    key=r.sha(f'{session}/{i}/{unit}/{digest}'.encode())
    r.log(unit,'started')
    try:
     z=r.evaluate(blob,ref,key,folder/(key+'.attempt'))
     if z['device']!=('cpu' if r.a.cpu else 'cuda:0') or set(z['scores'])!=set(r.hashes):raise SystemExit('Device or models changed')
     scores=np.array([z['scores'][f] for f in r.hashes],dtype=float)
     if scores.shape!=(21,3) or not np.isfinite(scores).all():raise ValueError('Invalid scores')
     r.save(folder/f'{i:04}-{unit}.json',dict(z,row=i,unit=unit,source_digest=digest,session=session,partial=partial,protocol=m['protocol']))
     results['Oollim']=scores
     if other is not None:results['50/50']=.5*(scores+other)
     verified+=1;r.log(unit+' | verified','finished')
    except (ValueError,OSError,KeyError,TypeError) as exc:
     issue(i,unit,str(exc)[:60] if type(exc)==ValueError else type(exc).__name__)
    for system,arr in results.items():
     if unit=='whole':emit(m,y,'whole',system,arr,1,1,False)
     else:buffers[system].append(arr)
   for system,vals in buffers.items():
    emit(m,y,'sentences',system,np.mean(vals,axis=0),len(vals),n,partial)
 finally:
  r.provider='runner'
  r.table(out/(name+('-review.csv' if r.a.send else '-audit.csv')),review)
  if r.a.send:
   r.log('Writing recording scores and summaries')
   def records():
    for (unit,system),samples in groups.items():
     for m,y,arr,count,needed,partial in samples:
      for f,v in zip(['openpronounce'] if system=='OpenPronounce' else r.hashes,arr):
       yield dict(**m,unit=unit,system=system,family=f,used=count,assigned=needed,partial=partial,release='0.6.0' if system!='OpenPronounce' else 'archived',**dict(zip(r.dims,v)))
   final=out/(name+'-scores.csv');tmp=final.with_suffix('.tmp')
   with tmp.open('w',newline='') as stream:
    for idx,record in enumerate(records()):
     if idx==0:
      writer=csv.DictWriter(stream,fieldnames=list(record));writer.writeheader()
     writer.writerow(record)
   tmp.replace(final)
   summarize(r,name,groups)
  r.log(f'{verified if r.a.send else checked}/{expected} verified | {len(review)} review | {out}','finished')
 if review or checked!=expected or (r.a.send and verified!=expected):raise SystemExit(2)

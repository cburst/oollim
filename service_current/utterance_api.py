"""Authenticated Tailnet-only async service. Run behind the website's server-side adapter."""
import argparse
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

from oollim_app.common import atomic_json
from .utterance_scoring import DEFAULT, FAMILIES, family_hashes, DEVICE, PROFILE, CONTRACT, load_heads, model_metadata
MAX_AUDIO = 400*1024*1024
MAX_BODY = ((MAX_AUDIO+2)//3)*4 + 100000
TERMINAL = {'completed','partial','failed','cancelled'}

class ApiError(Exception):
    def __init__(self,status,code,message):self.status,self.code,self.message=status,code,message

class Jobs:
    def __init__(self,root,runner=None,ttl=86400,capacity=4):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lock=threading.RLock();self.resource_guard=threading.Lock();self.pool=ThreadPoolExecutor(max_workers=1)
        self.runner=runner or self.run_model;self.ttl=ttl;self.capacity=capacity;self.active=set();self.keys={}
        for f in self.root.iterdir():
            if not f.is_dir():continue
            if not (f/'status.json').exists():shutil.rmtree(f);continue
            v=json.loads((f/'status.json').read_text())
            if v['state'] not in TERMINAL:
                self.clean(f);v.update(state='failed',error={'code':'worker_restarted','message':'Interrupted by service restart; use a new idempotency key to retry.'},finished_unix=time.time())
                atomic_json(f/'status.json',v)
            self.keys[v['key_digest']]=f.name
        self.expire()
    @staticmethod
    def clean(f):
        for p in f.iterdir():
            if p.name!='status.json':
                if p.is_dir():shutil.rmtree(p)
                else:p.unlink(missing_ok=True)
    def expire(self):
        with self.lock:
            for f in self.root.iterdir():
                if not f.is_dir() or not (f/'status.json').exists():continue
                v=json.loads((f/'status.json').read_text())
                if v['state'] in TERMINAL and time.time()-v.get('finished_unix',v['created_unix'])>=self.ttl:
                    self.keys.pop(v['key_digest'],None);shutil.rmtree(f)
    def get(self,job):
        with self.lock:
            if not re.fullmatch('[0-9a-f]{32}',job):raise ApiError(404,'not_found','Evaluation not found.')
            p=self.root/job/'status.json'
            if not p.exists():raise ApiError(404,'not_found','Evaluation not found or expired.')
            return json.loads(p.read_text())
    def submit(self,audio,reference,key,family=DEFAULT):
        key_hash=hashlib.sha256(key.encode()).hexdigest()
        payload=hashlib.sha256(reference.encode()+b'\0'+audio).hexdigest()
        with self.lock:
            self.expire()
            if key_hash in self.keys:
                v=self.get(self.keys[key_hash])
                if v.get('profile')!=PROFILE or v['payload_digest']!=payload or v.get('family',DEFAULT)!=family:raise ApiError(409,'idempotency_conflict','Key was already used with different audio or reference.')
                return v,True
            if len(self.active)>=self.capacity:raise ApiError(429,'queue_full','Queue is full; retry later with the same idempotency key.')
            job=uuid.uuid4().hex;f=self.root/job;f.mkdir(mode=0o700)
            try:
                (f/'upload').write_bytes(audio);(f/'reference.txt').write_text(reference)
                v=dict(schema_version=CONTRACT,evaluation_id=job,state='queued',profile=PROFILE,family=family,
                       created_unix=time.time(),key_digest=key_hash,payload_digest=payload)
                atomic_json(f/'status.json',v)
            except Exception:
                shutil.rmtree(f);raise
            self.keys[key_hash]=job;self.active.add(job);self.pool.submit(self.execute,job)
            return v,False
    def run_cpu(self,f):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        process=subprocess.Popen([sys.executable,'-m','service_current.utterance_worker',str(f),'--threads','4'],
                       cwd=Path(__file__).resolve().parents[1],env=env,start_new_session=True,
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            code=process.wait(timeout=3600)
            if code:raise RuntimeError('Worker exited unsuccessfully')
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait();raise
        return json.loads((f/'result.json').read_text())
    def run_model(self,f):
        if DEVICE=="cpu":return self.run_cpu(f)
        proc=getattr(self,'worker',None)
        if proc is None or proc.poll() is not None:
            proc=self.worker=subprocess.Popen([sys.executable,'-B','-m','service_current.gpu_worker'],
                stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        try:
            proc.stdin.write((json.dumps(str(f))+'\n').encode())
            proc.stdin.flush()
            start=time.monotonic()
            path=f/'result.json'
            while not path.exists():
                if proc.poll() is not None and not path.exists():raise RuntimeError('GPU process exited')
                if time.monotonic()-start>3600:raise subprocess.TimeoutExpired('GPU',3600)
                time.sleep(.03)
            result=json.loads(path.read_text())
            if result['state']=='failed':proc.wait(timeout=10)
            return result
        except Exception:
            if proc.poll() is None:proc.kill()
            proc.wait()
            raise
    def execute(self,job):
        f=self.root/job
        with self.lock:
            v=self.get(job)
            if v['state']=='cancelled':self.active.discard(job);return
            v['state']='running';atomic_json(f/'status.json',v)
        try:
            with self.resource_guard:
                result=self.runner(f)
            if result.get('state') not in ('completed','partial','failed'):raise ValueError('Invalid worker response')
            if result['state'] in ('completed','partial'):
                if result.get('schema_version')!=CONTRACT or result.get('profile')!=PROFILE or not isinstance(result.get('utterance'),dict):
                    raise ValueError('Invalid worker tables or provenance')
            v.update(state=result['state'],result=result)
            if result.get('error'):v['error']=result['error']
        except subprocess.TimeoutExpired:
            v.update(state='failed',error={'code':'inference_timeout','message':'Evaluation exceeded the one-hour worker limit.'})
        except Exception:
            v.update(state='failed',error={'code':'inference_failed','message':'Worker failed; no scores substituted.'})
        finally:
            with self.lock:
                try:
                    self.clean(f);v['finished_unix']=time.time();atomic_json(f/'status.json',v)
                finally:self.active.discard(job)
    def delete(self,job):
        with self.lock:
            v=self.get(job)
            if v['state']=='running':raise ApiError(409,'evaluation_running','Wait for completion before deletion.')
            f=self.root/job
            if v['state']=='queued':
                self.clean(f);v.update(state='cancelled',finished_unix=time.time());atomic_json(f/'status.json',v)
            else:
                self.keys.pop(v['key_digest'],None);shutil.rmtree(f)


def public(v):return {**{k:x for k,x in v.items() if k not in ('key_digest','payload_digest')},'input_sha256':v['payload_digest']}

class Server(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,jobs,token):
        self.jobs,self.token=jobs,token;self.uploads=jobs.resource_guard
        super().__init__(address,Handler)

class Handler(BaseHTTPRequestHandler):
    server_version='oollim/1'
    def log_message(self,*args):pass
    def setup(self):super().setup();self.connection.settimeout(120)
    def respond(self,code,value,kind='application/json'):
        data=json.dumps(value,allow_nan=False,ensure_ascii=False).encode() if kind=='application/json' else value
        self.send_response(code);self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        if code in (429,503):self.send_header('Retry-After','30')
        self.end_headers();self.wfile.write(data)
    def auth(self):
        supplied=self.headers.get('Authorization','')
        if not hmac.compare_digest(supplied,'Bearer '+self.server.token):raise ApiError(401,'unauthorized','A valid bearer token is required.')
    def do_POST(self):self.handle_request('POST')
    def do_GET(self):self.handle_request('GET')
    def do_DELETE(self):self.handle_request('DELETE')
    def handle_request(self,method):
        try:
            self.auth();self.server.jobs.expire();path=self.path.split('?')[0]
            if method=='GET' and path=='/v2/health':
                return self.respond(200,dict(schema_version=CONTRACT,status='ready',release='0.6.0',device=DEVICE,profile=PROFILE,queue_depth=len(self.server.jobs.active),max_audio_bytes=MAX_AUDIO,max_duration_seconds=120,models=model_metadata(),family_hashes=family_hashes(),default_family=DEFAULT,bundle_verified=True))
            if method=='POST' and path=='/v2/utterance-evaluations':return self.submit()
            m=re.fullmatch(r'/v2/utterance-evaluations/([0-9a-f]{32})(?:/(scores)\.csv)?',path)
            if not m:raise ApiError(404,'not_found','Route not found.')
            job,table=m.groups()
            if method=='DELETE' and not table:
                self.server.jobs.delete(job);return self.respond(200,{'evaluation_id':job,'deleted_or_cancelled':True})
            if method!='GET':raise ApiError(405,'method_not_allowed','Method not supported.')
            v=self.server.jobs.get(job)
            if not table:return self.respond(200,public(v))
            if v['state'] not in ('completed','partial'):raise ApiError(409,'not_ready','Tables are not available for this evaluation state.')
            rows=[v['result']['utterance']];buf=io.StringIO()
            fields=list(dict.fromkeys(k for row in rows for k in row))
            writer=csv.DictWriter(buf,fields);writer.writeheader()
            for row in rows:
                safe={}
                for k,x in row.items():
                    if isinstance(x,(dict,list)):x=json.dumps(x)
                    # Protect spreadsheet consumers from reference-text formula injection.
                    if isinstance(x,str) and x.lstrip().startswith(('=','+','-','@')):x="'"+x
                    safe[k]=x
                writer.writerow(safe)
            return self.respond(200,buf.getvalue().encode(),'text/csv')
        except ApiError as e:self.respond(e.status,{'error':{'code':e.code,'message':e.message}})
        except (BrokenPipeError,ConnectionResetError,TimeoutError):return
        except Exception:self.respond(500,{'error':{'code':'internal_error','message':'Service could not complete the request.'}})
    def submit(self):
        if self.headers.get_content_type()!='application/json':raise ApiError(415,'content_type','Use application/json.')
        key=self.headers.get('Idempotency-Key','')
        if not re.fullmatch(r'[A-Za-z0-9_.:-]{8,128}',key):raise ApiError(400,'idempotency_key','Supply an 8–128 character Idempotency-Key.')
        if self.headers.get('Transfer-Encoding'):raise ApiError(400,'content_length','Chunked uploads are not supported.')
        try:length=int(self.headers.get('Content-Length','0'))
        except ValueError:raise ApiError(400,'content_length','Supply a valid Content-Length.')
        if not 0<length<=MAX_BODY:raise ApiError(413,'upload_limit','Request is empty or exceeds the 400 MiB audio allowance.')
        if not self.server.uploads.acquire(blocking=False):raise ApiError(429,'upload_busy','The service is receiving audio or evaluating a recording; poll existing jobs or retry later.')
        try:
            deadline=time.monotonic()+180
            raw=bytearray()
            while len(raw)<length:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise ApiError(408,'upload_timeout','Upload exceeded three minutes.')
                self.connection.settimeout(min(30,remaining))
                chunk=self.rfile.read1(min(1024*1024,length-len(raw)))
                if not chunk:break
                raw.extend(chunk)
            if len(raw)!=length:raise ApiError(400,'incomplete_upload','Upload was incomplete.')
            try:data=json.loads(raw)
            except (ValueError,UnicodeError):raise ApiError(400,'invalid_json','Malformed JSON.')
            del raw
            if not isinstance(data,dict) or set(data)-{'reference_text','audio','sample_language','profile','family'}:raise ApiError(400,'invalid_request','Unknown request fields.')
            if data.get('sample_language','en-US')!='en-US' or data.get('profile',PROFILE) not in (PROFILE,'current-leaders-v1'):raise ApiError(422,'unsupported_configuration','Use en-US and the profile from /v2/health.')
            family=data.get('family',DEFAULT)
            if isinstance(family,str) and 'raw-'+family in FAMILIES:family='raw-'+family
            if family not in (*FAMILIES,'all'):raise ApiError(422,'unknown_family','See family_hashes in /v2/health.')
            reference=data.get('reference_text');audio=data.get('audio')
            if not isinstance(reference,str) or not reference.strip() or len(reference)>20000:raise ApiError(422,'reference_text','Supply 1–20000 reference-text characters.')
            if not isinstance(audio,dict) or set(audio)-{'content_base64','name'}:raise ApiError(422,'audio','Supply audio.content_base64; audio.name is optional and not retained.')
            try:blob=base64.b64decode(audio['content_base64'],validate=True)
            except (KeyError,ValueError,TypeError,binascii.Error):raise ApiError(422,'audio_base64','Invalid base64 audio.')
            if not 0<len(blob)<=MAX_AUDIO:raise ApiError(413,'upload_limit','Audio is empty or exceeds 400 MiB.')
            del data,audio
            v,replay=self.server.jobs.submit(blob,reference.strip(),key,family)
            self.respond(200 if replay else 202,{**public(v),'replayed':replay,'status_url':'/v2/utterance-evaluations/'+v['evaluation_id']})
        finally:self.server.uploads.release()


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8782)
    p.add_argument('--token-file',type=Path,required=True);p.add_argument('--jobs',type=Path,required=True);a=p.parse_args()
    ip=ipaddress.ip_address(a.host)
    if not (ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):p.error('Bind only to loopback or Tailscale IPv4.')
    os.umask(0o077)
    if a.token_file.stat().st_mode & 0o077:p.error('Token file must be owner-only (chmod 600).')
    token=a.token_file.read_text().strip()
    if len(token)<24 or any(x.isspace() for x in token):p.error('Token must be a raw single-line secret of at least 24 characters.')
    # Prevent two workers sharing the same job directory after accidental duplicate starts.
    import fcntl
    a.jobs.mkdir(parents=True,exist_ok=True,mode=0o700)
    lock=(a.jobs/'.service.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    load_heads()  # Fail before listening if bundle files are missing or changed.
    from oollim_app.engine import verify_resources
    verify_resources()  # Readiness certifies the encoder resources, not just the heads.
    if DEVICE=='cuda:0':subprocess.run([sys.executable,'-c','import torch; torch.empty(1,device="cuda:0")'],check=True)
    jobs=Jobs(a.jobs)
    def janitor():
        while True:time.sleep(60);jobs.expire()
    threading.Thread(target=janitor,daemon=True).start()
    Server((a.host,a.port),jobs,token).serve_forever()
if __name__=='__main__':main()

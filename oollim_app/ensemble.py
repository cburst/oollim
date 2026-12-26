"""Score a single English recording with both systems and their fixed mean."""
import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from .scoring import FAMILIES, bundle_path

def combine(oollim, op):
    """Oollim is on its native 0–10 scale. OpenPronounce uses 0–100."""
    output = {}
    for target in ('accuracy', 'fluency', 'prosody'):
        a = oollim[target]
        b = op['prosodic' if target == 'prosody' else target]
        if not all(isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)
                   for v in (a,b)):
            raise ValueError('Invalid component for '+target)
        output[target] = {'oollim':10*a, 'openpronounce':b, 'equal_mean':(10*a+b)/2}
    return output

def open_scores(samples, text):
    import openpronounce as op
    if op.__version__ != '1.1.0':
        raise RuntimeError('Expected OpenPronounce 1.1.0')
    result = op.assess(samples,text,lang='en',acoustic=False,transcription=False,prosody=False)
    if not result.get('scores'):
        raise ValueError('OpenPronounce returned no trained scores')
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio',type=Path)
    p.add_argument('reference',type=Path,help='UTF-8 text file')
    p.add_argument('--family',choices=FAMILIES,default='aesopkoreanocean')
    p.add_argument('--selection',choices=['raw','calibrated','nested'],default='raw')
    p.add_argument('--cuda',action='store_true',help='Use CUDA for Oollim')
    p.add_argument('--strict-reference',action='store_true')
    args = p.parse_args()
    start = time.monotonic()
    done = threading.Event()
    step = '1/2 Oollim'
    def log(msg):
        print(f'[{time.monotonic()-start:.1f}s] {msg}',file=sys.stderr,flush=True)
    def tick():
        while not done.wait(10):
            log('Waiting for '+step)
    threading.Thread(target=tick,daemon=True).start()
    try:
        log(step)
        from .engine import assess
        import imageio_ffmpeg, subprocess, numpy as np
        text=args.reference.read_text(encoding='utf-8-sig').strip()
        with tempfile.TemporaryDirectory() as td:
            a=assess(args.audio,text,bundle_path(args.family,args.selection),Path(td),
                     lambda i,state,msg:log(f'Oollim stage {i} {state}'),
                     cuda_cache={} if args.cuda else None,strict_reference=args.strict_reference)
            step='2/2 OpenPronounce'
            log(step)
            data=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin',
                '-protocol_whitelist','file,pipe','-i',str(Path(td)/'decoded.wav'),
                '-ac','1','-ar','16000','-f','f32le','pipe:1'],stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,check=True,timeout=90).stdout
            op=open_scores(np.frombuffer(data,dtype='<f4').copy(),text)
            result=dict(family=args.family,selection=args.selection,unit='supplied audio',
                        openpronounce_reliable=op.get('reliable'),
                        reference_complete=a['reference_status']['complete'],
                        scores=combine(a['scores'],op['scores']))
            print(json.dumps(result,allow_nan=False),flush=True)
            log('Finished three paired scores')
    except Exception as exc:
        log(f'{step} failed ({type(exc).__name__}). No substitute scores.')
        return 1
    finally:
        done.set()
    return 0

if __name__=='__main__':
    sys.exit(main())

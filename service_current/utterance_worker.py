"""Isolated CPU process: bounded lifetime and cleanup managed by server."""
import argparse
import os
from pathlib import Path

def main():
    # Linux workers die with their supervisor, preventing orphan inference on restart.
    if __import__('sys').platform.startswith('linux'):
        import ctypes, signal
        if ctypes.CDLL(None).prctl(1, signal.SIGKILL) != 0 or os.getppid() == 1:
            raise RuntimeError('Cannot establish worker parent-death protection')
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(a.threads)
    from oollim_app.common import atomic_json, OollimError
    from .utterance_scoring import run
    try:
        result=run(a.folder,a.threads)
    except Exception as exc:
        code=exc.code.lower() if isinstance(exc,OollimError) else str(exc) if str(exc) in ('reference_vocabulary','sentence_limit') else 'inference_failed'
        result={'state':'failed','error':{'code':code,'message':'Evaluation could not finish. Check audio, reference vocabulary and duration; contact the service operator if the input is valid.'}}
    atomic_json(a.folder/'result.json',result)
if __name__=='__main__':main()

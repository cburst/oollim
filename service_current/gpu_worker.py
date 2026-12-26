import sys,os,signal,ctypes,json
from pathlib import Path
from oollim_app.common import atomic_json,OollimError
from .utterance_scoring import run
if ctypes.CDLL(None).prctl(1,signal.SIGKILL)!=0 or os.getppid()==1:sys.exit(1)
import torch
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
for line in sys.stdin:
    folder=Path(json.loads(line))
    try:
        result=run(folder,2)
    except Exception as exc:
        code=exc.code.lower() if isinstance(exc,OollimError) else 'inference_failed'
        result=dict(state='failed',error=dict(code=code,message='GPU inference failed. No scores substituted.'))
    atomic_json(folder/'result.json',result)
    if result['state']=='failed':sys.exit(1)

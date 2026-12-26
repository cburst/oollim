import time, threading
start=time.monotonic()
state='initializing'
def log(msg):
 global state
 state=msg
 print(f'[{time.monotonic()-start:.1f}s] {msg}',flush=True,file=sys.stderr)
def heartbeat():
 while True:
  time.sleep(10)
  print(f'[{time.monotonic()-start:.1f}s] Waiting | {state}',flush=True,file=sys.stderr)
threading.Thread(target=heartbeat,daemon=True).start()
from pathlib import Path
import sys
import os
repo=Path(__file__).resolve().parents[2]
root=Path(os.getenv("OOLLIM_CACHE_PARENT",repo.parent))
sys.path[:0]=[str(repo),str(repo/'speech')]

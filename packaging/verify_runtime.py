import sys,os,json,time
from pathlib import Path
import numpy as np
import argparse
from contextlib import nullcontext


def main(argv=None):
 parser=argparse.ArgumentParser(description='Public-audio runtime parity extraction; no training or private ratings.')
 parser.add_argument('--app-root',type=Path,default=Path(__file__).resolve().parents[1])
 parser.add_argument('--mode',choices=['baseline','cache','sdpa'],required=True)
 parser.add_argument('--audio',type=Path,required=True)
 parser.add_argument('--reference',type=Path,required=True)
 parser.add_argument('--output',type=Path,required=True)
 args=parser.parse_args(argv);ROOT=args.app_root.resolve();args.output.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(ROOT))
 from oollim_app.common import imports_path,RESOURCES
 imports_path()
 import torch
 from pronunciation.inference_memory import install
 from oollim_app.attention_runtime import AttentionRuntime
 from oollim_app.verification import install_encoder_cache,inference_verification
 from oollim_app.layer_features import extract_blocks
 from pronunciation.fusion import UnifiedScorer
 mode=args.mode;torch.set_num_threads(4);torch.set_num_interop_threads(4)
 if mode!='baseline':install_encoder_cache()
 cleanup=install()
 audio=args.audio;text=args.reference.read_text(encoding='utf-8-sig')
 ctx=AttentionRuntime() if mode=='sdpa' else nullcontext()
 # Always retain the original four-block parity artifact, even when no head
 # selects one of those blocks.
 needed={'xeus','xlsr','phoneticxeus','ipa'}
 heads=[]
 for bundle in sorted((ROOT/'models').rglob('family.json')):
  cfg=json.loads(bundle.read_text())
  for j,d in enumerate(('accuracy','fluency','prosody')):
   h=UnifiedScorer(bundle.parent/cfg['heads'][d])
   heads.append((str(bundle.relative_to(ROOT))+'/'+d,j,h))
   needed.update(h.blocks)
 started=time.monotonic()
 with (inference_verification() if mode!='baseline' else nullcontext()), ctx as opt:
  blocks=extract_blocks(audio,text,needed,RESOURCES)
  print(mode,'extracted',round(time.monotonic()-started,2),flush=True)
  scores={}
  for key,j,h in heads:
   x=np.concatenate([blocks[n] for n in h.blocks],axis=1)
   scores[key]=float(h.predict_features(x)[0,j])
  report={'mode':mode,'seconds':time.monotonic()-started,'scores':scores,'attention_calls':getattr(opt,'calls',0),'attention_instances':getattr(opt,'patched',0)}
 np.savez(args.output/f'{mode}.npz',**blocks)
 (args.output/f'{mode}.json').write_text(json.dumps(report,indent=2))
 cleanup.remove();print(mode,'finished',len(scores),flush=True)


if __name__=='__main__':
 main()

"""Pin public model bundle identities for the service and distribution."""
from progress import repo,log
from oollim_app.engine import load_bundle
from oollim_app.scoring import bundle_path,FAMILIES
from oollim_app.common import sha
import json
manifest=repo/'packaging/source-files.json'
files=set(json.loads(manifest.read_text()))
data={}
for mode in ('raw','calibrated','nested'):
 for family in FAMILIES:
  name=mode+'-'+family
  log(f'{len(data)+1}/21 verifying {name}')
  p=bundle_path(family,mode)
  cfg=load_bundle(p)
  if cfg['family']!=name:raise ValueError(name)
  data[name]=sha(p)
  files.update(x.relative_to(repo).as_posix() for x in [p,*[p.parent/f for f in cfg['files']]])
manifest.write_text(json.dumps(sorted(files),indent=2)+'\n')
target=repo/'service_current/profile.json'
target.write_text(json.dumps(data,indent=2)+'\n')
log(f'Pinned {len(data)} bundles at {target}')

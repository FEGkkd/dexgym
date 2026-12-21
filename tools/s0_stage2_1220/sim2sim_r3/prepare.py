# Offline one-time export of the saved action scaling specification. No model construction.
from pathlib import Path
import json,torch,hashlib
p=Path.home()/'dexgym/worktrees/cube1-gt/artifacts/cube1_gt/runs/gt16/checkpoint_53000.actor.pt'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='cad0a2c4f08903ca96338286c415de5839c72e3bdfb7e54fdf8cd03e182b9764'
m=torch.load(p,map_location='cpu',weights_only=True)['metadata']['physical_identity']['action']
Path(__file__).resolve().with_name('action.json').write_text(json.dumps(m,indent=2))
print('Saved action units only')

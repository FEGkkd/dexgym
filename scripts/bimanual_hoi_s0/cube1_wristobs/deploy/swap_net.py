"""New network in an existing bundle: swap_net.py BASE.npz ACTOR.pt OUT.npz (same clip, same reference)."""
import json, sys, hashlib, numpy as np
from pathlib import Path
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
z = np.load(sys.argv[1]); d = {k: z[k] for k in z.files if k != 'info'}; info = json.loads(str(z['info'])); actor, meta = load_v1g_actor(Path(sys.argv[2])); actor = actor.cpu(); net = list(actor.net.state_dict().items())
for k in range(len(net)//2):
    assert d[f'w{k}'].shape == tuple(net[2*k][1].shape); d[f'w{k}'], d[f'b{k}'] = net[2*k][1].numpy(), net[2*k+1][1].numpy()
d.update(norm_mean=actor.norm.mean.numpy(), norm_std=actor.norm.std().numpy()); info.update(iteration=int(meta['iteration']), actor=Path(sys.argv[2]).name, actor_sha256=hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest(), run=Path(sys.argv[2]).parent.name)
sys.path.insert(0, str(Path(__file__).resolve().parent)); from point_arrays import point_arrays; point_arrays(actor, info, d)
args = Path(str(Path(sys.argv[2]).parent)+'.args'); room = [l.split('=')[1] for l in args.read_text().split('\n') if l.startswith('DEXGYM_FINGER_ROOM=')] if args.exists() else []
if room: info['action']['finger_room'] = float(room[0])   # the run's own room for the fingers
np.savez_compressed(sys.argv[3], info=json.dumps(info), **d); print(sys.argv[3], info['iteration'])

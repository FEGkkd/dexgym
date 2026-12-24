# robot records and networks for tmp/why
import sys,json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
W='/DATA/dexgym/wristobs/'; D=W+'code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy'; sys.path.insert(0,D); import pose_core as C
A=W+'code/artifacts/cube_new1/deploy/'; RUNS=Path(W+'tmp/why/runs')
B0=C.Bundle(A+'new1_s_39000_low.npz'); P0=C.Policy(B0); oref=P0.object_ref.astype(float); wref=P0.wrist_ref.astype(float); qref=P0.q_ref.astype(float); WR=B0.d['world_from_reference'].astype(float)
def net(name): p=C.Policy(C.Bundle(A+f'new1_{name}_low.npz')); return lambda X,n=0: np.stack([p._net(n,x) for x in X])
def rec(r):
    d=RUNS/[p.name for p in RUNS.iterdir() if p.name.endswith(r)][0]; o={k:np.load(d/f'{k}.npy') for k in ('obs','action','cmd','joints','info','seen','wrist','stamps')}; n=int((o['info'][:,0]>0).sum()); o={k:v[:n] for k,v in o.items()}; o['meta']=json.loads((d/'meta.json').read_text()); o['poses']=np.load(d/'poses.npy'); return o
F='thumb index middle ring little'.split(); J=[f'{h}{f}{j}' for h in 'LR' for f in F for j in range(4)]
SUC=['163822','164134','164342','164458','164723']; NOON=['130614','130909']; X41=['160922','161133']; H1F=['163538']
def smooth(raw,al,prev=None):   # exponential filter of the actions as in decode
    out=np.zeros_like(raw); p=np.zeros(raw.shape[1]) if prev is None else prev
    for i,x in enumerate(raw): p=al*x+(1-al)*p; out[i]=p
    return out

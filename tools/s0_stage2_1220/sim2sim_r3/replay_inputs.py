"""Replay the Student from three logged observation streams. No scene or robot driver."""
from pathlib import Path
import argparse, json
import numpy as np
import torch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r3policy import Deploy

here=Path(__file__).resolve().parent

@torch.inference_mode()
def replay(name):
    assert name.isidentifier()
    data=here/name
    with np.load(data/'commands.npz',allow_pickle=False) as z:
        x=z['x']
        goal=z['goal']
    with np.load(data/'camera.npz',allow_pickle=False) as z:
        pc=z['pc']
        k=z['idx']
    assert k[0]==0 and np.all(np.diff(k)>0) and len(k)==len(pc) and k[-1]<len(x)
    assert x.shape==(len(x),667) and goal.shape==(len(x),7)
    assert pc.shape==(len(k),1024,6)
    idx=np.searchsorted(k,np.arange(len(x)),side='right')-1
    rt=Deploy(here.parent/'cloud/L4_D_s1000/L4_R3.student.pt')
    out=np.stack([rt.step(torch.from_numpy(x[i:i+1]),torch.from_numpy(goal[i:i+1]),
                          pc[j])[0].numpy().copy() for i,j in enumerate(idx)])
    # Compare only once the entire rollout has been inferred.
    with np.load(data/'commands.npz',allow_pickle=False) as z:
        label=z['action']
    assert label.shape==out.shape and np.isfinite(out).all()
    err=float(np.abs(out-label).max())
    result=dict(name=name,steps=len(x),packets=len(k),scalars=out.size,max_abs=err,
                exactly_equal=bool(np.array_equal(out,label)))
    print(json.dumps(result),flush=True)
    assert err<=1e-5

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',nargs='*',default=['load_1000'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    for name in args.name:
        replay(name)

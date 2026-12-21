"""Warm-prefix restart and shard replay diagnostic. Does not optimize or export training data."""
import argparse
import json
from pathlib import Path
import pickle
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np
import torch
from l4_common import R8, mix, plain, load_r8
from l4_train import Data
from projector import D435
from observer import policy_step
import l4_collect


def probe(n,steps,verify):
    if n<2 or steps<12 or steps>200: raise ValueError('expected >=2 worlds and 12..200 controls')
    # Heterogeneous lengths test live compaction, a reused slot and a partial final flush.
    import simcore as sc, pool, gpusim
    cpu=pool.Slot()
    pool._reset(cpu,dict(id=0,frame=0,record=True,hold=0,seed=1000,beta=1.,max_steps=64))
    g=sc.HandGeoms(cpu.env)
    teacher=sc.teacher()
    for _ in range(48):
        pool._payload(cpu,teacher,g)
        assert pool._step(cpu,None,{}) is None
    snap=sc.stash(cpu.env)
    jobs=[]
    for i,count in enumerate([16,32,48]):
        item=dict(id=231+i,frame=0,record=True,hold=0,seed=700+i,beta=[0.,.5,.25][i],
                  kind='probe',warm_k=count,max_steps=steps+i,truncate=False)
        payload=snap if i==0 else ('gpu',gpusim.from_cpu(snap))
        item['snapdata']=(payload,cpu.rows[-count:])
        if i==0:item['kick0']=[[.003,0.,0.],[0.,0.,0.]]
        jobs.append(item)
    js=mix(jobs,1000,1,stream=47)
    with TemporaryDirectory() as tmp:
        d=Path(tmp)
        (d/'jobs.json').write_text(json.dumps(plain(js)))
        (d/'jobs.pkl').write_bytes(pickle.dumps(js,protocol=5))
        argv=sys.argv
        sys.argv=['l4_collect.py',str(d/'jobs.pkl'),str(R8),str(d/'shard'),str(n),'405']
        t0=time.monotonic()
        try: l4_collect.main()
        finally: sys.argv=argv
        wall=time.monotonic()-t0
        info=json.loads((d/'shard.g00.results.json').read_text())
        cases={v['id']:v for v in info['results']}
        assert len(cases)==len(js)
        for j in js:
            r=cases[j['id']]
            assert r['sim']=='gpu' and r['end_frame']>0 and r['steps']==j['max_steps'] and r['reason']=='cap',r
            assert np.isfinite([r['rot_rms'],r['pos_rms']]).all() and 0<r['l4_min_valid']<=1024,r
            if j['beta']==0:assert r['teacher_frac']==0
        assert info['frames']==info['stored']-96==sum(j['max_steps'] for j in js)
        stats=dict(warm_prefixes=[16,32,48],worlds=n,segments=len(js),live_steps=info['frames'],min_end_ref=min(c['end_frame'] for c in cases.values()),
                   collector_s=info['sec'],total_s=wall,collector_fps=info['frames']/info['sec'],
                   torch_GiB=info['peak_gb'],min_cloud_points=min(c['l4_min_valid'] for c in cases.values()),
                   optimizer_steps=0,retained_samples=0)
        if verify:
            with torch.no_grad():
                model,_=load_r8('cuda')
                dataset=Data(D435().cuda().eval(),cache_mib=12)
                path=d/'shard.g00.npz'
                assert dataset.add_files([path],0)==info['stored']
                errors=[]
                with np.load(path) as shard:
                    assert np.isfinite(shard['a_t']).all() and np.isfinite(shard['a_s']).all()
                    for j in js:
                        ii=np.flatnonzero(shard['job']==j['id'])
                        nw=j['camera']['warm']
                        assert np.array_equal(shard['k'][ii],np.arange(-nw,j['max_steps']))
                        b,mask=dataset.gather([int(ii[0])],len(ii))
                        act,_=policy_step(model,b['x'],b['goal'],b['cloud'])
                        errors.append(np.abs(act[0,nw:].cpu().numpy()-shard['a_s'][ii[nw:]]))
                        assert not mask[0,:nw].any() and mask[0,nw:].all() and torch.equal(b['a_t'][0].cpu(),torch.from_numpy(shard['a_t'][ii]))
                    e=np.concatenate(errors)
                    stats.update(replay_action_max=float(e.max()),replay_action_mean=float(e.mean()))
        print(json.dumps(stats,allow_nan=False),flush=True)
        if verify and stats['replay_action_max']>.01: raise RuntimeError('GPU shard replay mismatch')
        return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--worlds',type=int,default=2)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    probe(2,24,True)

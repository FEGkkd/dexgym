"""Frozen S1-D R8 in CPU physics. See ZERO_SENSOR.md. No optimization or GPU use."""
import os, time, json, argparse
from pathlib import Path
import numpy as np
import torch
from zero_run import SHA, digest, fixed, write, weight, here, sc, load_student, jobs, pool
from observer import Slots, policy_step
from projector import D435
from timing import make_clock, DT
import hashlib

LEVELS=('L2','L3','L4_normal','L4_busy','L4_load')
BASE=here/'evals/zero_sensor'
PREV=here/'evals/zero_fixed/L1b'
class DiagnosticCamera(D435):
    def forward(self,*args,**kw):
        kw['diag']=True
        return super().forward(*args,**kw)

def observe_stats(r,counts):
    counts['nbox'].append(int(r['box'].sum()))
    counts['nextra'].append(int(r['extra'].sum()))
    counts['available'].append(int(r['available'][0]))
    counts['missing'].append(int(r['color_missing'].sum()))
    for key in ('edge','interior'):
        if 'holes' not in r: continue
        m=r['mask']&r['roi']&(r['edge'] if key=='edge' else ~r['edge'])
        counts[key+'_pixels'].append(int(m.sum()))
        counts[key+'_holes'].append(int((m&r['holes']).sum()))

def episode(st,net,camera,slot,task,name,seed,share,ref,sources):
    tic=time.monotonic()
    job=fixed(task)
    fingerprint=digest(json.dumps(job,sort_keys=True).encode())
    assert ref['job_sha']==fingerprint and ref['weight_sha']==SHA
    pool._reset(slot,job)
    friction=float(slot.env.domain.factors[0,0])*.7
    assert abs(friction-.22)<1e-6
    hg=sc.HandGeoms(slot.env)
    horizon=944-job['frame']
    lev,_,profile=name.partition('_')
    clock=make_clock(horizon,seed,profile) if profile else None
    stream=Slots(camera,st.template,lev,[seed],[clock] if clock else None)
    h=None
    fields='nbox nextra available missing edge_pixels edge_holes interior_pixels interior_holes'
    counts={k:[] for k in fields.split()}
    actions=hashlib.sha256()
    cloud_hash=hashlib.sha256()
    prev=None
    for k in range(horizon):
        start=time.process_time()
        d=pool._payload(slot,net,hg)
        with torch.inference_mode():
            x,g,o,t=[torch.from_numpy(d[key])[None] for key in ['x','geo','obj','goal']]
            if k==0:
                initial=digest(b''.join(a.numpy().tobytes() for a in [x,g,o,t]))
                assert initial==ref['initial'], 'initial state differs from L1b'
            r=stream.observe(g,o)
            pc=r['cloud']
            assert pc.shape==(1,1024,6) and bool(torch.isfinite(pc).all())
            assert bool(r['keep'].all()),('cloud underfilled',k,int(r['available'][0]))
            observe_stats(r,counts)
            if clock is not None:
                assert clock.arrival_ms[k]<=DT*k+1e-6 and not clock.overrun[k]
                if clock.repeat[k]:assert torch.equal(prev,pc),('changed repeated frame',k)
                prev=pc.clone()
            cloud_hash.update(pc.numpy().tobytes())
            if k==0:
                first_xyz=digest(pc[...,:3].contiguous().numpy().tobytes())
                if lev=='L2':
                    ideal=camera(g,o,'L1b')
                    assert torch.equal(pc[...,:3],ideal['cloud'][...,:3])
                    assert torch.equal(r['pick'],ideal['pick'])
                    assert not torch.equal(pc[...,3:],ideal['cloud'][...,3:])
            act,h=policy_step(st,x[:,None],t[:,None],pc[:,None],h)
            assert torch.isfinite(act).all()
            y=act[0,0].numpy()
            actions.update(y.tobytes())
        reason=pool._step(slot,y,{})
        if share<1: time.sleep((time.process_time()-start)*(1./share-1.))
        if (k+1)%200==0:print('progress',name,seed,k+1,flush=True)
        if reason:break
    if not reason:raise RuntimeError('unexpected horizon')
    row=pool._finish(slot,reason,[])
    n=row['steps']
    assert n==k+1 and row['teacher_frac']==0 and not row['beta']
    assert len(row['trace']['pos'])==n and row['complete']==(n==horizon and reason=='end')
    if clock is not None:
        t=np.arange(n)*DT
        row.update(start_ms=float(clock.start_ms),frames=clock.frame[:n].tolist(),repeat=clock.repeat[:n].tolist(),
            cold=clock.cold[:n].tolist(),age_depth_ms=(t-clock.depth_ms[:n]).tolist(),
            age_rgb_ms=(t-clock.rgb_ms[:n]).tolist(),arrival_ms=clock.arrival_ms[:n].tolist(),
            overrun=int(clock.overrun[:n].sum()),repeat_verified=True)
    row.update(level=name,seed=seed,horizon=horizon,profile=profile,initial=initial,job=job,
        job_sha=fingerprint,weight_sha=SHA,measured_factor_times_0p7=friction,
        first_xyz=first_xyz,cloud_sha=cloud_hash.hexdigest(),action_sha=actions.hexdigest(),
        device='CPU fp32',frozen=True,share=share,wall_s=time.monotonic()-tic,sources=sources,**counts)
    return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--levels',nargs='+',choices=LEVELS,default=LEVELS)
    p.add_argument('--seeds',nargs='+',type=int,default=[1000])
    p.add_argument('--cases',nargs='+',type=int,default=[0],choices=[0,1,2,7,8,15,16,20,21])
    p.add_argument('--share',type=float,default=.60)
    a=p.parse_args()
    assert 0<a.share<=1 and min(a.seeds)>=1000
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.getpriority(os.PRIO_PROCESS,0)==19
    assert os.sched_getscheduler(0)==os.SCHED_IDLE
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(1000);np.random.seed(1000)
    assert digest(weight.read_bytes())==SHA
    sources={k:digest((here/k).read_bytes()) for k in ['zero_sensor.py','zero_run.py','observer.py',
          'projector.py','timing.py','checks/surfaces.npz','../s0_d435_1218/d435.json',
          '../s0_fixed_1219/model.py','../s0_fixed_1219/pool.py','../s0_fixed_1219/dev_cases.json']}
    st,_=load_student(weight,device='cpu')
    st.requires_grad_(False).eval()
    net=sc.teacher()
    camera=DiagnosticCamera().eval()
    slot=pool.Slot()
    jobs0=jobs.dev_jobs()
    for i in a.cases:
        ref=json.loads((PREV/f'dev_{i:02d}.json').read_text())
        for seed in a.seeds:
            title=f'nominal_{seed-1000}' if i==0 else f'dev_{i:02d}_s{seed}'
            for name in a.levels:
                folder=BASE/name
                folder.mkdir(exist_ok=True,parents=True)
                f=folder/(title+'.json')
                if f.exists():
                    old=json.loads(f.read_text())
                    assert old['weight_sha']==SHA and old['job_sha']==ref['job_sha'] and old['seed']==seed
                    assert old['sources']==sources and old['level']==name
                    continue
                row=episode(st,net,camera,slot,jobs0[i],name,seed,a.share,ref,sources)
                write(f,row)
                print('done',name,title,row['steps'],row['reason'],row['ok'],row['final_ok'],
                      round(row['wall_s'],1),flush=True)
if __name__=='__main__':main()

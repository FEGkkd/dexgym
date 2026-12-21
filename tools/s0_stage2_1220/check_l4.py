"""No training. Check the original assets, resets, scheduling and replay on a stored trace."""
from collections import Counter
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from l4_common import HERE, S1, PROFILES, R8_SHA, GT_SHA, attach, mix, plain, clock_for, validate_files, load_r8
from l4_dagger import arguments, spec, beta_for
from l4_train import Data, self_check
from l4_cpu import StudentRunner
from observer import policy_step
from projector import D435


@torch.no_grad()
def check(device):
    import jobs, pool, model, gpusim, l4_collect
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    if device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    sc=validate_files()
    assert Path(sc.__file__).resolve().parent==S1 and Path(model.__file__).resolve().parent==S1
    assert sc.G.resolve()==(HERE.parents[1]/'worktrees/cube1-gt').resolve()
    assert np.array_equal(np.asarray(model.KEEP),sc.KEEP)
    a=arguments([])
    assert not a.execute and a.last_round==3 and [beta_for(i) for i in range(4)]==[1.,.5,.25,0.]
    spec(a)
    suite=self_check()
    st,ck=load_r8(device)
    for key,v in st.state_dict().items():
        if not torch.equal(v,ck['state'][key]): raise ValueError(f'R8 mismatch: {key}')
    js=mix(jobs.dev_jobs(),a.seed,0,stream=1)
    counts=Counter(j['camera']['profile'] for j in js)
    assert counts=={p:8 for p in PROFILES}
    assert plain(js)==plain(mix(jobs.dev_jobs(),a.seed,0,stream=1))
    for j in js: clock_for(j)
    # Validate the longest hold on every trace, without starting a rollout.
    for p in PROFILES:
        j=attach(dict(id=42,hold=60,domain=[1.4,1.,1.,1.]),p,42)
        assert len(clock_for(j))==1004 and j['domain'][0]==1.
    slot=pool.Slot()
    pool._reset(slot,js[0])
    teacher=sc.teacher()
    row=pool._payload(slot,teacher,sc.HandGeoms(slot.env))
    mu=float(slot.env.domain.factors[0,0])*.7
    assert abs(mu-.22)<1e-6 and all(not p.requires_grad for p in teacher.parameters())
    assert slot.x817.shape==(817,) and row['x'].shape==(667,) and slot.a_t.shape==(52,)
    assert np.isfinite(slot.a_t).all()
    cam=D435().to(device).eval()
    # Three cutouts from a pre-existing trajectory. NaNs in privileged columns
    # must not reach the policy. No physics step, dataset or optimizer is needed.
    n=24
    warm=[0,4,8]
    fields=('x','geo','obj','goal')
    with np.load(HERE/'checks/nominal.npz') as z:
        v={k:np.stack([z[k][start:start+n] for start in (230,450,510)]) for k in fields}
    probes=[attach(dict(id=i,max_steps=n-w,snapdata=(None,[None]*w)),p,1000+i)
            for i,(p,w) in enumerate(zip(PROFILES,warm))]
    data=Data(cam,device=device,cache_mib=3)
    with TemporaryDirectory() as folder:
        out=Path(folder)
        (out/'jobs.json').write_text(json.dumps(plain(probes)))
        path=out/'shard.fixture.npz'
        obs=np.full((3*n,817),np.nan,np.float32)
        obs[:,sc.KEEP]=v['x'].reshape(-1,667)
        k=np.tile(np.arange(n),3)-np.repeat(warm,n)
        np.savez(path,job=np.repeat(np.arange(3),n),k=k,warm=k<0,obs=obs,
                 a_t=np.tile(slot.a_t,(3*n,1)),**{f:v[f].reshape(-1,*v[f].shape[2:]) for f in fields[1:]})
        assert data.add_files([path],0)==3*n
        batch,mask=data.gather([0,n,2*n],n)
    assert not (set(batch)-{'x','goal','cloud','a_t'})
    assert mask.sum(1).tolist()==[24,20,16]
    for name in ('x','goal'): assert torch.equal(batch[name].cpu(),torch.from_numpy(v[name]))
    act,_=policy_step(st,batch['x'],batch['goal'],batch['cloud'])
    assert act.shape==(3,n,52) and torch.isfinite(act).all()
    runner=StudentRunner(st,3,device=device,jobs=probes,sensor=cam)
    def entry(i,t):
        row={f:v[f][i,t] for f in fields}
        row.update(job=i,k=t-warm[i])
        if t==warm[i] and t: row.update(warm={f:v[f][i,:t] for f in fields})
        return ((0,i),row)
    worst=cloud_err=0.
    for t in range(n):
        ids=[i for i in (2,0,1) if t>=warm[i]]
        actions=runner([entry(i,t) for i in ids],3)
        for i in ids:
            worst=max(worst,float(np.max(np.abs(actions[0,i]-act[i,t].cpu().numpy()))))
            diff=(runner.stream.cached['cloud'][i]-batch['cloud'][i,t]).abs().max()
            cloud_err=max(cloud_err,float(diff))
    assert runner.warmups==2 and runner.stream.times.tolist()==[n]*3
    replay=runner([entry(0,0)],3)[0,0]
    np.testing.assert_allclose(replay,act[0,0].cpu().numpy(),atol=2e-4 if device=='cpu' else 1e-2,rtol=0.)
    assert runner.stream.times.tolist()==[1,n,n]
    assert cloud_err<=1e-5 and worst<=(2e-4 if device=='cpu' else 1e-2),(cloud_err,worst)
    assert all(torch.equal(v,ck['state'][k]) for k,v in st.state_dict().items())
    assert not any(p.grad is not None for p in st.parameters())
    result=dict(ok=True,device=device,student_sha=R8_SHA,teacher_sha=GT_SHA,friction=round(mu,6),
                dev_profiles=dict(counts),max_clock_steps=1004,student_tensors=len(ck['state']),synthetic=suite,
                cutouts=[230,450,510],online_live_steps=int(mask.sum()),warm_steps=sum(warm),
                clouds_rendered=data.rendered,cloud_max_abs=cloud_err,action_max_abs=worst,optimizer_steps=0)
    if device=='cuda':
        # Cross-device rendering can break pixel ties differently. Report the
        # discrepancy separately from the same-device online/replay assertion.
        from observer import replay_window
        cpu_st,_=load_r8('cpu')
        raw={k:torch.from_numpy(v[k]) for k in fields}
        cpu_pc=replay_window(D435().eval(),None,'L4',raw['geo'],raw['obj'],[0]*3,[0]*3,n,
                             [j['camera']['seed'] for j in probes],[clock_for(j) for j in probes])['cloud']
        cpu_act,_=policy_step(cpu_st,raw['x'],raw['goal'],cpu_pc)
        delta=(cpu_act-act.cpu()).abs()[mask.cpu()]
        assert torch.isfinite(delta).all()
        diff=(cpu_pc-batch['cloud'].cpu()).abs().amax(-1)
        result['cpu_vs_cuda']=dict(action_max=float(delta.max()),action_mean=float(delta.mean()),
                                   point_changed_share=float((diff>1e-5).float().mean()))
        result.update(gpu=torch.cuda.get_device_name(),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    return result


def check_schedule():
    """Exercise R0–R3 job creation with in-memory dummy snapshot indices only."""
    import pickle
    from l4_dagger import make_jobs
    hist={}
    with TemporaryDirectory() as tmp:
        a=arguments(['--out',tmp,'--frames0','2400','--frames','5400'])
        bank=None
        for r in range(4):
            js,bank=make_jobs(a,r,bank)
            by=Counter(j['camera']['profile'] for j in js)
            assert len(by)==3 and max(by.values())-min(by.values())<=1
            for j in js:
                assert j['domain'][0]==1 and j['beta']==beta_for(r)
                assert len(clock_for(j))==j['max_steps']+j['camera']['warm']
                if 'snapref' in j:assert 0<j['camera']['warm']<=20
            json.dumps(plain(js),allow_nan=False)
            hist[r]=dict(Counter(j['kind'] for j in js))
            # A truncated warm prefix and a failure row test both restart routes.
            path=Path(tmp)/f'data/r{r:02d}'
            path.mkdir(parents=True)
            key=(js[0]['id'],40)
            kind='fail' if r else 'bank'
            (path/'segments.json').write_text(json.dumps([dict(saved=[dict(kind=kind,key=key)])]))
            (path/'shard.w00.snaps.pkl').write_bytes(pickle.dumps({key:(None,[None]*20)}))
    return hist


def small_jobs():
    return [attach(dict(id=i,kind='probe',frame=0,beta=0.,seed=100+i,record=False,
                        truncate=False,hold=0,max_steps=n),p,700+i)
            for i,(p,n) in enumerate(zip(PROFILES,(2,3,4)))]


def check_pool(device):
    from pool import Pool
    js=small_jobs()
    st,_=load_r8(device)
    runner=StudentRunner(st,2,device=device,jobs=js)
    pool=Pool(1,2)
    try:
        res,_,_=pool.run(js,lambda e:runner(e,2))
        assert sorted(s['steps'] for s in res)==[2,3,4] and not any(s['saved'] for s in res)
        return dict(steps=sum(s['steps'] for s in res),jobs=len(res),record=False)
    finally:
        pool.close()


def check_warp():
    """Optional isolated cloud smoke test of real Warp physics. No recorded rollout rows."""
    from l4_common import R8
    import pickle,subprocess
    with TemporaryDirectory() as tmp:
        rd=Path(tmp)
        jobs=rd/'probes.pkl'
        jobs.write_bytes(pickle.dumps(small_jobs(),protocol=5))
        subprocess.run(['bash',str(HERE/'run_l4.sh'),'l4_collect.py',str(jobs),str(R8),
                        str(rd/'probe'),'2','733'],check=True)
        info=json.loads((rd/'probe.g00.results.json').read_text())
        assert info['stored']==0 and info['frames']==9 and not (rd/'probe.g00.npz').exists()
        assert sorted(s['steps'] for s in info['results'])==[2,3,4]
        return dict(steps=9,stored=0,peak_GiB=info['peak_gb'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--pool-smoke',action='store_true')
    ap.add_argument('--warp-smoke',action='store_true')
    args=ap.parse_args()
    if args.warp_smoke and args.device!='cuda':ap.error('Warp smoke requires --device cuda')
    if not __debug__: ap.error('run with assertions enabled')
    report=check(args.device)
    if args.pool_smoke:
        report['job_plan']=check_schedule()
        report['pool']=check_pool(args.device)
    if args.warp_smoke: report['warp']=check_warp()
    print(json.dumps(report,sort_keys=True))

"""S1-D R8 -> L4. Without --execute this only validates inputs and prints a plan."""
import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import pickle
import subprocess
import time

from l4_common import (HERE, S1, R8_SHA, GT_SHA, PROFILES, FRICTION, camera_fingerprint,
                       load_r8, mix, plain, sha, validate_files)
from dagger import beta_for, dev_score, load_snaps, strip


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--plan',action='store_true')
    g.add_argument('--execute',action='store_true',help='explicitly enable CUDA collection and optimization')
    p.add_argument('--resume',action='store_true',help='continue from last committed round')
    p.add_argument('--out',type=Path,default=HERE/'runs/L4_D_s1000')
    p.add_argument('--seed',type=int,default=1000)
    p.add_argument('--frames0',type=int,default=200000)
    p.add_argument('--frames',type=int,default=150000)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--last-round',type=int,choices=range(4),default=3)
    p.add_argument('--batch',type=int,default=416)
    p.add_argument('--window',type=int,default=24)
    p.add_argument('--burn',type=int,default=8)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--control-lr-scale',type=float,default=.2)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--K',type=int,default=8)
    p.add_argument('--gpu-N',type=int,default=1536,help='0 = native CPU physics throughout, CUDA policy and training')
    p.add_argument('--cache-mib',type=int,default=8192,help='host RAM limit for fp32 observation cache')
    a=p.parse_args(argv)
    if (min(a.batch,a.frames0,a.frames,a.workers,a.K,a.steps,a.lr,a.control_lr_scale)<=0
            or min(a.cache_mib,a.gpu_N,a.seed)<0 or not 0<=a.burn<a.window):
        p.error('invalid training or resource arguments')
    a.out=a.out.expanduser().resolve()
    if a.out.is_relative_to(S1) or a.out==HERE:
        p.error('use a new L4 run directory')
    return a


def spec(a):
    validate_files()
    scripts=[*HERE.glob('l4_*.py'), HERE/'run_l4.sh', HERE/'projector.py', HERE/'timing.py', HERE/'observer.py',
             *(S1/n for n in ('model.py','jobs.py','train.py','pool.py','gpusim.py','simcore.py','dagger.py','dev_cases.json'))]
    return dict(schema=1,level='L4',student='S1-D@R8',teacher='gt16@53000',friction=FRICTION,
                init_sha256=R8_SHA,teacher_sha256=GT_SHA,profiles=list(PROFILES),balance='by segment',
                params={k:v for k,v in vars(a).items() if k not in ('execute','plan','resume','out','last_round')},
                camera=camera_fingerprint(),code={str(p.relative_to(HERE.parent)):sha(p) for p in scripts})


def make_jobs(a,r,bank=None):
    import jobs as J
    if r==0:
        js=J.round0_jobs(a.frames0,seed=a.seed)
    else:
        def snapshots(i,kind):
            rd=a.out/f'data/r{i:02d}'
            meta=[dict(s,round=i) for seg in json.loads((rd/'segments.json').read_text())
                  for s in seg['saved'] if s['kind']==kind]
            return meta,load_snaps(rd) if meta else {}
        if bank is None: bank=snapshots(0,'bank')
        if not bank[0]: raise ValueError('R0 contains no restart bank')
        fails=snapshots(r-1,'fail')
        js=J.dagger_jobs(r,a.frames,beta_for(r),seed=a.seed+r,bank=bank[0],fails=fails[0],rsi=.15)
        for j in js:
            if 'snapref' in j:
                stash,rows=(bank if j['kind']=='mid' else fails)[1][tuple(j['snapref'])]
                j['snapdata']=(stash,rows[-j['warm_k']:] if j['warm_k'] else [])
    return mix(js,a.seed,r),bank


def grouped(js,res):
    profiles={j['id']:j['camera']['profile'] for j in js}
    if len(res)!=len(js) or {s['id'] for s in res}!=set(profiles): raise ValueError('lost or duplicate segments')
    by={}
    for p in PROFILES:
        group=[s for s in res if profiles[s['id']]==p]
        by[p]=dict(segments=len(group),live_steps=sum(s['steps'] for s in group),
                   complete=sum(int(s['complete']) for s in group))
    return by


def collect(a,r,js,st,pool,rd,sensor,log):
    import torch
    from l4_cpu import StudentRunner
    cpu,gpu=[],[]
    for j in js:
        (gpu if r and a.gpu_N and not j.get('hold') else cpu).append(j)
    res=[]
    gpu_info=None
    # Run the two simulators in sequence so the learner's allocator cannot
    # compete with Warp and a failed collector cannot leave a live rollout.
    if gpu:
        tmp=rd/'gpu_jobs.pkl'
        with tmp.open('xb') as f: pickle.dump(gpu,f,protocol=5)
        torch.cuda.empty_cache()
        subprocess.run(['bash',str(HERE/'run_l4.sh'),'l4_collect.py',str(tmp),
                        str(a.out/f'rounds/r{r-1:02d}.student.pt'),str(rd/'shard'),
                        str(min(a.gpu_N,len(gpu))),str(a.seed+r)],check=True)
        gpu_info=json.loads((rd/'shard.g00.results.json').read_text())
        res.extend(gpu_info.pop('results'))
        tmp.unlink()
    if cpu:
        policy=None
        if r:
            runner=StudentRunner(st,pool.W*pool.K,jobs=cpu,sensor=sensor)
            policy=lambda entries:runner(entries,pool.K)
        res.extend(pool.run(cpu,policy,log=log,every=60)[0])
        pool.flush(rd/'shard')
    res.sort(key=lambda s:s['id'])
    return strip(res),gpu_info


def write_json(path,v):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def save(path,values):
    import torch
    tmp=path.with_suffix('.partial')
    torch.save(values,tmp)
    tmp.replace(path)


def run(a,config):
    import torch, jobs as J
    from l4_cpu import Pool,StudentRunner
    from l4_train import Data,train
    from train import make_opt
    from projector import D435
    if not a.execute or not torch.cuda.is_available():
        raise RuntimeError('execution requires --execute and a working CUDA GPU')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(1)
    out=a.out
    if a.resume and not (out/'config.json').is_file(): raise ValueError('no L4 run to resume')
    out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.resume:
        if config!=json.loads((out/'config.json').read_text()): raise ValueError('resume configuration changed')
    else:
        if any(p.name!='run.lock' for p in out.iterdir()): raise FileExistsError('select a clean output or --resume')
        write_json(out/'config.json',config)
    def log(*values):
        line=time.strftime('%F %T ')+' '.join(map(str,values))
        print(line,flush=True)
        with (out/'progress.log').open('a') as f: print(line,file=f)
    rounds=out/'rounds'
    rounds.mkdir(exist_ok=True)
    torch.manual_seed(a.seed)
    st,base=load_r8('cuda')
    # Keep the R8 normalization and template. Never import Teacher weights or R8 optimizer state.
    opt=make_opt(st,a.lr,a.control_lr_scale)
    sensor=D435().cuda().eval()
    data=Data(sensor,cache_mib=a.cache_mib)
    start=0
    while (rounds/f'r{start:02d}.pt').exists():
        data.add_files((out/f'data/r{start:02d}').glob('shard.*.npz'),start)
        start+=1
    if start:
        ck=torch.load(rounds/f'r{start-1:02d}.pt',map_location='cpu',weights_only=False)
        if ck['round']!=start-1 or ck['config']!=config or ck['rows']!=data.n: raise ValueError('resume mismatch')
        st.load_state_dict(ck['state'])
        opt.load_state_dict(ck['opt'])
    if start>a.last_round: return
    dev=mix(J.dev_jobs(),a.seed,0,stream=1)
    write_json(out/'dev_jobs.json',plain(dev))
    pool=Pool(a.workers,a.K)
    bank=None
    try:
        for r in range(start,a.last_round+1):
            torch.manual_seed(a.seed+r)
            rd=out/f'data/r{r:02d}'
            if rd.exists():
                if not a.resume: raise FileExistsError(rd)
                # Preserve a failed attempt for diagnosis. Never glob its shards on retry.
                rd.rename(rd.with_name(rd.name+f'.incomplete.{time.time_ns()}'))
            rd.mkdir(parents=True)
            js,bank=make_jobs(a,r,bank)
            write_json(rd/'jobs.json',plain(js))
            log('round',r,'beta',beta_for(r),'jobs',len(js),Counter(j['camera']['profile'] for j in js))
            t=time.monotonic()
            res,gpu=collect(a,r,js,st.eval(),pool,rd,sensor,log)
            mix_stats=grouped(js,res)
            write_json(rd/'segments.json',res)
            n=data.add_files(rd.glob('shard.*.npz'),r)
            live={s['id']:s['steps'] for s in res}
            expected=sum(live.values())+sum(j['camera']['warm'] for j in js if live[j['id']])
            if n!=expected: raise ValueError(f'recorded {n} != planned live + warm rows {expected}')
            collect_s=time.monotonic()-t
            del js
            log('stored rows',n,'total',data.n,'profile counts',mix_stats)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            t=time.monotonic()
            hist=train(st,opt,data,a.steps,B=a.batch,L=a.window,burn=a.burn,seed=a.seed+r,log=log)
            torch.cuda.synchronize()
            train_s=time.monotonic()-t
            peak=torch.cuda.max_memory_allocated()/2**30
            if any(not torch.equal(getattr(st,k),base['state'][k]) for k in ('mean','std')):
                raise RuntimeError('unexpected normalization update')
            runner=StudentRunner(st.eval(),pool.W*pool.K,jobs=dev,sensor=sensor)
            cases=pool.run(dev,lambda entries:runner(entries,pool.K))[0]
            score=dev_score(cases)
            summary=dict(round=r,beta=beta_for(r),stored=n,total=data.n,profiles=mix_stats,gpu=gpu,
                         collection_seconds=collect_s,train_seconds=train_s,train_peak_GiB=peak,
                         cached=data.cached,rendered=data.rendered,cache_hits=data.hits,train=hist,
                         dev=score,dev_by_profile=grouped(dev,cases))
            write_json(rounds/f'r{r:02d}.dev.json',dict(summary=summary,cases=cases))
            save(rounds/f'r{r:02d}.student.pt',dict(state=st.state_dict(),round=r,arch='D',level='L4',
                 template=base['template'],teacher_sha256=GT_SHA,init_seed=base['init_seed'],source_sha256=R8_SHA))
            # This final atomic rename, after dev and inference export, commits the round.
            save(rounds/f'r{r:02d}.pt',dict(state=st.state_dict(),opt=opt.state_dict(),round=r,rows=data.n,config=config))
            log('committed',r,'dev',score,'seconds',round(train_s,1),'peak GiB',round(peak,3))
    finally:
        pool.close()


def main():
    a=arguments()
    config=spec(a)
    if not a.execute:
        print(json.dumps(dict(mode='plan-only',out=str(a.out),schedule=[
            dict(round=r,beta=beta_for(r),steps=a.steps,rsi=.15 if r else 0.)
            for r in range(a.last_round+1)],**config),indent=2))
        return
    run(a,config)


if __name__=='__main__':
    main()

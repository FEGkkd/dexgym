"""Read-only S1-D inference and native CPU physics, with fixed effective friction.

Worker processes share no slots or GPU resources. Each independently
reconstructs the same jobs. JSON files are written atomically after completion.
"""
import os,sys,time,json,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
from offline import weight,here,sc,load_student
from projector import D435
from observer import policy_step
import jobs,pool

SHA='eabc9442072a67244603689e1c1e14cda6fad04b7fb7399c5250160fd3bd505a'
def digest(b):return hashlib.sha256(b).hexdigest()
def fixed(job):
    domain=list(job.get('domain') or (1.,1.,1.,1.))
    domain[0]=1.
    return dict(job,domain=domain,beta=0.,trace=True,record=False,truncate=False)
def write(path,item):
    tmp=path.with_suffix('.json.part')
    tmp.write_text(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def run(st,net,sensor,slot,job,level,share=1.):
    tic=time.monotonic()
    job=fixed(job)
    fingerprint=digest(json.dumps(job,sort_keys=True).encode())
    pool._reset(slot,job)
    friction=float(slot.env.domain.factors[0,0])*.7
    assert abs(friction-.22)<1e-6
    hg=sc.HandGeoms(slot.env)
    h=None
    nbox=[]; nextra=[]; accepted=[]; action_digest=hashlib.sha256()
    initial=None
    for k in range(1100):
        tic_step=time.process_time()
        d=pool._payload(slot,net,hg)
        with torch.inference_mode():
            x,g,o,t=[torch.from_numpy(d[name])[None] for name in ['x','geo','obj','goal']]
            if k==0:initial=digest(b''.join(a.numpy().tobytes() for a in [x,g,o,t]))
            if level=='L0':
                r=sensor(g,o,'L0',template=st.template)
                nbox.append(256);nextra.append(0)
            elif level in ('L1a','L1b','mixed','front','mixed_extra'):
                r=sensor(g,o,'L1b' if level=='L1b' else 'L1a',diag=True,
                         backface=level not in ('mixed','mixed_extra'),extras=level not in ('mixed','front'))
                nbox.append(int(r['box'].sum()));nextra.append(int(r['extra'].sum()))
            else:
                from separate_z import variant
                r=variant(sensor,g,o,level)
                nbox.append(int(r['box'].sum()));nextra.append(int(r['extra'].sum()))
            accepted.append(int(r['available'][0]))
            if not bool(r['keep'].all()):raise ValueError(('not enough visible points',k,accepted[-1]))
            act,h=policy_step(st,x[:,None],t[:,None],r['cloud'][:,None],h)
            assert torch.isfinite(act).all()
            y=act[0,0].numpy()
            action_digest.update(y.tobytes())
        reason=pool._step(slot,y,{})
        if share<1.:
            time.sleep(max(0.,time.process_time()-tic_step)*(1./share-1.))
        if reason:break
    if not reason:raise RuntimeError('horizon')
    row=pool._finish(slot,reason,[])
    assert row['teacher_frac']==0.0
    row.update(level=level,nbox=nbox,nextra=nextra,available=accepted,initial=initial,job_sha=fingerprint,
               measured_factor_times_0p7=friction,weight_sha=SHA,action_sha=action_digest.hexdigest(),
               wall_s=time.monotonic()-tic,share=share,job=job,device='CPU fp32',frozen=True)
    return row
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--base',default='evals/zero_fixed')
    p.add_argument('--tasks',nargs='+',required=True)
    p.add_argument('--part',type=int,default=0)
    p.add_argument('--parts',type=int,default=1)
    p.add_argument("--share",type=float,default=1.,help="soft CPU share of one core per worker, during rollout")
    a=p.parse_args()
    if not 0.<a.share<=1.:p.error("share must be in (0,1]")
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.getpriority(os.PRIO_PROCESS,0)==19
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(1000);np.random.seed(1000)
    assert digest(weight.read_bytes())==SHA
    st,_=load_student(weight,device='cpu')
    st.requires_grad_(False).eval()
    net=sc.teacher()
    sensor=D435().eval()
    slot=pool.Slot()
    jobs0=jobs.dev_jobs()
    work=[]
    for task in a.tasks:
        level,ix=task.split(':')
        if ix.startswith('r'):
            work.append((level,'nominal_'+ix[1:],0))
        else:
            for num in ix.split(','):
                lo,_,hi=num.partition('-')
                for j in range(int(lo),int(hi or lo)+1):
                    work.append((level,f'dev_{j:02}',j))
    for level,title,i in work[a.part::a.parts]:
        folder=here/a.base/level;folder.mkdir(exist_ok=True,parents=True)
        f=folder/(title+'.json')
        if f.exists():
            old=json.loads(f.read_text())
            assert old['weight_sha']==SHA and old['job_sha']==digest(json.dumps(fixed(jobs0[i]),sort_keys=True).encode())
            continue
        result=run(st,net,sensor,slot,jobs0[i],level,a.share)
        write(f,result)
        if title=='nominal_0':write(folder/'dev_00.json',result)
        print(level,title,result['steps'],result['reason'],result['ok'],f"{result['wall_s']:.2f}",flush=True)
if __name__=='__main__':main()

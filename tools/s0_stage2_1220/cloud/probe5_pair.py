"""Local 5 mm branch experiment on a frozen L4 checkpoint. No training or updates."""
import argparse, copy, hashlib, json, time
from pathlib import Path
import numpy as np
import torch, mujoco
import pool
import simcore as sc
from l4_cpu import StudentRunner
from r0_nominal import plan, load_frozen

FRAMES=(150,230,450,650)
LEN=60
TAIL=20
DIST=.005
KEY=(0,0)

def advance(s,runner,net,geo,shift=None,replay=None,expert=False):
    row=pool._payload(s,net,geo)
    if shift is not None:
        row['goal']=row['goal'].copy()
        row['goal'][:3]+=shift
    if expert:
        action=s.a_t.copy()
        if shift is not None:
            e=s.env
            before=e.ref['object_pose_ref']
            altered=before.clone()
            altered[...,:3]+=torch.as_tensor(shift,dtype=altered.dtype)
            try:
                e.ref['object_pose_ref']=altered
                y=net.simulation_input(e._observation())
                assert np.array_equal(y[0].numpy()[sc.KEEP],row['x'])
                assert np.max(abs(sc.goal_pose(e)[:3]-row['goal'][:3]))<1.e-6
                assert not np.array_equal(y[0].numpy(),s.x817)
                action=net(y)[0].numpy().copy()
            finally:
                e.ref['object_pose_ref']=before
    else:
        action=runner([(KEY,row)],1)[KEY] if replay is None else replay
    why=pool._step(s,action,{})
    if why=='command':
        return None, action,why
    e=s.env
    c,pe,re=s.rows[-1][8:11]
    y=e._state.object_pose[0,:3].cpu().numpy().astype(float)*1000
    g=np.array(e.reference.object_pose_ref[c,:3],dtype=float)*1000
    assert abs(float(np.linalg.norm(y-g))-pe)<.002
    return dict(pos=y,goal=g,pe=pe,re=re,c=int(c)),action,why

def duplicate(r):
    out=copy.copy(r)
    out.h=r.h.clone()
    out.first=copy.deepcopy(r.first)
    out.active=list(r.active)
    out.stream=copy.deepcopy(r.stream,{id(r.stream.sensor):r.stream.sensor,id(torch):torch})
    return out

def fork(s,snap,k,disp):
    env=s.env
    sc.restore(env,snap)
    s.k=k
    s.rows=[]
    s.onset=None
    s.run15=s.runbad=0
    s.saved=[]
    depth=0.
    if disp is not None:
        data=env.batch.physics.data[0]
        before=env._state.object_pose[0,:3].numpy().copy()
        data.qpos[np.asarray(env.batch.layout.object_qpos).reshape(-1)[:3]]+=disp
        mujoco.mj_forward(env.batch.physics.model,data)
        depth=max([0.]+[-float(c.dist)*1000 for c in data.contact])
        if depth>2.0:
            return depth
        env._state=env.batch.state()
        assert np.max(abs((env._state.object_pose[0,:3].numpy()-before)-disp))<1e-6
    s.obs=env._observation()
    return depth

def route(s,snap,remember,k,net,geo,target=None,disp=None,replay=None,expert=False):
    penetration=fork(s,snap,k,disp)
    if penetration>2.:
        return None,penetration
    r=duplicate(remember) if replay is None and not expert else None
    points=[]; actions=[]
    for j in range(LEN):
        x,a,why=advance(s,r,net,geo,target,None if replay is None else replay[j],expert)
        if x is not None:
            points.append(x); actions.append(a.copy())
        if why:break
    return dict(states=points,actions=actions,reason=why),penetration

def coords(run,field):
    return np.asarray([x[field] for x in run['states']])

def score(run,base,unit,target):
    n=len(run['states'])
    out=dict(steps=n,reason=run['reason'],full=n==LEN)
    if not n:return out
    change=np.stack(run['actions'])-np.stack(base['actions'][:n])
    out.update(delta_a0=float(np.linalg.norm(change[0])),
               delta_a_mean=float(np.linalg.norm(change,axis=1).mean()))
    assert np.allclose(coords(run,'goal'),coords(base,'goal')[:n],atol=1e-6,rtol=0)
    if n<LEN:return out
    p=coords(run,'pos')[-TAIL:]
    q=coords(base,'pos')[-TAIL:]
    g=coords(base,'goal')[-TAIL:]+(unit*DIST*1000 if target else 0.)
    dist=lambda v:float(np.linalg.norm(v,axis=1).mean())
    proj=float(((p-q)@unit).mean())
    improvement=dist(q-g)-dist(p-g)
    rot=float(coords(run,'re')[-TAIL:].mean())
    out.update(projection_mm=proj,gap_mm=dist(p-q),goal_err_mm=dist(p-g),gain_mm=improvement,
               rot_deg=rot,aligned=bool(proj>0 and improvement>0),
               within_half=dist(p-q)<=2.5)
    return out

def summary(rows):
    def med(x):
        return float(np.median(x)) if x else None
    targets=[x['goal'] for x in rows if 'goal' in x]
    actual=[x['actual'] for x in rows if 'actual' in x]
    replay=[x['replay'] for x in rows if 'replay' in x]
    both=[(x,y) for x,y in zip(actual,replay) if x['full'] and y['full']]
    return dict(target_tested=len(targets),target_full=sum(x['full'] for x in targets),
        target_aligned_and_better=sum(x.get('aligned',False) for x in targets),
        target_projection_mm=med([x['projection_mm'] for x in targets if x['full']]),
        target_gain_mm=med([x['gain_mm'] for x in targets if x['full']]),
        physical_tested=len(actual),physical_full=sum(x['full'] for x in actual),
        physical_skipped=len(rows)-len(actual),live_half=sum(x.get('within_half',False) for x in actual),
        replay_half=sum(x.get('within_half',False) for x in replay),
        replay_full=sum(x['full'] for x in replay),paired=len(both),
        paired_live_gap_mm=med([x['gap_mm'] for x,y in both]),
        paired_replay_gap_mm=med([y['gap_mm'] for x,y in both]),
        live_better=sum(x['gap_mm']<y['gap_mm'] for x,y in both),
        decrease_mm=med([y['gap_mm']-x['gap_mm'] for x,y in both]))

@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--matched',type=Path,required=True)
    ap.add_argument('--seed',type=int,choices=(1000,1001,1002),default=1002)
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--add-teacher',type=Path,help='reuse checked student results and rerun only paired teacher branches')
    a=ap.parse_args()
    assert not a.out.exists()
    torch.set_num_threads(1); torch.manual_seed(1000); np.random.seed(1000)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True, warn_only=True)
    t=time.monotonic()
    m,ck=load_frozen(a.checkpoint)
    old=json.loads(a.matched.read_text())
    assert old['checkpoint']['sha256']==ck['sha256']
    match=next(x for x in old['cases'] if x['profile']=='load' and x['seed']==a.seed)
    job=next(x for x in plan() if x['camera']['profile']=='load' and x['camera']['seed']==a.seed)
    assert job['beta']==0 and job['domain']==[1.]*4 and job['camera']['start_ms']==match['start_ms']
    s=pool.Slot()
    pool._reset(s,job); net=sc.teacher(); geo=sc.HandGeoms(s.env)
    assert abs(float(s.env.domain.factors[0,0])*.7-.22)<1.e-6
    r=StudentRunner(m,1,device='cuda',jobs=[job])
    snapshots={}; path=[]; digest=hashlib.sha256(); baseline=[]
    # Additional physical trials at the first pre-stable, collision-qualified
    # start per signed axis per half. Never select based on later tracking.
    scan=mujoco.MjData(s.env.batch.physics.model)
    indices=np.asarray(s.env.batch.layout.object_qpos).reshape(-1)[:3]
    selected={}; counts={}
    for k in range(944):
        if not a.quick and 20<=k<=880 and k%10==0 and all(x['pe']<=10 and x['re']<=15 for x in path[-10:]):
            for ax in range(3):
                for sign in (-1,1):
                    key=(int(k>=450),ax,sign)
                    scan.qpos[:]=s.env.batch.physics.data[0].qpos
                    scan.qpos[indices[ax]]+=sign*DIST
                    mujoco.mj_fwdPosition(s.env.batch.physics.model,scan)
                    if min([0.]+[float(c.dist) for c in scan.contact])>=-.002:
                        counts[key]=counts.get(key,0)+1
                        selected.setdefault(key,k)
        if k in FRAMES or k in selected.values():
            snapshots[k]=(sc.stash(s.env),duplicate(r))
        x,b,why=advance(s,r,net,geo)
        digest.update(b.tobytes()); baseline.append(b.copy())
        if x is not None:path.append(x)
        if why or (a.quick and k>=FRAMES[0]+LEN):break
    same=digest.hexdigest()==match['action_sha']
    if not a.quick:
        assert same, ('nominal action mismatch',len(path),match['steps'])
    print('baseline',ck['label'],a.seed,len(path),same,flush=True)
    previous=None
    if a.add_teacher:
        prior=json.loads(a.add_teacher.read_text())
        assert prior['action_match'] and prior['checkpoint']==ck and prior['load_seed']==a.seed
        previous={(z['k'],z['axis'],z['sign']):z for z in prior['rows']}
    rows=[]; forks=[]
    for t0,(snap,remember) in snapshots.items():
        stable=all(x['pe']<=10 and x['re']<=15 for x in path[t0-10:t0])
        f=dict(k=t0,stable=stable,pre_pos=path[t0-1]['pe'],pre_rot=path[t0-1]['re'])
        forks.append(f)
        if not stable or t0+LEN>len(path):continue
        args=s,snap,remember,t0,net,geo
        base,_=route(*args,replay=None if previous is None else baseline[t0:t0+LEN])
        f['base_steps']=len(base['states'])
        if f['base_steps']!=LEN:continue
        f['restore_gap_max_mm']=float(np.max(np.linalg.norm(coords(base,'pos')-np.stack([x['pos'] for x in path[t0:t0+LEN]]),axis=1)))
        # Identical unperturbed reset must reproduce the trajectory.
        if f['restore_gap_max_mm']>.01:continue
        master,_=route(*args,expert=True)
        f['teacher_steps']=len(master['states'])
        if f['teacher_steps']!=LEN:continue
        for ax,unit0 in enumerate(np.eye(3)):
            first=[]
            for sign in (-1,1):
                unit=unit0*sign
                if t0 not in FRAMES and t0!=selected.get((int(t0>=450),ax,sign)):continue
                row=dict(k=t0,axis='XYZ'[ax],sign=sign)
                if previous is not None:
                    row=previous[t0,'XYZ'[ax],sign]
                if t0 in FRAMES and previous is None:
                    target,_=route(*args,target=unit*DIST)
                    row['goal']=score(target,base,unit,True)
                    if target['actions']:
                        first.append(target['actions'][0]-base['actions'][0])
                if t0 in FRAMES:
                    branch,_=route(*args,target=unit*DIST,expert=True)
                    row['teacher_goal']=score(branch,master,unit,True)
                if previous is None:
                    physical,depth=route(*args,disp=unit*DIST)
                    row['max_initial_penetration_mm']=depth
                    if physical is not None:
                        replay,_=route(*args,disp=unit*DIST,replay=base['actions'])
                        row['actual']=score(physical,base,unit,False)
                        row['replay']=score(replay,base,unit,False)
                branch,depth=route(*args,disp=unit*DIST,expert=True)
                assert abs(depth-row['max_initial_penetration_mm'])<1e-5
                if branch is not None:
                    row['teacher_actual']=score(branch,master,unit,False)
                    passive,_=route(*args,disp=unit*DIST,replay=master['actions'])
                    row['teacher_replay']=score(passive,master,unit,False)
                rows.append(row)
            if len(first)==2:
                u,v=first
                f['cos_'+ 'XYZ'[ax]]=float(u@v/(np.linalg.norm(u)*np.linalg.norm(v)+1e-20))
        print(t0,f,summary([x for x in rows if x['k']==t0]),flush=True)
    if previous is not None:
        assert len(rows)==len(previous)
    teacher_rows=[{k[8:]:v for k,v in row.items() if k.startswith('teacher_')} for row in rows]
    report=dict(teacher=summary(teacher_rows),checkpoint=ck,load_seed=a.seed,nominal_steps=len(path),action_match=same,quick=a.quick,
                extra_eligible={str(k):v for k,v in counts.items()},extra_selected={str(k):v for k,v in selected.items()},snapshots=forks,rows=rows,summary=summary(rows),seconds=time.monotonic()-t)
    print(report['summary'],report['seconds'],flush=True)
    with a.out.open('x') as dst:
        json.dump(report,dst,indent=2,allow_nan=False)

if __name__=='__main__':main()

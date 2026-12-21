"""Read-only Native vs Warp check. Drive both engines with the same actions."""
import argparse
import copy
import json
import time
import numpy as np
import torch
import pool
import gpusim
from l4_common import validate_files, FRICTION

def delta(a,b):
    return float(np.abs(a-b).max())

def pose(a,b):
    xyz=np.linalg.norm(a[:3]-b[:3])*1000.
    q1,q2=(x[3:].astype('float64') for x in (a,b))
    dot=abs(np.dot(q1,q2)/(np.linalg.norm(q1)*np.linalg.norm(q2)))
    return float(xyz),float(np.degrees(2*np.arccos(min(1.,dot))))


@torch.no_grad()
def compare(steps):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    sc=validate_files()
    dev='cuda:0'
    cpu=pool.Slot()
    pool._reset(cpu,dict(id=0,frame=0,seed=1000,hold=0,domain=[1.]*4))
    hand=sc.HandGeoms(cpu.env)
    actor=sc.teacher()
    gpu_actor=copy.deepcopy(actor).to(dev).eval()
    gpu=gpusim.build(2)
    ids=gpusim.hand_geom_ids(gpu)
    row=gpusim.from_cpu(sc.stash(cpu.env))
    dom=torch.tensor([[FRICTION/.7,1.,1.,1.]]*2,device=dev)
    gpusim.restore(gpu,[0,1],[row,row],domain=dom)
    ref_geo=hand(cpu.env)
    init_geo=gpusim.geoms(gpu,ids)[0].cpu().numpy()
    cur,geo,goal,obs,teacher,actor_only,loc,angle=[],[],[],[],[],[],[],[]
    max_replica=0.
    tic=time.monotonic()
    for i in range(steps):
        pool._payload(cpu,actor,hand)
        x=gpu_actor.simulation_input(gpu._observation())
        a=gpu_actor(x)
        cpu_x_gpu=torch.from_numpy(cpu.x817[None]).to(dev)
        actor_only.append(delta(gpu_actor(cpu_x_gpu)[0].cpu().numpy(),cpu.a_t))
        teacher.append(delta(a[0].cpu().numpy(),cpu.a_t))
        obs.append(delta(x[0].cpu().numpy(),cpu.x817))
        geo.append(delta(gpusim.geoms(gpu,ids)[0,:,:3].cpu().numpy(),cpu.geo[:,:3])*1000.)
        goal.append(delta(gpusim.goal_pose(gpu)[0].cpu().numpy(),cpu.goalp))
        action=torch.from_numpy(cpu.a_t.copy()[None])
        native=cpu.env.step(action,auto_reset=False)
        warp=gpu.step(action.to(dev).repeat(2,1),auto_reset=False)
        if bool(native.transition.failure[0]) or bool(warp.transition.failure.any()):
            raise RuntimeError(f'physics failure at {i}')
        cpu.obs=native.observation
        cpu.k+=1
        c=int(native.transition.progress.cursor[0])
        if not bool((warp.transition.progress.cursor==c).all()):
            raise RuntimeError(f'cursor mismatch at {i}')
        cur.append(c)
        g=warp.state.object_pose.cpu().numpy()
        p,r=pose(native.state.object_pose[0].numpy(),g[0])
        loc.append(p)
        angle.append(r)
        max_replica=max(max_replica,delta(g[0],g[1]))
    assert cur[-1]>0 and max(goal)<1e-5
    stats=dict(controls=steps,seconds=time.monotonic()-tic,final_ref=cur[-1],
               first_motion=next(i+1 for i,c in enumerate(cur) if c>0),
               init_geom_abs=delta(ref_geo,init_geo),first_obs_abs=obs[0],
               goal_max_abs=max(goal),teacher_same_input_max_abs=max(actor_only),
               teacher_free_state_max_abs=max(teacher),hand_xyz_max_mm=max(geo),
               object_max_mm=max(loc),object_max_deg=max(angle),replica_max_abs=max_replica,
               object_end_mm=loc[-1],object_end_deg=angle[-1],
               at_steps={i:[loc[i-1],angle[i-1]] for i in (1,10,16,24,32,48) if i<=steps},
               optimizer_steps=0)
    print(json.dumps(stats,allow_nan=False),flush=True)
    if max(actor_only)>0.001:raise RuntimeError('Teacher device mismatch')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=32)
    compare(p.parse_args().steps)

"""Paired feedback-use check at each milestone (port of docs/experiments/cube1_teacher02_feedback_2026-12-15/screen.py).

Both branches share the true prefix; from control k on, the 'ref' branch replaces every object-derived actor input with
the same-tick reference. Native CPU env as the milestone evaluation (no sensing model, no arm model), 'train' command
sequence, DEXGYM_TEACHER_OBS=1. Completion rule: all 1698 controls without a 45 mm / 45 deg stop.
With DEXGYM_EVAL_ARM=1 (teacher04 on) the env carries the real-arm wrist model at arm_scale 1 and sensing scale 0, as
the milestone evaluation then does: the perception state is reset with initialize_case's seed draw and the actor input
goes through perception.perceive before the 'ref' substitution.

  feedback.py RUN --watch --pid PID [--full 3000 4500 ...]   primary screen every 500, primary+holdout at --full
  feedback.py RUN --at 5000 [--holdout]                       one milestone
  feedback.py RUN --watch --pid PID --first 6000 --iterations 8500 --full 7000 8000 8500   a warm-started run
"""
from pathlib import Path
import sys,os,json,hashlib,time,math,argparse,itertools
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation as Rot
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
ROOT=HERE.parents[2]/'artifacts/cube1_v3/stage1_cc13_20261215'
assert os.environ.get('DEXGYM_TEACHER_OBS')=='1' and os.environ.get('DEXGYM_CAMERA_OBS') is None
TOTAL=1698
KICKS=(340,679,1019,1358)   # 1/5..4/5 of the sequence, fixed before any run (R27 used 300,480,598,710 of 934)

def plan():
 out={}
 def add(name,group,k=0,**kwargs):out[name]=dict(group=group,k=k,**kwargs)
 add('nom','base')
 for i in range(3):
  for sign in (-1,1):
   for u in (1,2):add('pos%d_%+d'%(i,u*sign),'screen',p=i,mm=u*sign)
   add('rot%d_%+d'%(i,sign),'screen',a=i,deg=sign*3.)
 for u in [.86,.92,1.12,1.28]:add('mu%d'%round(100*u),'screen',mu=u)
 for k in KICKS:
  for s in (-1,1):
   for j in range(3):add('v%d_%d_%+d'%(k,j,s),'screen',k,axis=j,v=.18*s)
   add('w%d_%+d'%(k,s),'screen',k,axis=5,v=4.*s)
 # Independent random mixed cases, same generator and draw order as R27; k range scaled from [180,810)/934.
 rng=np.random.default_rng(20261215)
 for j in range(24):
  add('blind%02d'%j,'holdout',int(rng.integers(327,1473)),p=int(rng.integers(3)),mm=float(rng.uniform(-1.,1.)),
      mu=float(rng.uniform(.86,1.2)),axis=int(rng.integers(3)),v=float(rng.choice([-1,1])*rng.uniform(.06,.20)))
 return out

_S={}
def _init(actor_path):
 torch.set_num_threads(1)
 import pilot
 from run_stage1 import L
 from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
 from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
 from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract
 pilot.profile='train'
 scene=open_cube1_scene(L,pilot.CLIP,[4,809],ROOT/'train/rsi_qualification.json')
 assert scene[2].control_intervals==TOTAL
 actor,meta=load_v1g_actor(Path(actor_path))
 assert actor.observation_dim==762,actor.observation_dim
 _S.update(scene=scene,actor=actor.cpu().eval(),action=action_scales_for_saved_contract(meta['physical_identity']['action']))

def trial(job):
 name,c,mode,out=job
 file=Path(out)/'traces'/(name+'_'+mode+'.npz')
 if file.exists():return name,mode,'cached'
 from copy import deepcopy
 from dexgym.tasks.direct.bimanual_hoi_s0.mdp import observation,next_goal_index,reset_progress,reset_history
 from dexgym.tasks.direct.bimanual_hoi_s0.ppo_evaluate import geometry_depth
 from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG
 from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env
 asset,model,ref,starts=_S['scene'];actor=_S['actor']
 env=_make_env(deepcopy(model),ref,starts,'cpu',TOTAL,reward_config=REWARD_CONFIG,action_config=_S['action'])
 arm=os.environ.get('DEXGYM_EVAL_ARM')=='1'
 assert (env.perception is None) if not arm else (env.perception.scale==0. and env.perception.arm_scale==1.)
 if 'mu' in c:
  # Friction through the training randomization path: every hand and object geom x mu; the Teacher's privileged
  # factor column shows (mu,1,1,1), as in training. R27 scaled the hand geoms only (same hand-object contact value).
  from dexgym.tasks.direct.bimanual_hoi_s0.domain import DomainRandomization
  env.domain=DomainRandomization(fixed=(c['mu'],1.,1.,1.))
 pose=ref.object_pose_ref[0].astype(np.float64).copy()
 if 'p' in c:pose[:3]+=np.eye(3)[c['p']]*c['mm']*.001
 if 'a' in c:pose[3:]=(Rot.from_rotvec(np.eye(3)[c['a']]*np.radians(c['deg']))*Rot.from_quat(pose[3:])).as_quat()
 init=geometry_depth(env,0,pose)*1000
 # Same reset as ppo_evaluate.initialize_case, without its 2 mm qualification refusal (R27 applied offsets as is).
 index=torch.tensor([0]);mask=torch.ones(1,dtype=torch.bool);fields=env.ref
 if env.domain is not None:env.domain.reset(env,mask)
 env.batch.reset(mask,fields['q_ref'][index],fields['qd_ref'][index],fields['wrist_pose_ref'][index],
                 fields['wrist_twist_ref'][index],torch.as_tensor(pose,dtype=torch.float32)[None],fields['object_twist_ref'][index])
 env._state=env.batch.state();env.progress=reset_progress(index);env.history=reset_history(env._state)
 if arm:
  # Same draw as ppo_evaluate.initialize_case: the true nominal branch equals the frame-0 milestone evaluation.
  env.perception_state=env.perception.reset(None,mask,torch.randint(1<<24,(1,),generator=env.rng),env._state)
 R=torch.as_tensor(np.asarray(ref.object_pose_ref),dtype=torch.float32);T=torch.as_tensor(np.asarray(ref.object_twist_ref),dtype=torch.float32)
 data=env.batch.physics.data[0];dof=env.batch.layout.object_qvel
 substitute=[False]
 def obs():
  s=env._state if not arm else env.perception.perceive(env._state,env.perception_state,env.progress.steps)
  if substitute[0]:
   i=int(env.progress.cursor[0])
   p=R[i:i+1]
   s=replace(s,object_pose=p,object_twist=T[i:i+1],surface_distance=env.batch.surface.distances(s.hand_points,p))
  return observation(s,env._goal(next_goal_index(env.progress,env.limit(env.progress.cursor))),env.history,
                     env.batch.gravity(),domain=env.privileged_domain())
 env._observation=obs
 poses=[env._state.object_pose[0].numpy().astype(np.float64)];rows=[];key=''
 with torch.inference_mode():
  for k in range(TOTAL):
   assert int(env.progress.cursor[0])==k
   if k==c['k']:
    if 'axis' in c:
     data.qvel[dof[c['axis']]]+=c['v']
     env._state=env.batch.state()
    key=hashlib.sha256(b''.join(np.ascontiguousarray(x).tobytes() for x in
        [data.qpos,data.qvel,data.qacc_warmstart,env.history.previous_action.numpy()]
        +([env.perception_state.numpy()] if arm else []))).hexdigest()
    substitute[0]=(mode=='ref')
   o=env._observation()
   step=env.step(actor.simulation_action(o),auto_reset=False)
   cur=int(step.transition.progress.cursor[0]);assert cur==k+1
   st=step.state.object_pose[0].numpy().astype(np.float64);poses.append(st)
   g=np.asarray(ref.object_pose_ref[cur],dtype=np.float64)
   mm=1000*np.linalg.norm(st[:3]-g[:3])
   deg=np.degrees((Rot.from_quat(st[3:])*Rot.from_quat(g[3:]).inv()).magnitude())
   rows.append([mm,deg,1000*float(step.contacts.object_penetration[0]),1000*float(step.contacts.self_penetration[0]),
                1000*float(step.contacts.cross_penetration[0]),float(bool(step.transition.done[0]))])
   if max(mm,deg)>45.:break
   if bool(step.transition.done[0]) and cur<TOTAL:break
 ar=np.array(rows)
 assert np.isfinite(ar).all()
 tmp=file.with_suffix('.tmp.npz')
 np.savez(tmp,poses=np.array(poses),metrics=ar,init=init,start=key)
 tmp.replace(file)
 print(name,mode,len(ar),np.round(ar[-1,:3],2),flush=True)
 return name,mode,len(ar)


def summary(out,jobs):
 """Paired counts under the completion rule, plus the strict R27 task rule and the contact rule for reference."""
 def load(n,m):
  z=np.load(out/'traces'/f'{n}_{m}.npz');x=z['metrics']
  d=x[:,2];run=max((len(list(g)) for ok,g in itertools.groupby(d>3) if ok),default=0)
  return dict(steps=len(x),complete=bool(len(x)==TOTAL and max(x[-1,:2])<=45),
              task=bool(len(x)==TOTAL and max(x[-1,:2])<=45 and x[-1,0]<10 and x[-1,1]<=8),
              contact=bool(max(float(z['init']),d.max())<=5 and run<3),end=[round(float(v),2) for v in x[-1,:2]],
              peak_mm=round(float(d.max()),2),start=str(z['start']),poses=z['poses'])
 groups={}
 for n,c in jobs.items():
  t,r=load(n,'true'),load(n,'ref')
  prefix=t['start']==r['start'] and np.array_equal(t['poses'][:c['k']+1],r['poses'][:c['k']+1])
  g=groups.setdefault(c['group'],dict(pairs=0,truth=0,ref=0,truth_only=0,ref_only=0,strict_truth=0,contact_truth=0,
                                       prefix_mismatch=0,truth_failures={}))
  g['pairs']+=1;g['truth']+=t['complete'];g['ref']+=r['complete']
  g['truth_only']+=t['complete'] and not r['complete'];g['ref_only']+=r['complete'] and not t['complete']
  g['strict_truth']+=t['task'];g['contact_truth']+=t['contact'];g['prefix_mismatch']+=not prefix
  if not t['complete']:g['truth_failures'][n]=t['steps']
 for g in groups.values():
  k=g['truth_only']+g['ref_only']
  g['sign_p']=sum(math.comb(k,i) for i in range(g['truth_only'],k+1))/2**k if k else 1.
 return groups

def run(actor,out,workers,holdout):
 (out/'traces').mkdir(parents=True,exist_ok=True)
 design=json.loads((HERE/'feedback_design.json').read_text())
 assert plan()==design
 jobs={n:c for n,c in design.items() if holdout or c['group']!='holdout'}
 todo=[(n,c,m,str(out)) for n,c in jobs.items() for m in ('true','ref')]
 t0=time.time()
 with ProcessPoolExecutor(workers,initializer=_init,initargs=(str(actor),)) as pool:
  for _ in pool.map(trial,todo,chunksize=1):pass
 groups=summary(out,jobs)
 report=dict(actor=str(actor),actor_sha256=hashlib.sha256(Path(actor).read_bytes()).hexdigest(),
             rule='complete = 1698 controls without a 45 mm / 45 deg stop',seconds=round(time.time()-t0,1),
             workers=workers,arm_scale=1. if os.environ.get('DEXGYM_EVAL_ARM')=='1' else 0.,groups=groups)
 (out/'summary.json').write_text(json.dumps(report,indent=1))
 print(json.dumps(dict(out=str(out),seconds=report['seconds'],**{g:{k:v[k] for k in ('pairs','truth','ref','sign_p')}
       for g,v in groups.items()})),flush=True)

def main():
 p=argparse.ArgumentParser()
 p.add_argument('run',type=Path);p.add_argument('--watch',action='store_true');p.add_argument('--pid',type=int)
 p.add_argument('--at',type=int);p.add_argument('--holdout',action='store_true');p.add_argument('--workers',type=int,default=12)
 p.add_argument('--iterations',type=int,default=6000);p.add_argument('--first',type=int,default=500);p.add_argument('--out',type=Path,help='output folder for --at')
 p.add_argument('--full',type=int,nargs='*',default=[3000,4500,5000,5500,6000])
 a=p.parse_args()
 points=[a.at] if a.at else range(a.first,a.iterations+1,500)
 for j in points:
  actor=a.run/f'checkpoint_{j:05d}.actor.pt';dst=a.out if a.out and a.at else a.run/'feedback'/f'{j:05d}'
  if (dst/'summary.json').exists():continue
  while not actor.is_file():
   if not a.watch or (a.pid and not Path('/proc',str(a.pid)).exists()):return
   time.sleep(15)
  time.sleep(2)
  run(actor,dst,a.workers,a.holdout or j in a.full)

if __name__=='__main__':main()

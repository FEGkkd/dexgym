"""Offline same-prefix tests for a single Teacher. No actuator processes.
Modes --dry to audit targets and native reset, --watch for 500..6000 milestones.
"""
from pathlib import Path
import sys,os,json,time,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilot,clocked
from run_stage1 import L
from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import qualify_rsi
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_eval_watch import (
     load_v1g_actor,action_scales_for_saved_contract,evaluate_native_actor,REWARD_CONFIG,hash_file,configure_small_matmul)
import numpy as np,torch
from scipy.spatial.transform import Rotation as R
torch.set_num_threads(1)
def error(p,q):
 return [round(float(np.linalg.norm(p[:3]-q[:3])*1000),4),
   round(float(np.degrees((R.from_quat(p[3:])*R.from_quat(q[3:]).inv()).magnitude())),4)]
def cases():
 # Arrival at frame 36 at tick 112 after 40 stationary and 72 half-speed intervals.
 # Only the outgoing command at the shared pose changes. The actor sees the next target.
 for k,cmd in dict(proceed=(56,.5,0),freeze=(36,0,40),reverse=(16,-.5,0)).items():
  clocked.PROFILES[k]=[(0,0,40),(36,.5,0),cmd,(cmd[0],0,20),(805,.5,0)]
 asset=load_object_asset('cube1');model=asset.load_model()
 pilot.profile='raw';r,a=pilot.checked(L,model,pilot.CLIP,[4,809])
 scene={}
 for name in ['proceed','freeze','reverse','check',*clocked.HELDOUT]:
  ref,audit=clocked.build(r,a,model,name)
  q=qualify_rsi(ref,NativePhysics(asset.load_model()),frames=[0])
  assert q.mask[0]
  scene[name]=(asset,model,ref,np.array([0],dtype=np.int64))
 b=scene['proceed'][2];hold=scene['freeze'][2];rev=scene['reverse'][2]
 for u in (b,hold,rev):
  for key in ('q_ref','object_pose_ref','wrist_pose_ref','hand_points_ref'):
   assert np.array_equal(getattr(u,key)[:113],getattr(b,key)[:113]),key
  for key in ('qd_ref','object_twist_ref','wrist_twist_ref'):
   assert np.allclose(getattr(u,key)[:112],getattr(b,key)[:112]),key
   assert np.allclose(getattr(hold,key)[112:152],0.)
   assert np.allclose(getattr(rev,key)[112],-getattr(b,key)[112])
 assert np.linalg.norm(b.object_twist_ref[112])>1e-5
 for k,ref in [('proceed',b),('freeze',hold),('reverse',rev)]:
  print(k,'cmd at s36',ref.object_twist_ref[112].round(4),'target delta at 152',error(ref.object_pose_ref[112],ref.object_pose_ref[152]),flush=True)
 return scene
# Whole held-out command sequences, evaluated to their end; the others are 152-control same-prefix probes.
FULL=('check',*clocked.HELDOUT)
def evaluate(scenes,actorpath,dst):
 actor,meta=load_v1g_actor(actorpath)
 action=action_scales_for_saved_contract(meta['physical_identity']['action'])
 report={'actor_sha':hash_file(actorpath),'cases':{}}
 prefix=[]
 for name,scene in scenes.items():
  sub=dst/name;ref=scene[2]
  full=name in FULL
  result=evaluate_native_actor(*scene,actor,sub,limit=ref.control_intervals if full else 152,
                               reward_config=REWARD_CONFIG,action_config=action)
  if 'evaluation_error' in result:raise RuntimeError(result['evaluation_error'])
  n=int(result['observed_control_intervals'])
  row=dict(steps=n,complete=bool(result['complete']),reached_command=(n>=112 if not full else None))
  if full:row.update(planned=int(ref.control_intervals),held_fraction=round(n/ref.control_intervals,4))
  with np.load(sub/'native_full_actor.npz') as z:
   o=z['actual_object_pose']
   row['last_error_mm_deg']=error(o[n],ref.object_pose_ref[n])
   if not full:
    prefix.append(o[:min(111,n)+1].copy())
    if n>=152:row['pose_change_112_152_mm_deg']=error(o[112],o[152])
  report['cases'][name]=row
 length=min(map(len,prefix))
 report['matched_prefix_steps']=length-1
 report['max_prefix_state_diff']=float(max(abs(v[:length]-prefix[0][:length]).max() for v in prefix))
 report['usable_for_direction_comparison']=bool(length==112 and report['max_prefix_state_diff']<1.e-5 and all(report['cases'][k]['steps']>=152 for k in ['proceed','freeze','reverse']))
 (dst/'paired.json').write_text(json.dumps(report,indent=2))
 print(actorpath.name,json.dumps(report),flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--name',default='teacher01');p.add_argument('--watch',action='store_true');p.add_argument('--dry',action='store_true');p.add_argument('--at',type=int)
 p.add_argument('--first',type=int,default=500);p.add_argument('--last',type=int,default=6000)
 args=p.parse_args();scenes=cases()
 if args.dry:return
 run=args.root/args.name
 while args.watch and not (run/'manifest.json').is_file():time.sleep(15)
 cfg=json.loads((run/'manifest.json').read_text())
 configure_small_matmul(cfg.get('performance',cfg.get('identity',{}).get('performance',{})).get('wm_small_matmul',False))
 pid=json.loads((args.root/(args.name+'.json')).read_text())['pid']
 for j in ([args.at] if args.at else range(args.first,args.last+1,500)):
  actor=run/f'checkpoint_{j:05d}.actor.pt';dst=run/'intent'/f'{j:05d}'
  if (dst/'paired.json').exists():continue
  while not actor.is_file():
   if not args.watch or not Path('/proc',str(pid)).exists():return
   time.sleep(12)
  evaluate(scenes,actor,dst)
if __name__=='__main__':main()

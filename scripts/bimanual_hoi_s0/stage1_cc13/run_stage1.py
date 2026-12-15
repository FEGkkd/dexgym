"""Reproducible, bounded offline experiment. Run with system Python from the training worktree."""
import argparse,os,sys,subprocess,time,json,threading
from pathlib import Path
S=Path(__file__).resolve().parent
W=S.parents[2]
H=W/'scripts/supermimic/host.sh'
L=Path.home()/'hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3abd_20261211'
base=['bash',str(H),str(S/'pilot.py')]
common=['--library',str(L),'--clip','cc4365b8/000152_002709','--window','4','809']
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='egl',DEXGYM_CUBE1_TIME_STRETCH='1',
 DEXGYM_PHYSICS_RUNTIME_OVERLAY='/dev/shm/dexgym-v1f-seed49-runtime312',
 DEXGYM_CUBE1_RESPONSE='r17',DEXGYM_ABD_LIMITS='0.31,0.2',DEXGYM_ARM_LIMITS='0.22,0.85,0.1')
# Stage 1 gets privileged object measurements, no image noise simulator.
for k in ['DEXGYM_CAMERA_OBS','DEXGYM_EVAL_ARM']:env.pop(k,None)
def check(root,profile):
 p=root/profile
 report=json.loads((p/'rsi_qualification.json').read_text())
 a=json.loads((p/'reference_audit.json').read_text())
 assert a['window']==[4,809] and a['source_frame_range']==[154,635] and a.get('profile','raw')==profile
 for k in ['native','warp']:
  z=report[k]
  assert z['status']=='PASS' and z['reference_sha256']==a['reference_sha256'] and z['rows'][0]['eligible']
  print(profile,k,sum(int(x['eligible']) for x in z['rows']),a['frame_count'],flush=True)
 return str(p/'rsi_qualification.json')
def start(cmd,log):
 print(log.name,flush=True)
 with open(log,'x') as f:
  return subprocess.Popen(cmd,cwd=W,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
def prune_replays(out,job):
 """Keep only the replay archive the latest checkpoint points to (each is ~6.5 GB); learner and actor files stay."""
 pointer=out/'latest_checkpoint.json'
 while True:
  done=job.poll() is not None
  try:
   keep=json.loads(pointer.read_text())['replay']['file'] if pointer.exists() else None
  except (ValueError,KeyError):keep=None
  if keep:
   for f in out.glob('checkpoint_*.replay.pt.zst'):
    if f.name!=keep and f.name<keep:
     print('PRUNE',f.name,flush=True);f.unlink()
  if done:return
  time.sleep(60)
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('root',type=Path)
 parser.add_argument('mode',choices=['qualify','run'])
 parser.add_argument('--name',default='teacher01')
 parser.add_argument('--teacher',action='store_true',
  help='teacher02: random command-sequence pool, privileged observation, r12 randomization ramp, robustness evals')
 parser.add_argument('--teacher03',action='store_true',
  help='teacher02 plus the real-arm model ramp, a graded penetration cost, a reset focus on source samples 540-620, '
       'the paired feedback check at each milestone, and pruning of all but the newest replay archive')
 parser.add_argument('--iterations',type=int,default=6000)
 args=parser.parse_args()
 args.teacher|=args.teacher03
 root=args.root.resolve();root.mkdir(exist_ok=True,parents=True)
 if args.mode=='qualify':
  for p in ('raw','train','check'):
   if not (root/p/'rsi_qualification.json').exists():
    job=start(base+['qualify',p]+common+['--output',str(root/p)],root/(p+'.log'))
    if job.wait():raise RuntimeError(p+' qualification')
   check(root,p)
  return
 name=args.name
 out=root/name
 assert name.isidentifier()
 steps=args.iterations
 intervals=list(map(str,range(500,steps+1,500)))
 profile='pool' if args.teacher else 'train'
 q=check(root,profile)
 if args.teacher:
  # Privileged Teacher layout (surface distances, rate command, randomization factors) in every process.
  env['DEXGYM_TEACHER_OBS']='1'
 evaluation=check(root,'train')
 if args.mode=='run':
  check(root,'raw')
  assert not out.exists()
  cfg=['--object','cube1','--output',str(out),'--qualification',q,'--seed','49',
       '--iterations',str(steps),'--evaluation-interval','500','--external-evaluation',
       '--wm-updates','10','--wm-batch','2048','--finger-contact-weight','0.15',
       '--finger-contact-min','3','--finger-contact-threshold-mm','10','--rotation-recovery','0.15','60',
       '--smoothness-scale','10','--action-ema-alpha','0.3','--wrist-ema-alpha','0.2','--tf32-matmul',
       '--adaptive-reset-fraction','0.5','--object-smoothness','0.15','1.0','0.03','--wm-cuda-graph','--wm-small-matmul']
  if args.teacher:cfg+=['--robustness-ramp','500','2500']
  if args.teacher03:
   # Arm lag and speed caps ramp in with the sensing model, to the deploy suite's arm_scale 1 by iteration 2500.
   # Penetration cost 0.06 at 3 mm rising to 0.3 at 5 mm (training reward ~1.1 per control; evaluation unchanged).
   # 20% of resets start in source samples 540-620 (the fragile 1230-1300 stretch of the 'train' sequence).
   cfg+=['--arm-ramp','500','2500','--penetration-penalty','0.06','0.3','--reset-focus-source','540','620','0.2']
  job=start(base+['train',profile]+common+cfg,root/(name+'.log'))
  receipt=dict(pid=job.pid,args=cfg,epoch=time.time(),profile=profile,source='cc4365b8/000154_000635',
     environment={k:v for k,v in env.items() if k.startswith('DEXGYM_') and k in ('DEXGYM_CUBE1_RESPONSE','DEXGYM_ABD_LIMITS','DEXGYM_ARM_LIMITS','DEXGYM_PHYSICS_RUNTIME_OVERLAY','DEXGYM_CUBE1_TIME_STRETCH','DEXGYM_TEACHER_OBS')})
  (root/(name+'.json')).write_text(json.dumps(receipt,indent=2))
  # Milestones are evaluated on the fixed 'train' profile from frame 0; the teacher adds the multi-start and
  # perturbed-start suite (clean) and the deploy suite (full sensing model, friction x mass corners).
  # The 1698-control 'train' profile at stride 50 gives a suite about the size of the earlier 59-case one.
  extra=['--robustness','--deploy','--robustness-stride','50','--robustness-workers','10'] if args.teacher else []
  watch=start(base+['evaluate','train']+common+['--qualification',evaluation,'--run',str(out),'--pid',str(job.pid),'--iterations']+intervals+extra,root/(name+'.eval.log'))
  if args.teacher:
   # Same-prefix intent probes plus the 'check' and held-out random command sequences, to the end.
   intent=start(['bash',str(H),str(S/'intent.py'),str(root),'--name',name,'--watch'],root/(name+'.intent.log'))
   print('INTENT',intent.pid,flush=True)
  if args.teacher03:
   # Paired feedback check (CPU, low priority): primary screen every 500, plus the held-out cases at the late points.
   fenv=dict(env,CUDA_VISIBLE_DEVICES='')
   with open(root/(name+'.feedback.log'),'x') as f:
    fb=subprocess.Popen(['nice','-n','12','bash',str(H),str(S/'feedback.py'),str(out),'--watch','--pid',str(job.pid),
                         '--iterations',str(steps),'--workers','12'],cwd=W,env=fenv,stdin=subprocess.DEVNULL,
                        stdout=f,stderr=subprocess.STDOUT)
   print('FEEDBACK',fb.pid,flush=True)
   threading.Thread(target=prune_replays,args=(out,job),daemon=True).start()
  print('TRAIN',job.pid,'EVAL',watch.pid,flush=True)
  status=job.wait()
  (root/(name+'.train.exit')).write_text(str(status))
  print('TRAIN EXIT',status,flush=True)
  ev=watch.wait()
  print('EVAL EXIT',ev,flush=True)
  sys.exit(status or ev)
if __name__=='__main__':main()

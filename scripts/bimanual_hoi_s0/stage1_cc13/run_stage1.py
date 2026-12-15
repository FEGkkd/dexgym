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
def start(cmd,log,environment=None):
 print(log.name,flush=True)
 with open(log,'x') as f:
  return subprocess.Popen(cmd,cwd=W,env=environment or env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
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
 parser.add_argument('--teacher04',action='store_true',
  help='teacher03 recipe warm-started from teacher03/checkpoint_05500.pt (ramps already at full strength) with a '
       'heavier penetration cost; clean, frame-0, intent and feedback evaluations carry the real-arm model')
 parser.add_argument('--iterations',type=int,default=6000)
 parser.add_argument('--smoke',type=int,metavar='ITERS',help='teacher04: stop after this many iterations, no evaluation')
 args=parser.parse_args()
 args.teacher03|=args.teacher04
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
 first=500
 if args.teacher04:
  # Warm start: the learner continues its iteration count (5500); milestones every 500 after it.
  warm=root/'teacher03/checkpoint_05500.pt'
  assert warm.is_file()
  first=6000;steps=5500+args.iterations
 intervals=list(map(str,range(first,steps+1,500)))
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
   pen=['0.06','0.3']
   if args.teacher04:
    # Penetration with the arm model is short and scattered (peaks 3-4 mm, runs of 1-3 controls): a steeper graded
    # cost, 0 at 2 mm, 0.1 at 3 mm, 1.0 at 5 mm (about the whole per-control reward). Same ramps; at iteration 5500
    # they are at full strength (sensing scale 1, arm_scale 1).
    pen=['0.1','1.0']
    cfg+=['--warm-start',str(warm)]
    if args.smoke:cfg+=['--stop-after',str(5500+args.smoke)]
   cfg+=['--arm-ramp','500','2500','--penetration-penalty',*pen,'--reset-focus-source','540','620','0.2']
  job=start(base+['train',profile]+common+cfg,root/(name+'.log'))
  receipt=dict(pid=job.pid,args=cfg,epoch=time.time(),profile=profile,source='cc4365b8/000154_000635',
     environment={k:v for k,v in env.items() if k.startswith('DEXGYM_') and k in ('DEXGYM_CUBE1_RESPONSE','DEXGYM_ABD_LIMITS','DEXGYM_ARM_LIMITS','DEXGYM_PHYSICS_RUNTIME_OVERLAY','DEXGYM_CUBE1_TIME_STRETCH','DEXGYM_TEACHER_OBS')})
  (root/(name+'.json')).write_text(json.dumps(receipt,indent=2))
  # Milestones are evaluated on the fixed 'train' profile from frame 0; the teacher adds the multi-start and
  # perturbed-start suite (clean) and the deploy suite (full sensing model, friction x mass corners).
  # The 1698-control 'train' profile at stride 50 gives a suite about the size of the earlier 59-case one.
  extra=['--robustness','--deploy','--robustness-stride','50','--robustness-workers','10'] if args.teacher else []
  if args.smoke:
   print('TRAIN',job.pid,'(smoke, no evaluation)',flush=True)
   status=job.wait();print('TRAIN EXIT',status,flush=True);sys.exit(status)
  # teacher04: every evaluation except the deploy suite (which sets its own sensing and arm) runs with the real-arm
  # model at arm_scale 1 and sensing scale 0. Training never sees DEXGYM_EVAL_ARM.
  eenv=dict(env,DEXGYM_EVAL_ARM='1') if args.teacher04 else env
  watch=start(base+['evaluate','train']+common+['--qualification',evaluation,'--run',str(out),'--pid',str(job.pid),'--iterations']+intervals+extra,root/(name+'.eval.log'),eenv)
  if args.teacher:
   # Same-prefix intent probes plus the 'check' and held-out random command sequences, to the end.
   intent=start(['bash',str(H),str(S/'intent.py'),str(root),'--name',name,'--watch','--first',str(first),'--last',str(steps)],
                root/(name+'.intent.log'),eenv)
   print('INTENT',intent.pid,flush=True)
  if args.teacher03:
   # Paired feedback check (CPU, low priority): primary screen every 500, plus the held-out cases at the late points.
   fenv=dict(eenv,CUDA_VISIBLE_DEVICES='')
   full=['--full',*intervals[1::2],intervals[-1]] if args.teacher04 else []
   with open(root/(name+'.feedback.log'),'x') as f:
    fb=subprocess.Popen(['nice','-n','12','bash',str(H),str(S/'feedback.py'),str(out),'--watch','--pid',str(job.pid),
                         '--iterations',str(steps),'--first',str(first),'--workers','12',*full],cwd=W,env=fenv,stdin=subprocess.DEVNULL,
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

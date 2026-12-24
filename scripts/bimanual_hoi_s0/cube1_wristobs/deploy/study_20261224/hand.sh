# hand-over: robot commands and robot block path (runs G and H of 2026-12-24) until 5, 7 or 7.8 s, then the policy itself with the simulated block free: does it get into the same trouble from the state the robot was in?
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; D=$S/deploy; P=/DATA/dexgym/venv/bin/python; A=artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt; B=artifacts/cube_new1/deploy/new1_s_39000_low.npz
C=$(env LITTLE=0.06,15 $P - "$B" <<'P'
import json,os,sys,numpy as np; sys.path.insert(0,'scripts/bimanual_hoi_s0/cube1_wristobs/deploy'); import gap_draw as g
H='/DATA/dexgym/wristobs/tmp/rep2/'; S=json.load(open(H+'starts.json')); J=[]
for t in (250,350,390):
    for i in range(8):
        for r,x in S.items(): J.append(dict(g.robot(np.random.default_rng([77,i]),False),noise=0,cal_mm=0,cal_deg=0,vel=30,slow='fit',bundle=sys.argv[1],until=650,name=f'p{t}_{i}_{r}',seed=900+i,start=x,replay=H+r+'.npy',replay_until=t,pull=[H+r+'_cube.npy',2,t],skin=[.1,3]))
print(json.dumps(J))
P
)
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 2; done
rm -f ../logs/hand.done; PART=stick CARD=1 bash $S/sim2sim/run.sh ../deploy/check_sim.py $A $B artifacts/cube_new1/sim2sim/hand1 8 "$C" > ../logs/hand.log 2>&1; echo done > ../logs/hand.done

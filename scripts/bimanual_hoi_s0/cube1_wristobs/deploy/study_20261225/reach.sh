# reach.sh: does a right middle/ring/little finger that reaches the block less, or a right hand 4 mm further in, show the two robot events (right end lifted at 7.8 s, second turn >25 deg late)? 24 fitted hands, fc46000
cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; T=reach46
/DATA/dexgym/venv/bin/python - <<'E2'
import json,copy,numpy as np
J=[j for j in json.load(open("why/my_mjw_kc_06000_fc_46000_s_39000_x_41000_h1_41000.json")) if j["name"].startswith("fc_46000__")][:24]; b=np.tile([1,0,1,1],10); print("hands",len(J),{k:(v if len(str(v))<90 else str(v)[:90]) for k,v in J[0].items()}); O=[]
def z(j): return np.array(j["zero"],float) if np.ndim(j.get("zero")) else float(j.get("zero") or 0)*b
for j in J:
    n=j["name"].split("__")[1]
    for v,(f,deg,mm) in dict(ring4=((3,4),-4,0),ring8=((3,4),-8,0),mid4=((2,3,4),-4,0),in4=((),0,-4)).items():
        k=copy.deepcopy(j); k["name"]=f"{v}__{n}"; q=z(j)
        for i in f: q[20+4*i:24+4*i]+=deg*np.array([1,0,1,1])
        k["zero"]=q.tolist()
        if mm: a=np.array(k.get("arm_mm") or np.zeros((2,3)),float); a[1,0]+=mm; k["arm_mm"]=a.tolist()
        O.append(k)
json.dump(O,open("why/reach46.json","w")); print(len(O))
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo); date +%T
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/why/reach46.json > ../logs/$T.log 2>&1 ); date +%T; echo done > ../logs/reach46.done

# mid4k.sh: 24 fitted hands whose right middle, ring and little finger reach 4 deg less (shows the robot's slow second turn), for the from-zero candidates against fc46000 (reach46)
cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; T=mid4k
/DATA/dexgym/venv/bin/python - <<'E2'
import json,copy
J=[j for j in json.load(open("why/reach46.json")) if j["name"].startswith("mid4__")]; O=[]
for p in ("k4_17000","k4_19000","k4_15000"):
    for j in J: k=copy.deepcopy(j); k["name"]=p+"__"+j["name"].split("__")[1]; k["bundle"]=j["bundle"].replace("new1_fc_46000","new1_"+p); assert k["bundle"]!=j["bundle"]; O.append(k)
json.dump(O,open("why/mid4k.json","w")); print(len(O),O[0]["bundle"])
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo); date +%T
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/why/mid4k.json > ../logs/$T.log 2>&1 ); date +%T; echo done > ../logs/mid4k.done

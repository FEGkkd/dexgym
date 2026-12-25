# mjexam.sh HANDS N POLICY...: the two-arm exam (MuJoCo, real inference code) on the first N of the hands fitted for that simulation; prints finished and lost per policy
cd /DATA/dexgym/wristobs/tmp/ruler; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; LP=$1; H=$2; N=$3; shift 3; export LP; P="nice -n 5 /DATA/dexgym/venv/bin/python -W ignore"; T=my_${H}lp${LP}_$(echo "$*" | tr " " "_" | cut -c1-60); C=/DATA/dexgym/wristobs/tmp/why/$T.json; S=scripts/bimanual_hoi_s0/cube1_wristobs
$P - $H $N $C "$@" <<"E2"
import sys, json, numpy as np, eki_mjn as M; h = dict(np.load(M.W+sys.argv[1]+"_hands.npz")); J = M.cases(h, sys.argv[4:], range(int(sys.argv[2])))
for j in J:
    if j["name"].split("__")[0] in ("b_12000", "b_15000", "f_19000", "g_20000", "g_21000"): j.pop("correct")   # ran on the robot without the corrections
import os
for j in J: j["seed"] += 3000; j["lowpass"] = float(os.environ["LP"])
json.dump(J, open(sys.argv[3], "w"))
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_lp.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J $C > ../logs/$T.log 2>&1 )
python3 - $T <<"E2"
import json, sys, collections; R = [json.loads(l) for l in open(f"/DATA/dexgym/wristobs/logs/{sys.argv[1]}.log", errors="ignore") if l.startswith("{") and '"result"' in l]; G = collections.defaultdict(list)
for r in R: G[r["name"].split("__")[0]].append(r)
for k, v in G.items(): print("two-arm %-10s %d / %d" % (k, sum(r["result"] == "end" for r in v), len(v)), "lost at s", sorted(round(r["ran_s"], 1) for r in v if r["result"] != "end"))
E2

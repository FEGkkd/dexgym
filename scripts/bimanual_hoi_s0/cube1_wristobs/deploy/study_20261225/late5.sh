# late5.sh: does a right little (and middle) finger that is late at 7.2-7.7 s make the right end lift, as in robot runs 5 and 6? 24 fitted hands, fc46000; joints held short of the command for a while
cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; T=late5
/DATA/dexgym/venv/bin/python - <<'E2'
import json,copy
J=[j for j in json.load(open("why/my_mjw_kc_06000_fc_46000_s_39000_x_41000_h1_41000.json")) if j["name"].startswith("fc_46000__")][:24]; O=[]
V=dict(lit=[362,386,{"36":-15,"38":-8}],litmid=[362,386,{"36":-15,"38":-8,"28":-15,"30":-8}],litlong=[362,410,{"36":-15,"38":-8,"28":-15,"30":-8}])
for v,h in V.items():
    for j in J: k=copy.deepcopy(j); k["name"]=v+"__"+j["name"].split("__")[1]; k["hold"]=h; O.append(k)
json.dump(O,open("why/late5.json","w")); print(len(O))
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo); date +%T
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/why/late5.json > ../logs/$T.log 2>&1 ); date +%T; echo done > ../logs/late5.done

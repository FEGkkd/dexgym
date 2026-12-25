# mid4x.sh POLICY: 24 fitted hands whose right middle, ring and little finger reach 4 deg less (the robot's slow second turn): finished, share late in the second turn
cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; X=$1; T=mid4_$X
python3 - $X $T <<'E2'
import json,sys; X,T=sys.argv[1:]; J=[j for j in json.load(open("why/reach46.json")) if j["name"].startswith("mid4__")]
for j in J: j["name"]=X+"__"+j["name"].split("__")[1]; j["bundle"]=j["bundle"].replace("new1_fc_46000","new1_"+X)
json.dump(J,open(f"why/{T}.json","w"))
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/why/$T.json > ../logs/$T.log 2>&1 )
cd m2; sed -e "s/reach46/$T/g; s/(\"ring4\",\"ring8\",\"mid4\",\"in4\")/(\"$X\",)/" reach46.py > $T.py; /DATA/dexgym/venv/bin/python -W ignore $T.py | grep "$X:"; rm $T.py

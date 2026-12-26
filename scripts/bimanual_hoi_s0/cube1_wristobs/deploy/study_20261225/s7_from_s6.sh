# s7_from_s6.sh NAME...: third edition of the exam for policies that took the second: only the group main has changed, the other five groups are the same cases with the same seeds and are linked
cd /DATA/dexgym/wristobs/tmp; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1 TAG=s7 SEED=0; X=/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim; S=scripts/bimanual_hoi_s0/cube1_wristobs; P="/DATA/dexgym/venv/bin/python -W ignore"; echo 1000 > /proc/self/oom_score_adj
for N in "$@"; do $P m2/set5.py make $N > /dev/null || exit 1; TAG=s6x $P m2/set5.py make $N > /dev/null
$P - $N <<'PY' || exit 1
import json,sys; p=sys.argv[1]; W="/DATA/dexgym/wristobs/tmp/why/"; a,b=(json.load(open(W+f"{t}_{p}.json")) for t in ("s7","s6x")); o=lambda L:[j for j in L if not j["name"].startswith("main_")]
assert o(a)==o(b) and len(o(a))==159; json.dump([j for j in a if j["name"].startswith("main_")],open(W+f"s7m_{p}.json","w"))
PY
mkdir -p $X/s7_$N; for d in $X/s6_$N/{slip,old,wide,slick,short}_*; do ln -sfn $d $X/s7_$N/$(basename $d); done; rm why/s6x_$N.json
( cd ../code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/s7_$N $J ../tmp/why/s7m_$N.json > ../logs/s7_$N.log 2>&1 )
echo "$(date +%H:%M) $(cd m2; nice -n 5 $P set5.py sum $N | tail -1)"; done

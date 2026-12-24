# sim_a.sh TAG GRIP SEED0 NSEEDS CASES.py name='{json}' ...: MuJoCo exam robots; own case file and check program in tmp/m2/a; results in sim2sim/TAG
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; P=/DATA/dexgym/venv/bin/python; T=$1; G=$2; Z=$3; N=$4; K=$5; shift 5
B=artifacts/cube_new1/deploy/new1_s_39000_low.npz; C=/DATA/dexgym/wristobs/tmp/m2/a/$T.json; $P $K $C 0 $G $Z $N "$@" || exit 1
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 1; done
J=$(awk '/MemAvailable/{j=int(($2/1024-2900)/250); if(j>13)j=13; print (j<2?2:j)}' /proc/meminfo); rm -f ../logs/$T.done; t=$(date +%s)
PART=stick CARD=1 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/why/check_sim_why.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt $B artifacts/cube_new1/sim2sim/$T $J $C > ../logs/$T.log 2>&1; echo done > ../logs/$T.done; echo "$T $(( $(date +%s)-t )) s $J workers"

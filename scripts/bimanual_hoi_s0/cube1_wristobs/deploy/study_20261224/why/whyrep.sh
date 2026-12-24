# whysim.sh TAG BUNDLE.npz UNTIL GRIP SEED0 NSEEDS name='{json}' ...: the exam's robots with BUNDLE, cases from tmp/sink/cases.py ("hold" possible); result in sim2sim/TAG
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; P=/DATA/dexgym/venv/bin/python; T=$1; B=$2; shift 2
C=/DATA/dexgym/wristobs/tmp/why/$T.json; $P ../tmp/why/cases_why.py $C "$@" || exit 1
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 1; done
J=$(awk '/MemAvailable/{j=int(($2/1024-2900)/250); if(j>13)j=13; print (j<2?2:j)}' /proc/meminfo); date +%T; rm -f ../logs/$T.done
PART=stick CARD=1 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt $B artifacts/cube_new1/sim2sim/$T $J $C > ../logs/$T.log 2>&1; date +%T; echo done > ../logs/$T.done

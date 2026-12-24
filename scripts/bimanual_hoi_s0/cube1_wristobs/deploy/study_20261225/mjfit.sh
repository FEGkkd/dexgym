# mjfit.sh HANDS FIRST N BUNDLE...: the two-arm exam on fitted hands; results sim2sim/mf_HANDS_BUNDLE_FIRST
cd /DATA/dexgym/wristobs/tmp/why; H=$1; O=$2; N=$3; shift 3
echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; P=/DATA/dexgym/venv/bin/python
for B in "$@"; do T=mf_${H}_${B}_$O; C=/DATA/dexgym/wristobs/tmp/why/$T.json; cd /DATA/dexgym/wristobs/code; $P ../tmp/ruler/cases_fit.py ../tmp/m2/c/${H}_hands.npz $N artifacts/cube_new1/deploy/new1_${B}_low.npz $C $O || exit 1
 exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk "/MemAvailable/{j=int((\$2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}" /proc/meminfo)
 PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_${B}_low.npz artifacts/cube_new1/sim2sim/$T $J $C > ../logs/$T.log 2>&1; echo done > ../logs/$T.done; done

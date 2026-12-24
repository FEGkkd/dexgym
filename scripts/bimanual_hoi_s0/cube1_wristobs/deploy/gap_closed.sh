# a policy flying itself under the gaps, on the training machine: [RUN=new1_g ITER=21000] [GAPS=file GROUPS=real,hard] gap_closed.sh TAG SEEDS; then gap_closed_sum.py TAG
echo 1000 > /proc/self/oom_score_adj
cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; P=/DATA/dexgym/venv/bin/python; S=scripts/bimanual_hoi_s0/cube1_wristobs; R=${RUN:-new1_g}; I=${ITER:-21000}
while [ ! -s artifacts/cube_new1/runs/$R/checkpoint_$I.actor.pt ]; do sleep 15; done; sleep 5
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 3; done
A=artifacts/cube_new1/runs/$R/checkpoint_$I.actor.pt; B=artifacts/cube_new1/deploy/${R}_${I}_low.npz
[ -s $B ] || CARD=1 bash $S/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz $A $B > /dev/null 2>&1
C=$($P $S/deploy/gap_draw.py closed $B $2)
J=$(awk -v n=$(nproc --all) '/MemAvailable/{j=int(($2/1024-1500-1400)/250); m=n-3; if(m>13)m=13; if(j>m)j=m; print (j<2?2:j)}' /proc/meminfo)   # 1.4 GB for the shared model, up to 0.25 GB per worker, 1.5 GB in reserve; 3 cores for the trainings
rm -f ../logs/$1.done; PART=stick CARD=1 bash $S/sim2sim/run.sh ../deploy/check_sim.py $A $B artifacts/cube_new1/sim2sim/$1 $J "$C" > ../logs/$1.log 2>&1; echo done > ../logs/$1.done

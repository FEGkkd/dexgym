# watch_use.sh RUN ITER...: does the policy look at the object's points?  For each checkpoint, as soon as it is there: package it and measure on recorded robot observations how much
# the actions change when the points' numbers are held at their mean (study_20261225/points_used.py), beside the same for the object's pose.  CPU, a few seconds.  Results: logs/use_RUN.log
cd /DATA/dexgym/wristobs; R=${1:?run}; shift; D=code/artifacts/cube_new1/runs/new1_$R; S=scripts/bimanual_hoi_s0/cube1_wristobs; echo 1000 > /proc/self/oom_score_adj
for K in "$@"; do F=$(printf %05d $K); A=$D/checkpoint_$F.actor.pt; L=artifacts/cube_new1/deploy/use_${R}_$F.npz
 until [ -s $A ]; do sleep 10; pgrep -f "v1g_trai[n].*new1_$R " > /dev/null || { sleep 60; [ -s $A ] || { echo "training gone before $F"; exit 1; }; }; done; sleep 5
 (cd code; bash $S/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz ${A#code/} $L > ../logs/export_use_$R.log 2>&1)
 date +%H:%M; OPENBLAS_NUM_THREADS=2 nice -n 5 /DATA/dexgym/venv/bin/python -W ignore code/$S/deploy/study_20261225/points_used.py code/$L; done

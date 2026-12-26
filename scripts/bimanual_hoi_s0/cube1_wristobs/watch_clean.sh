# watch_clean.sh RUN ITER...: the fixed exam (set5.sh, 207 runs, about 8 min) for the policy AND its running average (RUNa_ITER) of these checkpoints, in this order, as soon as they are there.
# Without the exam on the card, which would slow the training down.  Results: logs/watch_RUN.log; bar3.py compares them with fc_46000.
cd /DATA/dexgym/wristobs; R=${1:?run}; shift; D=code/artifacts/cube_new1/runs/new1_$R; S=scripts/bimanual_hoi_s0/cube1_wristobs; echo 1000 > /proc/self/oom_score_adj
alive() { pgrep -f "v1g_trai[n].*new1_$R " > /dev/null; }
for K in "$@"; do F=$(printf %05d $K); A=$D/checkpoint_$F
 until [ -s $A.actor.pt ] && [ -s $A.averaged.actor.pt ]; do sleep 10; alive || { sleep 90; [ -s $A.averaged.actor.pt ] || alive || { echo "training gone before $F"; exit 1; }; }; done; sleep 5
 for X in "${R}_$F $A.actor.pt" "${R}a_$F $A.averaged.actor.pt"; do set -- $X; L=artifacts/cube_new1/deploy/new1_$1_low.npz
  (cd code; [ -s $L ] || bash $S/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz ${2#code/} $L > ../logs/export_$1.log 2>&1)
  [ -s code/$L ] && bash tmp/set5.sh $1 || echo "$(date +%H:%M) no package for $1, see logs/export_$1.log"; done; done; echo "$(date +%H:%M) all done"

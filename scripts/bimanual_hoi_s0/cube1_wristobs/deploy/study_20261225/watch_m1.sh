# watch_m1.sh RUN: exams for the slowed clip (17.3 s): 256 fitted hands on the GPU, robot package, two-arm exam on mjs (47) and mjw (64) with the real inference code, arm margin
cd /DATA/dexgym/wristobs; R=$1; D=code/artifacts/cube_new1/runs/new1_$R; echo 1000 > /proc/self/oom_score_adj
for K in $(seq ${FIRST:-23000} 1000 40000); do F=$(printf %05d $K); A=$D/checkpoint_$F.actor.pt; until [ -s $A ]; do sleep 10; pgrep -f "v1g_trai[n].*new1_$R " >/dev/null || { sleep 60; [ -s $A ] || { echo "training gone"; exit; }; }; done; sleep 5
 bash tmp/exam_m1.sh $R $K; done

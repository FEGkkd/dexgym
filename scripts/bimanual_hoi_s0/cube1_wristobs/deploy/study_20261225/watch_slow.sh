# watch_slow.sh RUN FIRST: exams of every 1000th checkpoint of a slowed-clip training: exam_m1.sh (gpu, mjs 47, mjw 64, arm, track) + short fingers (b6.sh) + where the fingers touch
cd /DATA/dexgym/wristobs; R=$1; D=code/artifacts/cube_new1/runs/new1_$R; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1
for K in $(seq ${2:?first} 1000 90000); do F=$(printf %05d $K); A=$D/checkpoint_$F.actor.pt; until [ -s $A ]; do sleep 10; pgrep -f "v1g_trai[n].*new1_$R " >/dev/null || { sleep 90; [ -s $A ] || pgrep -f "v1g_trai[n].*new1_$R " >/dev/null || { echo "training gone"; exit; }; }; done; sleep 5
 bash tmp/exam_m1.sh $R $K; N=${R}_$F; bash tmp/b6.sh $N
 (cd tmp/m2; P="nice -n 5 /DATA/dexgym/venv/bin/python -W ignore"; $P edge.py $N sim:my_mjs_$N/$N > /dev/null; echo "$(date +%H:%M) touch $($P edgesum.py edge_$N.npz | grep "n .* | " | head -1)"); done

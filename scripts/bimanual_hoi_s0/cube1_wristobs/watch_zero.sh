# watch_zero.sh RUN FIRST: from checkpoint FIRST on every 1000th one is exported and takes the fixed exam set (set5.sh; the bar is fc_46000 on the same set) and the GPU exam of 256
cd /DATA/dexgym/wristobs; R=$1; D=code/artifacts/cube_new1/runs/new1_$R; S=scripts/bimanual_hoi_s0/cube1_wristobs; echo 1000 > /proc/self/oom_score_adj
for K in $(seq ${2:?first} 1000 60000); do F=$(printf %05d $K); A=$D/checkpoint_$F.actor.pt; until [ -s $A ]; do sleep 10; pgrep -f "v1g_trai[n].*new1_$R " >/dev/null || { sleep 90; [ -s $A ] || pgrep -f "v1g_trai[n].*new1_$R " >/dev/null || { echo "training gone"; exit; }; }; done; sleep 5; T=ex_${R}_$F
 python3 -c "import json; json.dump({'m':256,'seed':400,'hands':'ke3_hands.npz','start':[0,6,0,8],'groups':[{'name':'$R$F','nets':[[0,'${R}_$F']]}]},open('tmp/m2/c/$T.json','w'))"
 (cd tmp/m2/c; NEED=6500 XV="DEXGYM_FINGER_ROOM=${ROOM:-2} DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5" ARENA=2.5 CARD=0 RUN=${GRUN:-new1_n1} bash croll4.sh $T); echo "$(date +%H:%M) gpu $(grep "| lost" tmp/m2/c/$T.log | cut -c1-170)"
 L=artifacts/cube_new1/deploy/new1_${R}_${F}_low.npz; (cd code; [ -s $L ] || bash $S/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz artifacts/cube_new1/runs/new1_$R/checkpoint_$F.actor.pt $L > ../logs/${R}_export_$F.log 2>&1)
 bash tmp/set5.sh ${R}_$F; done

# watch_k1.sh RUN [HANDS]: every new checkpoint of RUN on the hands fitted to the robot (256, whole clip, the block placed as on the robot); then the network is exported and, once MJHANDS exist, takes the two-arm exam on them (64 hands). Small enough for the card beside the training.
cd /DATA/dexgym/wristobs; R=$1; H=${2:-ke3_hands.npz}; D=code/artifacts/cube_new1/runs/new1_$R; S=scripts/bimanual_hoi_s0/cube1_wristobs; echo "$R on $H"; echo 1000 > /proc/self/oom_score_adj
for K in $(seq ${FIRST:-2000} 1000 30000); do F=$(printf %05d $K); A=$D/checkpoint_$F.actor.pt; until [ -s $A ]; do sleep 10; pgrep -f "v1g_trai[n].*runs/new1_$R " >/dev/null || { sleep 60; [ -s $A ] || { echo "training gone"; exit; }; }; done; sleep 5
 T=ex_${R}_$F; python3 -c "import json; json.dump({'m':256,'seed':400,'hands':'$H','start':[0,6,0,8],'groups':[{'name':'$R$F','nets':[[0,'${R}_$F']]}]},open('tmp/m2/c/$T.json','w'))"
 (cd tmp/m2/c; NEED=6500 XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5" ARENA=2.5 CARD=0 bash croll4.sh $T); echo "$(date +%H:%M) $(grep "| lost" tmp/m2/c/$T.log | cut -c1-170)"
 L=artifacts/cube_new1/deploy/new1_${R}_${F}_low.npz; (cd code; [ -s $L ] || bash $S/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz artifacts/cube_new1/runs/new1_$R/checkpoint_$F.actor.pt $L > ../logs/${R}_export_$F.log 2>&1)
 M=$(cat tmp/ruler/mj_hands.txt 2>/dev/null); [ -n "$M" ] && [ $K -ge 5000 ] && echo "$(date +%H:%M) $(bash tmp/ruler/mjexam.sh $M 64 ${R}_$F)"
done

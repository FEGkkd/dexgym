# watch_k1.sh RUN: every new checkpoint of RUN on the hands fitted to the robot (256, whole clip, the block placed as on the robot) and from 8000 on the two-arm exam (friction 0.7 and 1, 32 each)
cd /DATA/dexgym/wristobs; R=$1; H=${2:-$(ls -t tmp/m2/c/ke?_hands.npz | head -1 | xargs basename)}; D=code/artifacts/cube_new1/runs/new1_$R; echo "$R on $H"
for K in $(seq 2000 1000 30000); do F=$(printf %05d $K); until [ -s $D/checkpoint_$F.actor.pt ]; do sleep 10; pgrep -f "v1g_trai[n].*runs/new1_$R " >/dev/null || { sleep 30; [ -s $D/checkpoint_$F.actor.pt ] || { echo "training gone"; exit; }; }; done; sleep 5
 T=ex_${R}_$F; python3 -c "import json; json.dump({'m':256,'seed':400,'hands':'$H','start':[0,6,0,8],'groups':[{'name':'$R$F','nets':[[0,'${R}_$F']]}]},open('tmp/m2/c/$T.json','w'))"
 (cd tmp/m2/c; XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5" ARENA=6 CARD=0 bash croll4.sh $T); echo "$(date +%H:%M) $(grep "| lost" tmp/m2/c/$T.log | cut -c1-170)"
done

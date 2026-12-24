# robot-like exam for every new checkpoint of new1_fc after its hard tests (same robots as rl_63, rl_64)
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code
for k in 46000 47000 48000 49000 50000; do while [ ! -e ../logs/fc_$k.hard ]; do sleep 10; done
  for s in 63 64; do /DATA/dexgym/venv/bin/python -c "
import json; json.dump({'m':128,'seed':$s,'mu':[.3,.5],'groups':[{'name':'robot-like | fc','nets':[[0,'fc_$k']],'hard':[.75,1],'closer':[1,2],'stiff':[1.1,1.5]}]},open('/DATA/dexgym/wristobs/tmp/m2/c/rl_fc${k}_$s.json','w'))"
  XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3" ARENA=6 CARD=0 bash ../tmp/m2/c/croll2.sh rl_fc${k}_$s; done; echo done > ../logs/rl_fc$k.done; done

# the six robot recordings again in the robot-aligned simulation: 24 draws with strength 0.3-0.8 per finger and the arms' offset; 12 at a time (a longer list does not fit one command line); then gap_cover.py repreal
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs; P=/DATA/dexgym/venv/bin/python; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; rm -f logs/repreal.done
$P $D/gap_draw.py replay 24 2 tmp/repreal.json
$P -c "
import json; d=list(json.load(open('tmp/repreal.json')).items())
for i in (0,1): json.dump(dict(d[12*i:12*i+12]),open(f'tmp/repreal_{i}.json','w'))"
for i in 0 1; do exec 9>tmp/sim.lock; flock 9; W=8 bash tmp/rep.sh repreal_$i tmp/repreal_$i.json > logs/repreal_$i.log 2>&1; exec 9>&-; done; echo done > logs/repreal.done

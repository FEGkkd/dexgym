# the six robot recordings again in the robot-aligned simulation: 24 draws with strength 0.3-0.8 per finger and the arms' offset
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs; P=/DATA/dexgym/venv/bin/python; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy
while [ ! -s logs/real_first.done ]; do sleep 5; done
$P $D/gap_draw.py replay 24 2 tmp/repreal.json; exec 9>tmp/sim.lock; flock 9; W=8 bash tmp/rep.sh repreal tmp/repreal.json > logs/repreal.log 2>&1; echo done > logs/repreal.done

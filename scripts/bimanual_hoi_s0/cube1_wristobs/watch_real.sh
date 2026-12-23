# the robot-aligned test (gap_draw.py groups real and hard, 32 runs each) for every checkpoint (32 runs; the first two also under hard); table in logs/new1_real.txt
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python
one() { [ -s logs/aligned_$1_$2.done ] && return; env RUN=$1 ITER=$2 GROUPS=${3:-real,hard} bash $D/gap_closed.sh aligned_$1_$2 8; { echo "$1 $2"; $P $D/gap_closed_sum.py aligned_$1_$2; } >> logs/new1_real.txt 2>&1; }
one new1_m 24000; one new1_g 21000   # tag aligned_: the tags real_ are older tests
echo 1 > logs/real_first.done
for it in $(seq 25000 1000 41000); do      # every checkpoint, after its 16 fixed runs: 16 runs alone cannot tell 9 from 11
  while [ ! -s logs/gapm_$it.done ]; do sleep 20; done; one new1_m $it real
done

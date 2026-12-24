# new1_v (all three findings, card 1) every 1000 and new1_u (without the last two, card 0) every 2000, the same three exams of 32 runs each: robots with all three at 3 and 2 x friction (exam_robot.sh), and the measured robot at normal friction.
# Results in logs/new1_vu.txt; new1_s@39000 on the same robots first.
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python; R=code/artifacts/cube_new1/runs
exam() { T=""; for g in 3 2; do t=e_$1_$2_x${g}_32; [ -e logs/$t.done ] || bash $D/exam_robot.sh $1 $2 $g 32; T="$T $t"; done
  t=u_$1_$2_x1_24; [ -e logs/$t.done ] || env LITTLE=0.06,15 EXTRA='{"skin":[0.1,3]}' BAND_DEG=11.46 SEED0=24 GRIP=1 RUN=$1 ITER=$2 GROUPS=corr bash $D/gap_closed.sh $t 8
  { echo "$1 $2"; $P tmp/stalls.py $T $t; $P -W ignore tmp/sag_sum.py $T | tail -2 | cut -c1-120; } >> logs/new1_vu.txt 2>&1; echo done > logs/ex_$1_$2.all; }
exam new1_s 39000; exam new1_u 41000
while true; do idle=1
  for k in $(seq 40000 1000 49000); do for r in new1_v new1_u; do [ $r = new1_u ] && [ $((k/1000%2)) = 0 -o $k = 41000 ] && continue
    [ -s $R/$r/checkpoint_$k.actor.pt ] && [ ! -e logs/ex_${r}_$k.all ] && { exam $r $k; idle=0; }; done; done
  [ -e logs/ex_new1_v_49000.all ] && exit; [ $idle = 1 ] && sleep 20; done

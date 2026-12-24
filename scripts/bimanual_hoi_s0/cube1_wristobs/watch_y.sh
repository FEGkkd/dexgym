# exams from 2026-12-24 16:00 on: new1_y (card 0) and new1_v (card 1) every 1000 and averages of checkpoints. Seeds 32 and 48 at 2 and 3 x friction, 24 at 1 x; table.py compares on the same robots.
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; R=code/artifacts/cube_new1/runs
exam() { for g in 3 2; do for s in 48 32; do t=e_$1_$2_x${g}_$s; [ -e logs/$t.done ] || bash $D/exam_robot.sh $1 $2 $g $s; done; done
  t=u_$1_$2_x1_24; [ -e logs/$t.done ] || env LITTLE=0.06,15 EXTRA='{"skin":[0.1,3]}' BAND_DEG=11.46 SEED0=24 GRIP=1 RUN=$1 ITER=$2 GROUPS=corr bash $D/gap_closed.sh $t 8; echo done > logs/ey_$1_$2.all; }
while true; do idle=1
  for c in new1_avgb_42000 $(for k in $(seq 50000 -1000 42000); do echo new1_y_$k; done) $(cat tmp/more_exams.txt 2>/dev/null) $(for k in $(seq 49000 -1000 43000); do echo new1_v_$k; done); do r=${c%_*}; k=${c##*_}
    [ -s $R/$r/checkpoint_$k.actor.pt ] && [ ! -e logs/ey_${r}_$k.all ] && { exam $r $k; idle=0; break; }; done
  [ $idle = 1 ] && sleep 15; done

# exams from 2026-12-24 16:45 on: new1_z (card 0) and new1_zr (card 1) every 1000. Main exams at the real friction: 0.7 x and 1 x, seeds 32 and 40 (chris 16:20: only 0.3 to 0.5); 2 x only once for the record.
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; R=code/artifacts/cube_new1/runs
exam() { for c in "0.7 32" "1 32" "0.7 40" "1 40" "2 32"; do set -- $1 $2 $c; t=e_$1_$2_x$3_$4; [ -e logs/$t.done ] || bash $D/exam_robot.sh $1 $2 $3 $4; done; echo done > logs/ez_$1_$2.all; }
while true; do idle=1
  for c in $(for k in $(seq 50000 -1000 40000); do echo new1_z_$k; done) $(cat tmp/more_exams.txt 2>/dev/null) $(for k in $(seq 45000 -1000 33000); do echo new1_zr_$k; done); do r=${c%_*}; k=${c##*_}
    [ -s $R/$r/checkpoint_$k.actor.pt ] && [ ! -e logs/ez_${r}_$k.all ] && { exam $r $k; idle=0; break; }; done
  [ $idle = 1 ] && sleep 15; done

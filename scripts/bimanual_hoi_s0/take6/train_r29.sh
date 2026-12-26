# take6_r29_spread: on from take6_r28_wide at 24000 to 28000 (chris 2026-12-26 21:01: "那就暂停，把这几个全部加进去"): r28's settings and the six ranges still missing for the gaps to the robot, all at once.
#   DEXGYM_SKIN_TIME 0.012-0.025 s (0.02 before), DEXGYM_PALM_SKIN (palms draw the skin of the fingers), DEXGYM_SPREAD_ALL (all 34 springs +-30 %, +-4 deg; 12 before),
#   DEXGYM_SIDE_ZERO 4 deg (sideways joints' zero error, 0 before), JOINT_FRICTION up to 2.7 deg (2.2), DEXGYM_BLOCK_COM 2 mm per axis (0 before; an estimate).
# Everything else as r28, nothing is changed on the way.  nohup setsid bash code/scripts/bimanual_hoi_s0/take6/train_r29.sh > logs/train_r29.log 2>&1 &     Exams: averaged policies in runs/take6_r29_spread_avg.
cd /DATA/dexgym/take6; n=take6_r29_spread; R=code/artifacts/cube_take6/runs; mkdir -p $R/${n}_avg; B=$PWD/code/artifacts/cube_take6/banks/drift_r21_20000.npz; A=$PWD/$R/take6_r27_slip/average_23000.actor.pt; T=$PWD/code/scripts/bimanual_hoi_s0/take6/springs.json
test -s $B && test -s $A && test -s $T && test -s $R/take6_r28_wide/checkpoint_24000.pt || exit 1
( while sleep 20; do [ ! -s $R/$n.args ] || [ -s $R/${n}_avg.args ] || cp $R/$n.args $R/${n}_avg.args; for f in $R/$n/average_*.actor.pt; do [ -s "$f" ] || continue; t=$R/${n}_avg/checkpoint_${f##*_}; [ -e $t ] || { sleep 3; ln $f $t; }; done; [ -e $R/${n}_avg/checkpoint_28000.actor.pt ] && exit; done ) &
bash tmp/run_train.sh $n 28000 "28000" ROT_LIMIT=35 DEXGYM_PALM_PADS=1 HAND_OFFSET=4,3 FINGER_STIFFNESS=0.3,1.5,0.3,2.6 DEXGYM_SPRING_TABLE=$T GLOVE_MM=0,3 \
  DEXGYM_SKIN_TIME=0.012,0.025 DEXGYM_PALM_SKIN=1 DEXGYM_SPREAD_ALL=1 DEXGYM_SIDE_ZERO=4 DEXGYM_BLOCK_COM=2 \
  DEXGYM_ACTOR_ANCHOR=$A,0.1 DEXGYM_FINGER_PADS=0,8,0,8 DEXGYM_RESET_FOCUS_2=90,170,0.25 BANK=$B BANK_PROB=0.1 FINGER_LAG=0,0.025 JOINT_FRICTION=0.15,2.7 FINGER_SLIP_FREE=0.4 FINGER_SLIP=2,0.1,0.4,0.1,0.6 HAND_REACH=-5,1,0.5 \
  DEXGYM_WRIST_TURN_COST=0.1 FINGER_ROOM=2 DEXGYM_SKIN_DRAW=0.2,1 REF=heldcalm ARCH=hands FROM=take6_r28_wide/checkpoint_24000 WM_FIRST=250 GAP_RAMP=0,1 -- --actor-lr-scale 0.25 --evaluation-interval 500 --reset-focus 650 1636 0.4 --cube1-start-jitter 12 14 0.8

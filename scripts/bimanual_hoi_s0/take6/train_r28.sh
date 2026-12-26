# take6_r28_wide: the frozen settings of 2026-12-26 (chris 20:34: "一次改好吧"), on from take6_r27_slip at 23000 (its averaged policy) for 5000 iterations; nothing is changed on the way.
# Five changes against r27, so that the training covers the hands of the two-arm exam: the palms resist turning like the fingers (0 to 8 mm, before: not at all),
#   mounting angle of the hands up to 3 deg (1), stiffness of the right fingers up to 2.6 (1.5), springs on 34 finger joints (12), glove 0 to 3 mm per side (1 to 3).
# Everything else as r27: slips in 60 % of the episodes, starts at controls 90-170 (25 %) and 650-1636 (40 %), held near the policy it starts from (DEXGYM_ACTOR_ANCHOR .1).
# On the training machine: nohup setsid bash code/scripts/bimanual_hoi_s0/take6/train_r28.sh > logs/train_r28.log 2>&1 &     Exams: averaged policies in runs/take6_r28_wide_avg.
cd /DATA/dexgym/take6; n=take6_r28_wide; R=code/artifacts/cube_take6/runs; mkdir -p $R/${n}_avg $R/take6_r27_from_avg; B=$PWD/code/artifacts/cube_take6/banks/drift_r21_20000.npz; A=$PWD/$R/take6_r27_slip/average_23000.actor.pt; T=$PWD/code/scripts/bimanual_hoi_s0/take6/springs.json
test -s $B && test -s $A && test -s $T || exit 1
[ -s $R/take6_r27_from_avg/checkpoint_23000.pt ] || PYTHONPATH= /DATA/dexgym/venv/bin/python - $R/take6_r27_slip/checkpoint_23000.pt $A $R/take6_r27_from_avg/checkpoint_23000.pt <<'P' || exit 1
import sys, torch
c, a = torch.load(sys.argv[1], map_location="cpu", weights_only=True), torch.load(sys.argv[2], map_location="cpu", weights_only=True)["actor_state_dict"]
old = c["engine"]["modules"]["actor"]; assert old.keys() == a.keys() and all(old[k].shape == a[k].shape and old[k].dtype == a[k].dtype for k in a)
print("actor replaced by its average, largest change of a weight %.4f" % max(float((old[k] - a[k]).abs().max()) for k in a if k.startswith("net"))); c["engine"]["modules"]["actor"] = a; torch.save(c, sys.argv[3])
P
( while sleep 20; do [ ! -s $R/$n.args ] || [ -s $R/${n}_avg.args ] || cp $R/$n.args $R/${n}_avg.args; for f in $R/$n/average_*.actor.pt; do [ -s "$f" ] || continue; t=$R/${n}_avg/checkpoint_${f##*_}; [ -e $t ] || { sleep 3; ln $f $t; }; done; [ -e $R/${n}_avg/checkpoint_28000.actor.pt ] && exit; done ) &
bash tmp/run_train.sh $n 28000 "28000" ROT_LIMIT=35 DEXGYM_PALM_PADS=1 HAND_OFFSET=4,3 FINGER_STIFFNESS=0.3,1.5,0.3,2.6 DEXGYM_SPRING_TABLE=$T GLOVE_MM=0,3 \
  DEXGYM_ACTOR_ANCHOR=$A,0.1 DEXGYM_FINGER_PADS=0,8,0,8 DEXGYM_RESET_FOCUS_2=90,170,0.25 BANK=$B BANK_PROB=0.1 FINGER_LAG=0,0.025 JOINT_FRICTION=0.15,2.2 FINGER_SLIP_FREE=0.4 FINGER_SLIP=2,0.1,0.4,0.1,0.6 HAND_REACH=-5,1,0.5 \
  DEXGYM_WRIST_TURN_COST=0.1 FINGER_ROOM=2 DEXGYM_SKIN_DRAW=0.2,1 REF=heldcalm ARCH=hands FROM=take6_r27_from_avg/checkpoint_23000 WM_FIRST=250 GAP_RAMP=0,1 -- --actor-lr-scale 0.25 --evaluation-interval 500 --reset-focus 650 1636 0.4 --cube1-start-jitter 12 14 0.8

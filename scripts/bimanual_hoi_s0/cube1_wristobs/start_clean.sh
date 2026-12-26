# start_clean.sh NAME [CARD]: ONE CLEAN RUN FROM ZERO with the final settings of new1_k10 (2026-12-26; its policy at 33000 passes the bar, but came out of six runs one after the other).
# What k10 trained with is there from the first iteration, or grows in with the ramps of start_base.sh (pushes 500-4000, arm 1500-4000, hand 2500-5500): the clip with the smoothed wrist path (new1m),
# arm speed cost, finger delay 0 to 0.025 s, joint friction 0.15 to 2.2 deg, momentary slips on faces and edges, finger pads, sensor noise.  No free fingers.
# New against k10: fingers up to 7 deg short instead of 5 and the left index finger with them (the exam's short hands are 6 deg short there, and that group swung between 1 and 22 of 24).
# Learning rate of the actor: full until iteration 20000, then a quarter, as in the line k1 ... k6, k9, k10.
# Compiled policy update and collection, and the running average of the policy beside every checkpoint (from the speed-up thread).
# WARM=... ENTRY=... as in train.sh (e.g. ENTRY=scripts/bimanual_hoi_s0/speedup/check_speedup.py WARM=.../checkpoint_33000.pt WM_ONLY_UNTIL=33000 for the comparison with the original).
cd /DATA/dexgym/wristobs; N=${1:?name}; R=code/artifacts/cube_new1/runs; mkdir -p code/artifacts/cube_new1m/runs; [ ! -e code/artifacts/cube_new1m/runs/new1_$N ] || { echo "new1_$N exists"; exit 3; }
ln -sfn ../../cube_new1m/runs/new1_$N $R/new1_$N; ln -sfn ../../cube_new1m/runs/new1_$N.args $R/new1_$N.args
export TRAJ=new1m ARM_SPEED=artifacts/cube_new1m/banks/arm_speed_new1m_low.npz,0.8,0.02 HAND_REACH=${HAND_REACH--7,1} HAND_REACH_INDEX=${HAND_REACH_INDEX-left}
export FINGER_OFFSET=0.02 FINGER_NOISE_DEG=0.25 WRIST_NOISE=0.5,0.25 VISION_RANGES=0.84,1.2,0,1,1.2 FINGER_SLIP=3,0.1,0.4,0.1,0.6 FINGER_SLIP_FREE=0.2 FINGER_PADS=0,6,0,8 FINGER_LAG=0,0.025 JOINT_FRICTION=0.15,2.2
export END=${END:-34000} STAGES=${STAGES-'[{"at": 20000, "actor_lr_scale": 0.25}]'}
export DEXGYM_FUSED_IMAGINATION=${FUSED:-1} DEXGYM_FUSED_STEP=${FUSED:-1} DEXGYM_AVERAGED_ACTOR=0.995
nohup setsid bash start_base.sh new1_$N ${2:-0} > logs/start_$N.log 2>&1 < /dev/null &

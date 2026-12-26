# source gaps.sh: the gaps between robot and simulation as chris asked for them on 2026-12-24 (values of deploy/gaps.json); used by train.sh with GAPS=1.
# Not measured: finger zero and softness. Finger thickness stays out. Ranges can be changed here or from outside.
# MEASURED=1: ranges from the finger tests on the robot (2026-12-24, deploy/measured_hand.json) with the finger zeros and the hands' offset taken out in the inference
# (pose_core.py correction). Zero: what is left after it; friction 0.2-0.7 deg, single joints 1.4; lag 40-90 ms in the runs including friction, 8-17 ms in the air;
# strength still not measured well; new: glove and cables pull the root joints towards 15 deg by 0.015-0.03 deg of command error per deg.
if [ "${MEASURED:-0}" = 1 ]; then FINGER_ZERO=${FINGER_ZERO:--2,2} FINGER_STIFFNESS=${FINGER_STIFFNESS:-0.4,1.1} JOINT_FRICTION=${JOINT_FRICTION:-0.15,1.2} FINGER_LAG=${FINGER_LAG:-0.01,0.07}; export DEXGYM_FINGER_SPRING=${FINGER_SPRING:-0.024,15}; fi
export DEXGYM_FINGER_ZERO=${FINGER_ZERO:--1.5,4}          # deg, every finger on its own, hidden from the policy
export DEXGYM_FINGER_STIFFNESS=${FINGER_STIFFNESS:-0.3,0.8}   # x nominal, every finger on its own
export DEXGYM_JOINT_FRICTION=${JOINT_FRICTION:-0.3,1.8}   # deg of command error, every joint on its own
export DEXGYM_FINGER_FRICTION=${FINGER_FRICTION:-0.25,0.55}   # around 0.4, every finger on its own
export DEXGYM_MOTOR_AMPS=${MOTOR_AMPS:-1.5}
export DEXGYM_FINGER_SKIN=${FINGER_SKIN:-0.1,2}           # soft outer 2 mm, same outline
export DEXGYM_FINGER_LAG=${FINGER_LAG:-0.01,0.12}         # s, each hand on its own
export DEXGYM_DOMAIN_STIFFNESS=0                          # the common +-25 % would multiply the range above
unset DEXGYM_DOMAIN_FRICTION_FACTORS DEXGYM_DOMAIN_FRICTION_POWER DEXGYM_GLOVE_MM
export DEXGYM_BAD_FRAMES=0 DEXGYM_SPIN_ERROR=0,0,5         # localizer: delay and everyday errors, not the rare jumps
export DEXGYM_GT_OBJECT_DELAY=1,3,1                       # 20-60 ms plus the wait for the next picture; robot runs of 2026-12-23: 36 ms median, 50 at 95 %. 2,8 came from an older tracker
export DEXGYM_ACTION_MASK=${ACTION_MASK:-0.15,5,5}       # random action masking: 15 % per control, 5 finger joints of both hands together keep their last command for 1-5 controls
[ -z "${GAP_RAMP:-}" ] || export DEXGYM_GAP_RAMP=$GAP_RAMP  # FIRST,LAST iteration: zero, strength, joint friction, friction and lag grow from new1_g's settings to these
[ "${HAND_CONTEXT:-0}" != 1 ] || export DEXGYM_WM_HAND_CONTEXT=1  # the world model is told finger strength, finger friction and joint friction; the policy is not
[ -z "${FINGER_STOP:-}" ] || export DEXGYM_FINGER_STOP=$FINGER_STOP  # "STOP,SOFT,WEIGHT": the robot's 20 deg finger stop ends the attempt, a cost grows from SOFT deg on
[ -z "${FINGER_GRIP:-}" ] || export DEXGYM_FINGER_GRIP=$FINGER_GRIP  # "LO,HI": one factor per episode on the friction of all fingers (2 to 3 fits the robot runs best)
[ -z "${LITTLE_SPRING:-}" ] || export DEXGYM_LITTLE_SPRING=$LITTLE_SPRING  # "SLOPE,DEG": the glove holds both little fingers back sideways (eight robot runs)
[ -z "${OBJECT_PUSH:-}" ] || export DEXGYM_OBJECT_PUSH=$OBJECT_PUSH  # "PROB,N,NM,MIN,MAX": sustained pushes on the block
[ -z "${FINGER_KV:-}" ] || export DEXGYM_FINGER_KV=$FINGER_KV  # 40 factors on the finger damping: the robot's fingers follow a command within 15 to 25 ms and stick, the calibrated model takes 60 to 90 ms
[ -z "${HAND_OFFSET:-}" ] || export DEXGYM_HAND_OFFSET=$HAND_OFFSET  # "MM,DEG": each hand sits this far off where its arm believes it, per axis and episode (2-3 mm left on the robot)
[ -z "${ARM_SPEED:-}" ] || export DEXGYM_ARM_SPEED=$ARM_SPEED  # "TABLE.npz,SOFT,WEIGHT": cost on wrist commands that ask an arm joint for more than SOFT x its 48.6 deg/s, e.g. artifacts/cube_new1/banks/arm_speed_new1_low.npz,0.8,0.02
[ -z "${LOADED_CONTACT:-}" ] || export DEXGYM_LOADED_CONTACT=$LOADED_CONTACT  # "WEIGHT,DEPTH_MM[,FINGERS[,REACH_MM]]": reward for hands that press with that many fingers, whichever, loaded_contact.py
[ -z "${FINGER_PADS:-}" ] || export DEXGYM_FINGER_PADS=$FINGER_PADS  # "S,S,R,R" mm: soft pads resist turning about the contact normal and rolling with this x normal force, one draw per episode (domain.py)
[ -z "${FINGER_ROOM:-}" ] || export DEXGYM_FINGER_ROOM=$FINGER_ROOM  # how many times 0.25 rad the bending joints may leave the human's angles (mdp.py)
[ -z "${HAND_IMITATION:-}" ] || export DEXGYM_HAND_IMITATION=$HAND_IMITATION  # share (0-1) of the reward for looking like the human's hands
[ -z "${SKIN_RANGE:-}" ] || export DEXGYM_SKIN_RANGE=$SKIN_RANGE  # "D0,MM,D0,MM": the fingers' skin per episode between soft and hard, e.g. 0.1,3,0.9,1
[ -z "${FINGER_SLIP:-}" ] || export DEXGYM_FINGER_SLIP=$FINGER_SLIP  # "RATE,S,S,F,F": every finger loses its hold RATE times per second for S to S seconds, friction x F to F, on faces and at edges (chris 2026-12-25 20:01)
[ -z "${FINGER_SLIP_FREE:-}" ] || export DEXGYM_FINGER_SLIP_FREE=$FINGER_SLIP_FREE  # share of episodes without any slipping; the others draw their rate from 0 to RATE (from the take6 thread, 2026-12-25 22:22: a policy trained with constant slipping may come to need it)
[ -z "${FINGER_OFFSET:-}" ] || export DEXGYM_FINGER_OFFSET=$FINGER_OFFSET  # rad, constant command error of every joint per episode; 0.035 loads the finger tips twice as much as on the robot (deploy/study_20261225/push.py)
[ -z "${FINGER_NOISE_DEG:-}" ] || export DEXGYM_FINGER_NOISE_DEG=$FINGER_NOISE_DEG  # noise of one finger reading; the robot has 0.07 deg, the default is 0.57 (2026-12-25)
[ -z "${WRIST_NOISE:-}" ] || export DEXGYM_WRIST_NOISE=$WRIST_NOISE  # "MM,DEG" noise of one hand position; the robot has at most 0.3 mm, the default is 1,0.5
[ -z "${GLOVE_MM:-}" ] || export DEXGYM_GLOVE_MM=$GLOVE_MM  # "LO,HI": contact begins this much earlier on every side of the block, per episode. Only with chris's yes (he took it out on 2026-12-23 23:06)
[ -z "${HAND_REACH:-}" ] || export DEXGYM_HAND_REACH=$HAND_REACH  # "LO,HI" deg: middle, ring and little finger of a hand together reach this much further (+) or less far (-), per episode
[ -z "${HAND_REACH_INDEX:-}" ] || export DEXGYM_HAND_REACH_INDEX=$HAND_REACH_INDEX  # left, right or both: that hand's index finger moves with those three (2026-12-26: the exam's short hands include the left one)
[ -z "${POINTS:-}" ] || export DEXGYM_OBJECT_POINTS=$POINTS  # 256: policy and value network also see that many points of the object's surface where the measured pose puts them (supermimic/object_points.py, 2026-12-26)
[ -z "${SPRING_SPREAD:-}" ] || export DEXGYM_SPRING_SPREAD=$SPRING_SPREAD  # "F,DEG": spread of the glove springs of finger roots and little fingers
[ -z "${WHOLE_HAND_STRENGTH:-}" ] || export DEXGYM_WHOLE_HAND_STRENGTH=$WHOLE_HAND_STRENGTH  # share of episodes whose fingers are all about equally strong or weak
# ARM_DEAD="LO,HI" (whole controls of 20 ms): the arm answers a wrist command only after this time, then with a lag of 45 ms. 21 robot runs (2026-12-25): 80 ms dead time
# and 40 ms lag; before, the training had a lag of 100 ms alone. The random command delay then only covers single late commands (0 or 1 control).
[ -z "${ARM_DEAD:-}" ] || export DEXGYM_ARM_DEAD=$ARM_DEAD DEXGYM_ARM_LIMITS=${ARM_LIMITS:-0.22,0.85,0.045} DEXGYM_COMMAND_DELAY_PROB=${COMMAND_DELAY_PROB:-0.3} DEXGYM_COMMAND_DELAY_MAX=1
[ -z "${VISION_RANGES:-}" ] || export DEXGYM_VISION_RANGES=$VISION_RANGES  # "PERIOD_LO,PERIOD_HI,LOSS_PROB,JITTER_MM,JITTER_DEG"
# NARROW=1 (2026-12-24, comparison run): seven ranges narrowed to the measured value plus a margin, the camera rate corrected; report "以后每条轨迹照用的规范".
# finger zero +-1.5 deg (the constant command error is the same thing: off), hands 2.5 mm / 0.7 deg (the arm calibration error is the same thing: off),
# block mass +-5 %, edges up to 0.5 mm smaller, camera 30 to 60 Hz, no losses (chris 2026-12-24 19:03: only normal localisation here, swaps and dropouts belong to the localizer), frame noise 0.7 mm / 1 deg.
if [ "${NARROW:-0}" = 1 ]; then
  export DEXGYM_FINGER_ZERO=-1.5,1.5 DEXGYM_FINGER_OFFSET=0 DEXGYM_HAND_OFFSET=2.5,0.7 DEXGYM_ARM_CALIBRATION=0,0 DEXGYM_DOMAIN_MASS=0.05 \
    DEXGYM_BLOCK_EDGES=-0.5,0,-0.5,0 DEXGYM_VISION_RANGES=0.84,1.67,0,0.7,1
fi
# LEAN=1 (2026-12-25, comparison from zero): without the ranges that repeat another one or that no robot run supports. Off: the constant command error (same as finger zero), the arm calibration
# error (same as the hand offset), late single commands (inside the arm's dead time and the finger lag), pushes and kicks on the block, the spread of the glove springs, block edges and damping;
# block mass +-5 %. Stays as it is: random action masking and friction (chris's settings), everything about the hand and the arm that the robot runs showed, the disturbed starts.
if [ "${LEAN:-0}" = 1 ]; then
  export DEXGYM_FINGER_OFFSET=0 DEXGYM_COMMAND_DELAY_PROB=0 DEXGYM_DOMAIN_MASS=0.05 DEXGYM_DOMAIN_DAMPING=0
  unset DEXGYM_ARM_CALIBRATION DEXGYM_ARM_CALIBRATION_PIVOT DEXGYM_OBJECT_PUSH DEXGYM_SPRING_SPREAD DEXGYM_BLOCK_EDGES
fi

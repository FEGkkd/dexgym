# source gaps.sh: the gaps between robot and simulation as chris asked for them on 2026-12-24 (values of deploy/gaps.json); used by train.sh with GAPS=1.
# Not measured: finger zero and softness. Finger thickness stays out. Ranges can be changed here or from outside.
export DEXGYM_FINGER_ZERO=${FINGER_ZERO:--1.5,4}          # deg, every finger on its own, hidden from the policy
export DEXGYM_FINGER_STIFFNESS=${FINGER_STIFFNESS:-0.5}   # x nominal, all finger joints
export DEXGYM_JOINT_FRICTION=${JOINT_FRICTION:-0.3,1.8}   # deg of command error, every joint on its own
export DEXGYM_FINGER_FRICTION=${FINGER_FRICTION:-0.25,0.55}   # around 0.4, every finger on its own
export DEXGYM_MOTOR_AMPS=${MOTOR_AMPS:-1.5}
export DEXGYM_FINGER_SKIN=${FINGER_SKIN:-0.1,2}           # soft outer 2 mm, same outline
export DEXGYM_FINGER_LAG=${FINGER_LAG:-0.01,0.12}         # s, each hand on its own
export DEXGYM_DOMAIN_STIFFNESS=0                          # 0.5 as asked, no spread around it
unset DEXGYM_FINGER_OFFSET                                # the standing finger error now comes from the soft joints and their friction
unset DEXGYM_SPIN_ERROR DEXGYM_DOMAIN_FRICTION_FACTORS DEXGYM_DOMAIN_FRICTION_POWER DEXGYM_GLOVE_MM
export DEXGYM_BAD_FRAMES=0                                # localizer: delay and everyday errors, not the rare jumps

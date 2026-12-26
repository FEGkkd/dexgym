# start_points.sh NAME POINTS [CARD]: does seeing the object's shape help?  (chris 2026-12-26 13:53-14:03: give the policy the mesh points, compare with and without.)
# Both versions go on from new1_k10@33000 with the settings of start_clean.sh, the same seed, the same number of iterations and the same learning rates; only POINTS differs:
#   start_points.sh p0 0     without          start_points.sh p256 256     with 256 points of the block's surface (supermimic/object_points.py)
# p256 (12-26 14:23) hardly used its points; scaling their numbers up was refused by chris (18:17). From zero with points: POINTS=256 END=17000 STAGES= ARENA_GB=18 bash start_clean.sh z256 0
# The actor learns at its full rate for the first iterations: at the quarter rate of the late training 3000 steps of 2.5e-5 could hardly bring the new inputs in.  The last ones at a quarter, as before.
# Fingers up to 7 deg short and the left index finger with them, as in start_clean.sh: k10 had -5,1 without the index, and the exam's short hands (6 deg) made its results swing.
P=${2:?0 or 256}; [ "$P" = 0 ] && P=; export POINTS=$P WARM=/DATA/dexgym/wristobs/code/artifacts/cube_new1/runs/new1_k10/checkpoint_33000.pt WM_ONLY_UNTIL=${WM_ONLY_UNTIL:-33150} DEXGYM_FRESH_RESETS=1
export END=${END:-38000} STAGES=${STAGES-'[{"at": 36000, "actor_lr_scale": 0.25}]'} ARENA_GB=${ARENA_GB:-18}   # the compiled collection uses 15.3 GB; with 24 the points did not fit on the card
exec bash "$(dirname "$0")/start_clean.sh" "$1" "${3:-0}"

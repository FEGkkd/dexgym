# The robot-side inference code with both arms and hands (MuJoCo, the block task's sim2sim lab), for a take6 policy.  Training machine, no GPU.
# usage: REF=turn|held|paced|heldpaced ARCH=B|robot bash twoarm.sh bundle ACTOR.pt OUT.npz          (ACTOR and OUT relative to code/)
#        REF=… ARCH=… bash twoarm.sh reach OUT.npz '[[yaw, dx, dy, dz], …]' [speed cap %]            can the arms follow the reference there?
#        REF=… ARCH=… bash twoarm.sh places OUT.npz 'TRY_DIR,…' WORKERS '[[yaw, dx, dy, dz], …]'       the same with the commands of recorded tries, see places.py
#        REF=… ARCH=… bash twoarm.sh run ACTOR.pt OUT.npz OUTDIR WORKERS CASES.json                  whole runs (cases as in ../cube1_wristobs/deploy/check_sim.py)
cd /DATA/dexgym/take6/code; h=scripts/bimanual_hoi_s0/take6; d=scripts/bimanual_hoi_s0/cube1_wristobs/deploy; S=/DATA/dexgym/easy3/screen
export TRAJ=take6 CARD= LAB_CAND_DIR=$S/r3 LAB_HOME=$S/home PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$S/home/teleop_ws/src/whole_body_teleop/vendor/marvin/lib
export PLACE=${PLACE:-"[165, 0.04, -0.04, -0.04]"}   # yaw in degrees and metres from the Home wrist centre, chosen with places.py (2026-12-25, 230 places): 4 cm or 5 deg further every way both arms still follow within 4 mm; hands 9.5 cm above the desk, block 0.77 to 0.86 m from the D435. Until then [160, 0, -0.06, -0.06]: 4 cm further forward or lower the left wrist lags 20 to 34 mm. The block task stands at [180, 0, -0.03, 0.04]; from 175 deg on the left arm folds the wrong way for heldpaced
export REF ARCH HAND_ROLE=artifacts/cube_take6/roles_$REF.npy; what=$1; shift
room() { sed -n 's/^DEXGYM_FINGER_ROOM=//p' "$(dirname "$1").args" 2> /dev/null; }   # how far the policy's fingers may leave the reference, as its training had it
case $what in bundle|run) [ -s "$(dirname "$1").args" ] || { echo "no settings $(dirname "$1").args: the policy would be examined with half its finger range" >&2; exit 3; }   # so were all averaged policies until 2026-12-26 18:45
  export DEXGYM_FINGER_ROOM=$(room "$1"); [ -n "$DEXGYM_FINGER_ROOM" ] || unset DEXGYM_FINGER_ROOM ;; esac
r() { nice -n 19 bash $h/remote.sh bash -c "source $h/env.sh; export DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=0; exec bash scripts/supermimic/host.sh $h/twoarm.py \"\$@\"" - "$@"; }
case $what in bundle) r export_bundle "$@" ;; reach) r reach "$@" ;; places) r places "$@" ;; run) r check_sim "$@" ;; *) echo "bundle, reach, places or run"; exit 2 ;; esac

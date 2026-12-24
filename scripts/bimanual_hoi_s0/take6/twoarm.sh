# The robot-side inference code with both arms and hands (MuJoCo, the block task's sim2sim lab), for a take6 policy.  Training machine, no GPU.
# usage: REF=turn|held|paced|heldpaced ARCH=B|robot bash twoarm.sh bundle ACTOR.pt OUT.npz          (ACTOR and OUT relative to code/)
#        REF=… ARCH=… bash twoarm.sh reach OUT.npz '[[yaw, dx, dy, dz], …]' [speed cap %]            can the arms follow the reference there?
#        REF=… ARCH=… bash twoarm.sh run ACTOR.pt OUT.npz OUTDIR WORKERS CASES.json                  whole runs (cases as in ../cube1_wristobs/deploy/check_sim.py)
cd /DATA/dexgym/take6/code; h=scripts/bimanual_hoi_s0/take6; d=scripts/bimanual_hoi_s0/cube1_wristobs/deploy; S=/DATA/dexgym/easy3/screen
export TRAJ=take6 CARD= LAB_CAND_DIR=$S/r3 LAB_HOME=$S/home PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$S/home/teleop_ws/src/whole_body_teleop/vendor/marvin/lib
export PLACE=${PLACE:-"[180, 0, -0.02, 0.0]"}   # 20 cm lower than the block task's: there the arms follow all of take6 (reach, 2026-12-25; at the block task's height they refuse most of it)
export REF ARCH HAND_ROLE=artifacts/cube_take6/roles_$REF.npy; what=$1; shift
r() { nice -n 19 bash $h/remote.sh bash -c "source $h/env.sh; export DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=0; exec bash scripts/supermimic/host.sh $h/twoarm.py \"\$@\"" - "$@"; }
case $what in bundle) r export_bundle "$@" ;; reach) r reach "$@" ;; run) r check_sim "$@" ;; *) echo "bundle, reach or run"; exit 2 ;; esac

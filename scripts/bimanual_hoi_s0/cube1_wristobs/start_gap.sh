# new1_l: from new1_g 21000 with every gap to the real hand, random finger strength and random action masking (chris 2026-12-24 00:39 to 00:43),
# earlier disturbances and randomization on, no finger thickness. The gaps grow from new1_g's settings at 21250 to their ranges at 23250.
export TRAJ=new1 CARD=${CARD:-0} REAL=1 GAPS=1 GAP_RAMP=${GAP_RAMP:-21250,23250} RAMP="5200 7000" ARM_RAMP="3000 4000" ROT_LIMIT=30 WM_ONLY_UNTIL=${WMO:-21250}
export DEXGYM_FRESH_RESETS=1  # start the simulator anew also when the checkpoint has the same settings
export WARM=${WARM:-/DATA/dexgym/wristobs/code/artifacts/cube_new1/runs/new1_g/checkpoint_21000.pt}
cd /DATA/dexgym/wristobs/code; s=scripts/bimanual_hoi_s0/cube1_wristobs
exec bash $s/remote.sh bash $s/train.sh ${NAME:-new1_l} ${END:-31000} --adaptive-reset-fraction 0.6 --adaptive-reset-first-fraction 0.15 --adaptive-reset-bounds 0.2 0.3 ${EXTRA_ARGS:-}

# exam_robot.sh RUN ITER GRIP SEED0 [JOBS]: the policy as installed on the robot, on simulated robots with everything the two robot runs of 2026-12-24 showed at once:
# finger drives that follow quickly but stick, both hands a few mm off as fitted from the contacts of eight runs, GRIP x the finger friction, 3 mm soft skin, little fingers held back.
# new1_s@39000, left end more than 18 mm down at 8.2-8.5 s (robot 22 mm, 2 of 2; study_20261224/sinks.py): GRIP 3 13 of 45, GRIP 2 6 of 47; friction alone x3 14 of 56, x2 1 of 63, x1 0 of 64. 32 runs with JOBS 8; prints nothing, results in sim2sim/e_RUN_ITER_xGRIP_SEED0.
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy
FR=$(/DATA/dexgym/venv/bin/python -c "import json;print([round(max(x,.6)*1.35,2) for x in json.load(open('$D/measured_hand.json'))['friction_deg']])")
exec env ARM_ADD=0.6,4.2,-0.2,-1.6,-0.3,-1.5 GRIP=$3 LITTLE=0.06,15 EXTRA="{\"skin\":[0.1,3],\"truth\":1,\"hkv\":[$(cat $D/finger_kv.txt)],\"hfric\":$FR}" BAND_DEG=11.46 RUN=$1 ITER=$2 GROUPS=corr SEED0=$4 bash $D/gap_closed.sh e_$1_$2_x$3_$4 ${5:-8}

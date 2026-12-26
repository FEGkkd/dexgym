# roll3.sh CARD OUT N SPEC.json[@seed]...: s39000, joined and x41000 on the same N/3 robots in the training physics, draws from SPEC; results OUT_SPEC_seed.npz
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export TRAJ=new1 CARD=$1; O=$2; N=$3; shift 3
V=$(grep -E "^DEXGYM_" artifacts/cube_new1/runs/new1_z.args | grep -vE "RESET_BANK|RESET_RIGID|GAP_RAMP|CAPTURE_ARENA|REPLAY|SCRATCH|ROOT|OVERLAY|PYTHON|CLOCKS|WM_|LIGHT|FRESH|STAGES|OBJECT_PUSH" | tr "\n" " ")
exec bash scripts/bimanual_hoi_s0/cube1_wristobs/remote.sh env $V ${STEPS:+STEPS=$STEPS} ${LAB:+LAB=$LAB} DEXGYM_CAPTURE_ARENA_GB=${ARENA:-8} bash scripts/supermimic/host.sh /DATA/dexgym/wristobs/tmp/m2/a/roll3.py $O /DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_h1_41000_low.npz robot $N "$@"

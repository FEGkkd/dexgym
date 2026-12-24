# roll.sh CARD OUT.csv BUNDLE BASE N NAME...: roll.py with the settings of new1_z, on one card
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export TRAJ=new1 CARD=$1; shift
V=$(grep -E "^DEXGYM_" artifacts/cube_new1/runs/new1_z.args | grep -vE "RESET_BANK|RESET_RIGID|GAP_RAMP|CAPTURE_ARENA|REPLAY|SCRATCH|ROOT|OVERLAY|PYTHON|CLOCKS|WM_|LIGHT|FRESH|STAGES|OBJECT_PUSH" | tr "\n" " ")
exec bash scripts/bimanual_hoi_s0/cube1_wristobs/remote.sh env $V DEXGYM_CAPTURE_ARENA_GB=${ARENA:-10} bash scripts/supermimic/host.sh /DATA/dexgym/wristobs/tmp/dr/roll.py "$@"

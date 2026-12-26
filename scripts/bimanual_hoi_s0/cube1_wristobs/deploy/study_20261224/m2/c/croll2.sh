# croll.sh TAG SPEC.json: croll.py on card 0 with the physics settings of new1_z
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export TRAJ=new1 CARD=${CARD:-0}; T=$1
V=$(grep -E "^DEXGYM_" artifacts/cube_new1/runs/new1_z.args | grep -vE "RESET_BANK|RESET_RIGID|GAP_RAMP|CAPTURE_ARENA|REPLAY|SCRATCH|ROOT|OVERLAY|PYTHON|CLOCKS|WM_|LIGHT|FRESH|STAGES|OBJECT_PUSH" | tr "\n" " ")
rm -f ../tmp/m2/c/$T.done
bash scripts/bimanual_hoi_s0/cube1_wristobs/remote.sh env $V DEXGYM_CAPTURE_ARENA_GB=${ARENA:-14} bash scripts/supermimic/host.sh /DATA/dexgym/wristobs/tmp/m2/c/croll2.py "$@" > ../tmp/m2/c/$T.log 2>&1; echo done > ../tmp/m2/c/$T.done

# croll.sh TAG SPEC.json: croll.py on card 0 with the physics settings of new1_z
exec 8>/DATA/dexgym/wristobs/tmp/gpu${CARD:-0}.lock; flock 8; until [ "$(nvidia-smi -i ${CARD:-0} --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 12500 ]; do sleep 3; done
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export TRAJ=new1 CARD=${CARD:-0}; T=$1
V=$(grep -E "^DEXGYM_" artifacts/cube_new1/runs/new1_z.args | grep -vE "RESET_BANK|RESET_RIGID|GAP_RAMP|CAPTURE_ARENA|REPLAY|SCRATCH|ROOT|OVERLAY|PYTHON|CLOCKS|WM_|LIGHT|FRESH|STAGES|OBJECT_PUSH|FINGER_STOP" | tr "\n" " ")
rm -f ../tmp/m2/c/$T.done
bash scripts/bimanual_hoi_s0/cube1_wristobs/remote.sh env $V ${XV:-} DEXGYM_CAPTURE_ARENA_GB=${ARENA:-14} bash scripts/supermimic/host.sh /DATA/dexgym/wristobs/tmp/m2/c/croll4.py "$@" > ../tmp/m2/c/$T.log 2>&1; echo done > ../tmp/m2/c/$T.done

#!/bin/bash
# Training machine only: run a script of this folder against chris's sim2sim lab model (the copy the easy-start thread placed there, read only).
# usage: [CARD=1] run.sh lab_new1.py|lab_video.py ARGS...
here="$(cd "$(dirname "$0")" && pwd)"; S=/DATA/dexgym/easy3/screen
export TRAJ=${TRAJ:-new1} CARD=${CARD-} LAB_CAND_DIR=$S/r3 LAB_HOME=$S/home LAB_FONT=/DATA/dexgym/wristobs/fonts/NotoSansCJK-Regular.ttc PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=$S/home/teleop_ws/src/whole_body_teleop/vendor/marvin/lib DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=0
exec nice -n 19 bash $here/../remote.sh bash scripts/supermimic/host.sh $here/"$@"

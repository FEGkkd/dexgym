#!/bin/bash
# run.sh script args: copy and run on training machine
scp -q /tmp/claude-1000/s/019176107356/scratchpad/b/*.py /tmp/claude-1000/s/019176107356/scratchpad/b/*.sh root@172.16.130.162:/DATA/dexgym/wristobs/tmp/m2/b/ && ssh root@172.16.130.162 "cd /DATA/dexgym/wristobs/tmp/m2/b; OPENBLAS_NUM_THREADS=2 /DATA/dexgym/venv/bin/python -W ignore $*"

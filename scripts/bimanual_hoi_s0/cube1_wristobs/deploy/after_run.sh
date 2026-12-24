#!/bin/bash
# after_run.py away from the robot's cores: see there
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
exec nice -n 19 taskset -c 16-31 /usr/bin/python3 -W ignore "$(cd "$(dirname "$0")" && pwd)/after_run.py" "$@"

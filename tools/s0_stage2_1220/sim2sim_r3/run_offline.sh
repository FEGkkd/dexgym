#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
exec bash cpu.sh sim2sim_r3/lab_r3.py "$@"

#!/usr/bin/env bash
# usage: qualify.sh TAKE/CLIP [...]   -> artifacts/cube1_newclip/qualify/<take>_<clip>/rsi_qualification.json
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
for c in "$@"; do
  NEWCLIP=$c GT=1 source "$here/env.sh"
  out=$(dirname "$Q"); mkdir -p "$out"
  bash "$here/../../supermimic/host.sh" "$here/qualify.py" --library "$LIBRARY" --clip "$CLIP" --output "$out" \
    --native-workers ${NW:-20} --warp-workers ${WW:-6} 2>&1 | grep -v Warning | tee "$out/qualify.log"
done

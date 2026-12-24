#!/usr/bin/env bash
# Copy this checkout's code, the clip library and the qualifications to the training machine and commit a snapshot there.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
host=${TAKE6_HOST:-root@172.16.130.162}; root=/DATA/dexgym/take6
ssh -o BatchMode=yes $host "mkdir -p $root/code/artifacts/cube_take6"
list=$(mktemp); git ls-files -co --exclude-standard scripts source tests pyproject.toml pytest.ini > "$list"
rsync -a --no-owner --no-group --files-from="$list" ./ $host:$root/code/; rm -f "$list"
rsync -a --no-owner --no-group --exclude preview artifacts/station_db $host:$root/code/artifacts/
for d in artifacts/cube_take6/qualify_*; do [ ! -s $d/rsi_qualification.json ] || rsync -a --no-owner --no-group $d $host:$root/code/artifacts/cube_take6/; done
rev=$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo +)
ssh -o BatchMode=yes $host "cd $root/code; export GIT_CONFIG_COUNT=3 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=$root/code GIT_CONFIG_KEY_1=user.name GIT_CONFIG_VALUE_1=dexgym GIT_CONFIG_KEY_2=user.email GIT_CONFIG_VALUE_2=dexgym@localhost
  [ -d .git ] || { git init -q; echo artifacts > .git/info/exclude; }; git add -A . >/dev/null; git commit -qm 'snapshot of $rev' || true; git log --oneline | head -1"

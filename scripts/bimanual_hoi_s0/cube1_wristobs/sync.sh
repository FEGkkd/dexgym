#!/usr/bin/env bash
# Copy this checkout's code, the clip, the qualification and the start banks to the training machine and commit a snapshot there.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
host=${WRISTOBS_HOST:-root@172.16.130.162}; root=/DATA/dexgym/wristobs
ssh -o BatchMode=yes $host "mkdir -p $root/code/artifacts/cube1_wristobs"
list=$(mktemp); git ls-files -co --exclude-standard scripts source tests pyproject.toml pytest.ini > "$list"
rsync -a --no-owner --no-group --files-from="$list" ./ $host:$root/code/; rm -f "$list"
# only new or changed files travel; owners are mapped by the shared file system
for a in cube1_wristobs cube_new1 cube_new1s cube_new1m; do for d in library qualify banks; do
  [ ! -d artifacts/$a/$d ] || rsync -a --no-owner --no-group --mkpath artifacts/$a/$d $host:$root/code/artifacts/$a/; done; done
# the snapshot holds code only (until 2026-12-25 it also stored every checkpoint in .git, 64 GB)
rev=$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo +)
ssh -o BatchMode=yes $host "cd $root/code; export GIT_CONFIG_COUNT=3 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=$root/code GIT_CONFIG_KEY_1=user.name GIT_CONFIG_VALUE_1=dexgym GIT_CONFIG_KEY_2=user.email GIT_CONFIG_VALUE_2=dexgym@localhost
  [ -d .git ] || git init -q; git add -A scripts source tests >/dev/null; git commit -qm 'snapshot of $rev' || true; git log --oneline | head -1"

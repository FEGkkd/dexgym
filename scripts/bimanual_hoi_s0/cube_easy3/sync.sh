#!/usr/bin/env bash
# Copy this worktree's code, the clip library and the qualification to the training machine and commit a snapshot there.
# Everything of this experiment stays in /DATA/dexgym/easy3; venv, physics runtime and headers are shared read-only.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
host=${EASY3_HOST:-root@172.16.130.162}; root=/DATA/dexgym/easy3
ssh -o BatchMode=yes $host "mkdir -p $root/code/artifacts/cube_{easy3,new1} $root/warm"
git ls-files -co --exclude-standard scripts source tests pyproject.toml pytest.ini > /tmp/easy3.files.$$
rsync -a --no-owner --no-group --files-from=/tmp/easy3.files.$$ ./ $host:$root/code/; rm -f /tmp/easy3.files.$$
for e in easy3 new1; do for d in library qualify banks; do [ ! -d artifacts/cube_$e/$d ] || rsync -a --no-owner --no-group artifacts/cube_$e/$d $host:$root/code/artifacts/cube_$e/; done; done
rev=$(git rev-parse --short HEAD)$(git diff --quiet HEAD || echo +)
ssh -o BatchMode=yes $host "cd $root/code; export GIT_CONFIG_COUNT=3 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=$root/code GIT_CONFIG_KEY_1=user.name GIT_CONFIG_VALUE_1=dexgym GIT_CONFIG_KEY_2=user.email GIT_CONFIG_VALUE_2=dexgym@localhost
  [ -d .git ] || git init -q; git add -A . >/dev/null; git commit -qm 'snapshot of $rev' || true; git log --oneline | head -1"

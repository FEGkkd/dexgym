#!/usr/bin/env bash
# Copy the committed code of this checkout to the training machine (/DATA/dexgym/core/code, its only copy there) and commit a snapshot of it.
# Clips, start states and tables come from the folders of the two lines on that machine; they are copied, never changed.  Refuses while a training of this folder runs.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."
host=${CORE_HOST:-root@172.16.130.162}; root=/DATA/dexgym/core
[ -z "$(git status --porcelain source scripts tests)" ] || { echo "commit first: the run records the commit"; exit 3; }
ssh -o BatchMode=yes $host "pgrep -f '[v]1g_train.*dexgym/core/code' >/dev/null && { echo 'a training runs from there'; exit 4; }; mkdir -p $root/code/artifacts"
rev=$(git rev-parse --short HEAD)
git archive HEAD source scripts tests pyproject.toml pytest.ini | ssh -o BatchMode=yes $host "cd $root/code && rm -rf source scripts tests && tar xmf - --no-same-owner --no-same-permissions &&
  for a in wristobs/code/artifacts/cube_new1m/library wristobs/code/artifacts/cube_new1m/qualify wristobs/code/artifacts/cube_new1m/banks wristobs/code/artifacts/cube_new1/banks \
           take6/code/artifacts/station_db take6/code/artifacts/cube_take6/qualify_heldcalm; do
    to=artifacts/\${a#*/code/artifacts/}; [ ! -e /DATA/dexgym/\$a ] || { mkdir -p \$to; cp -r --update --no-preserve=ownership /DATA/dexgym/\$a/. \$to/; }; done
  export GIT_CONFIG_COUNT=3 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0=$root/code GIT_CONFIG_KEY_1=user.name GIT_CONFIG_VALUE_1=dexgym GIT_CONFIG_KEY_2=user.email GIT_CONFIG_VALUE_2=dexgym@localhost
  [ -d .git ] || { git init -q; echo artifacts > .git/info/exclude; }; git add -A . && { git commit -qm 'snapshot of $rev' || true; }; git log --oneline | head -1; du -sh artifacts"

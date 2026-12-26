#!/usr/bin/env bash
# robot_package.sh RUN ITER: fetch the package the two-arm exam used for this policy (twoarm.sh bundle) from the training machine for the robot platform and check it.
# It installs nothing.  usage: bash scripts/bimanual_hoi_s0/take6/robot_package.sh take6_r28_wide_avg 28000
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../../.."; host=${TAKE6_HOST:-root@172.16.130.162}; f=${1}_$(printf %05d "$2").npz; d=artifacts/cube_take6/deploy; mkdir -p $d
[ "$(df --output=avail -m $d | tail -1)" -gt 500 ] || { echo "less than 500 MB free here"; exit 1; }
there=$(ssh -o BatchMode=yes $host "cd /DATA/dexgym/take6/code/$d && sha256sum $f && PYTHONPATH= /DATA/dexgym/venv/bin/python -c \"
import json, numpy as np, hashlib; i = json.loads(str(np.load('$f')['info'])); a = i['action']
own = hashlib.sha256(open('../runs/$1/' + i['actor'], 'rb').read()).hexdigest()
assert i['run'] == '$1' and i['iteration'] == $2 and i['actor_sha256'] == own and a['finger_room'] == 2., (i['run'], i['iteration'], a)\"")
scp -q -o BatchMode=yes $host:/DATA/dexgym/take6/code/$d/$f $d/$f.part; [ "$(sha256sum < $d/$f.part | cut -d' ' -f1)" = "${there%% *}" ] && mv $d/$f.part $d/$f; echo "$PWD/$d/$f ${there%% *}"

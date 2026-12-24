# ana.sh RUN POLICY: copy one robot run to the training machine and print its table there
N=$1; P=${2:-new1_s_39000_low}; cd ~/.local/state/dex-sim2real/pose_runs
python3 -c "import json; m=json.load(open('$N/meta.json')); p=m['policy']; print(p['run'],p['iteration'])" 2>/dev/null
tar cf - $N | ssh root@172.16.130.162 "tar xf - --no-same-owner --warning=no-timestamp -C /DATA/dexgym/wristobs/tmp/flip/runs; cd /DATA/dexgym/wristobs/tmp/flip; export OPENBLAS_NUM_THREADS=2; nice -n 10 /DATA/dexgym/venv/bin/python -W ignore runtab.py pose_core_new.py ../../code/artifacts/cube_new1/deploy/$P.npz runs $N | cut -c1-90"

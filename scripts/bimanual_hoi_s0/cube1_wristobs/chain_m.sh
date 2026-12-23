# new1_m: continue new1_l from 31000 to 41000 (chris 2026-12-24 01:06: 20000 more iterations). Starts by itself when new1_l has ended at 31000;
# same settings, every gap at its full range from the start, 250 iterations for the world model first (the replay is collected anew).
cd /DATA/dexgym/wristobs; C=code/artifacts/cube_new1/runs/new1_l/checkpoint_31000.pt
while [ ! -s $C ] || pgrep -f "runs/new1_[l] " > /dev/null; do sleep 20; done; sleep 10
[ ! -e code/artifacts/cube_new1/runs/new1_m ] || { echo "new1_m exists"; exit 3; }
NAME=new1_m WARM=/DATA/dexgym/wristobs/$C WMO=31250 GAP_RAMP=0,1 END=41000 exec bash start_l.sh > logs/new1_m.log 2>&1

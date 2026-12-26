cd /DATA/dexgym/wristobs/tmp/dr; for i in $(seq 48); do [ $(tail -n +2 -q g_u.csv 2>/dev/null | wc -l) -ge 1 ] && break; sleep 1; done; date +%T; tail -n +2 -q g_[rstu].csv
if [ $(tail -n +2 -q g_u.csv 2>/dev/null | wc -l) -ge 1 ]; then for p in $(pgrep -f "tmp/dr/rol[l].py /DATA/dexgym/wristobs/tmp/dr/g_u.csv"); do kill $p; done
D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=64 ARENA=5
(setsid nohup bash roll.sh 0 /DATA/dexgym/wristobs/tmp/dr/g_v.csv $D/new1_h1_41000_low.npz train 640 push_off zero_off > roll_g_v.log 2>&1 < /dev/null &); echo started; fi

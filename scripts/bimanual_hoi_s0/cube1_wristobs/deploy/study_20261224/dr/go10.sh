cd /DATA/dexgym/wristobs/tmp/dr; for i in $(seq 50); do [ $(tail -n +2 -q g_[wxyz].csv 2>/dev/null | wc -l) -ge 4 ] && break; sleep 1; done; date +%T; tail -n +2 -q g_[wxyz].csv
D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=60 ARENA=4
s() { c=$1; o=$2; b=$3; shift 3; (setsid nohup bash roll.sh $c /DATA/dexgym/wristobs/tmp/dr/$o.csv $D/new1_h1_41000_low.npz $b 640 "$@" > roll_$o.log 2>&1 < /dev/null &); }
[ $(tail -n +2 -q g_[wxyz].csv 2>/dev/null | wc -l) -ge 4 ] && { s 1 h_a train zero_off; s 1 h_b train hand_off; s 0 h_c train late_off; s 0 h_d robot arm_lag_140; echo started; }

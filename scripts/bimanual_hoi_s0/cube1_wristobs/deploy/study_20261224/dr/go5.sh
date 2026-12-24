cd /DATA/dexgym/wristobs/tmp/dr; date +%T; for i in $(seq 12); do ls busy* > /dev/null 2>&1 || break; sleep 1; done; ls busy* 2>/dev/null; for p in $(pgrep -f "tmp/dr/rol[l].py"); do kill $p; done; sleep 1; rm -f busy_*; D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=66 ARENA=6
s() { c=$1; o=$2; b=$3; shift 3; (setsid nohup bash roll.sh $c /DATA/dexgym/wristobs/tmp/dr/$o.csv $D/new1_h1_41000_low.npz $b 1024 "$@" > roll_$o.log 2>&1 < /dev/null &); }
s 1 g_h robot zero_3 pose_bias_5 jfriction_random calibration_3 pose_noise_2
s 1 g_i robot hand_4 strength_random offset_2 pose_delay_3 size_small
s 0 g_j robot late_random push_on pose_loss kick_on arm_lag_140
s 0 g_k robot hold friction_020 mask_on zero_15 lag_110
tail -n +2 -q g_*.csv; nice /DATA/dexgym/venv/bin/python -W ignore reg.py $PWD/g_*base*draws.npz $PWD/g_*mask_off*draws.npz | cut -c1-140; date +%T; ls busy* go 2>/dev/null

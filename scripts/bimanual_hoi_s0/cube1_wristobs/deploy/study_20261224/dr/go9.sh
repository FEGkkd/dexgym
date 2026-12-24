cd /DATA/dexgym/wristobs/tmp/dr; date +%T; for o in g_r g_s g_t; do for p in $(pgrep -f "tmp/dr/rol[l].py /DATA/dexgym/wristobs/tmp/dr/$o.csv"); do [ -e busy_$p ] || kill $p; done; done
D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=60 ARENA=4
s() { c=$1; o=$2; b=$3; shift 3; (setsid nohup bash roll.sh $c /DATA/dexgym/wristobs/tmp/dr/$o.csv $D/new1_h1_41000_low.npz $b 512 "$@" > roll_$o.log 2>&1 < /dev/null &); }
sleep 26; [ -e go ] && while [ $(( $(cat go 2>/dev/null || echo 0) - $(date +%s) )) -gt 58 ]; do sleep 1; done
s 1 g_w robot calibration_3; s 1 g_x robot pose_noise_2; s 0 g_y robot size_small; s 0 g_z robot kick_on; sleep 1; ls go busy* 2>/dev/null; date +%T

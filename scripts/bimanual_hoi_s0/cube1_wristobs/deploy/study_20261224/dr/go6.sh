cd /DATA/dexgym/wristobs/tmp/dr; date +%T; if [ -e go ]; then echo "turn running, not touched"; exit 1; fi
for p in $(pgrep -f "tmp/dr/rol[l].py"); do kill $p; done
# my queue: put the batch that has not started back, and restart it with fewer workers
Q=$(pgrep -f "^bash pool.sh"); W=$(for q in $Q; do pgrep -P $q -f "flock 9"; done); b=$(ls batch_*.json | tail -1); n=$(basename $b .json | tr -d a-z_)
if [ ! -e ../../logs/dr_batch_$n.log ]; then kill $Q $W; sleep .3; python3 - $b <<'P'
import json,sys,os
b=json.load(open(sys.argv[1])); r=json.load(open("rest.json")); m=lambda c: c["name"].split("__")[-1].rsplit("_x",1)[0].rsplit("_",1)
json.dump([[*m(c),c] for c in b]+r,open("rest.json","w")); os.remove(sys.argv[1]); print("back",len(b),m(b[0]))
P
sed -i 's/if(j>16)j=16/if(j>10)j=10/' pool.sh; (setsid nohup bash pool.sh > pool.log 2>&1 < /dev/null &); fi
rm -f busy_*; sed -i "s/exec nice -n 10 bash/exec bash/" roll.sh; D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=64 ARENA=5
s() { c=$1; o=$2; b=$3; shift 3; (setsid nohup bash roll.sh $c /DATA/dexgym/wristobs/tmp/dr/$o.csv $D/new1_h1_41000_low.npz $b 768 "$@" > roll_$o.log 2>&1 < /dev/null &); }
s 1 g_l robot pose_bias_5 zero_15 kick_on
s 1 g_m robot friction_020 offset_2 lag_110
s 1 g_n robot strength_random pose_loss pose_noise_2
s 0 g_o robot jfriction_random calibration_3 arm_lag_140
s 0 g_p robot push_on pose_delay_3 friction_066
s 0 g_q robot mask_on size_small encoder_1
sleep 32; for r in l m n o p q; do tail -1 roll_g_$r.log | cut -c1-100; done; pgrep -af "^bash pool.sh"; ls batch_*; ls go busy* 2>/dev/null; date +%T; cat pool.log

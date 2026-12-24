cd /DATA/dexgym/wristobs/tmp/dr; for i in $(seq 25); do ls busy* > /dev/null 2>&1 || break; sleep 1; done; tail -n +2 -q g_[lmnopq].csv; date +%T; ls busy* go 2>/dev/null
for p in $(pgrep -f "tmp/dr/rol[l].py"); do kill $p; done; sleep .5; rm -f busy_*; D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=64 ARENA=5
s() { c=$1; o=$2; b=$3; shift 3; (setsid nohup bash roll.sh $c /DATA/dexgym/wristobs/tmp/dr/$o.csv $D/new1_h1_41000_low.npz $b 640 "$@" > roll_$o.log 2>&1 < /dev/null &); }
s 1 g_r robot zero_15 calibration_3 lag_110
s 1 g_s robot pose_loss size_small arm_lag_140
s 0 g_t robot offset_2 pose_noise_2 kick_on
s 0 g_u robot pose_delay_3 zero_1 encoder_1
sleep 24; for r in r s t u; do tail -1 roll_g_$r.log | cut -c1-100; done; ls go busy* 2>/dev/null; date +%T

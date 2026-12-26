cd /DATA/dexgym/wristobs/tmp/dr; date +%T; rm -f busy_* smoke_*.csv; D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy; export EST=62 ARENA=6
s() { c=$1; o=$2; b=$3; shift 3; (setsid nohup bash roll.sh $c /DATA/dexgym/wristobs/tmp/dr/$o.csv $D/new1_h1_41000_low.npz $b 1536 "$@" > roll_$o.log 2>&1 < /dev/null &); }
s 1 g_a train base@7 base@9 base@11 base@13
s 1 g_b robot base hold mask_on friction_020 pose_loss
s 1 g_c robot strength_030 zero_3 hand_4 late_33 pose_bias_5
s 0 g_d train mask_off pose_measured base@8 push_off
s 0 g_e train strength_off zero_off friction_measured hand_off
s 0 g_f train base@10 late_off base@12 kick_off
sleep 38; for r in a b c d e f; do tail -1 roll_g_$r.log | cut -c1-150; done; free -m | sed -n 2p; nproc; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; date +%T; cat progress.txt | tail -1; cat go 2>/dev/null; ls busy* 2>/dev/null; pgrep -af "check_si[m]" | grep -oE "sim2sim/[a-z0-9_A-Z.-]+ " | sort | uniq -c

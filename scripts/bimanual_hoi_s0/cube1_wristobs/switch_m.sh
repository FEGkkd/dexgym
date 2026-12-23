# new1_m: new1_l from 23000 on, with a world model that is told finger strength, finger friction and joint friction (the policy is not).
# Not from 24000: between 23000 (8 of 16 tests complete) and 24000 (0 of 16, 0 of 16 even with the old errors) learning at the full gaps in a
# world model of one average hand made the policy worse; held fixed at full gaps the 23000 policy fails 53 times per iteration, the 24000 one 150.
# 250 updates from 23000: finger prediction error 0.28 told, 0.47 not told (logs/smoke_ctx1.log, smoke_ctx0.log).
# 500 iterations for the world model first; same settings otherwise; to 41000 (chris 2026-12-24 01:06).
cd /DATA/dexgym/wristobs; R=code/artifacts/cube_new1/runs; C=$R/new1_l/checkpoint_23000.pt
P=$(pgrep -f "runs/new1_[m] --iterations"); [ -z "$P" ] || { echo "stopping the start from 24000: $P"; kill $P; for i in $(seq 30); do kill -0 $P 2>/dev/null || break; sleep 2; done; sleep 4; }
[ ! -e $R/new1_m ] || { mv $R/new1_m $R/new1_m_from24000; mv $R/new1_m.args $R/new1_m_from24000.args; mv logs/new1_m.log logs/new1_m_from24000.log; }
HAND_CONTEXT=1 NAME=new1_m WARM=/DATA/dexgym/wristobs/$C WMO=23500 GAP_RAMP=0,1 END=41000 exec bash start_gap.sh > logs/new1_m.log 2>&1

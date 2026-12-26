# go_k5.sh: from-zero policy k4@15000 goes on with right (and left) middle, ring and little finger together reaching up to 5 deg less; starts when the last exam of k4 has left card 0
cd /DATA/dexgym/wristobs; until ! pgrep -f "watch_k1b.s[h] k4" >/dev/null || [ "$(grep -c "k4_20000" logs/watch_k4.log)" -ge 2 ]; do sleep 5; done
until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 5; done
(cd /DATA/dexgym/wristobs; HAND_REACH=-5,1 END=22000 nohup setsid bash code/scripts/bimanual_hoi_s0/cube1_wristobs/start_fine.sh k5 k4 15000 0 > logs/start_k5.log 2>&1 < /dev/null &)
sleep 60; sed -e 's/for M in mjw mjv; do echo "\(.*\)"; done$/for M in mjw mjv; do echo "\1"; done \&\& echo "$(date +%H:%M) short reach $(bash tmp\/mid4x.sh ${R}_$F)"/' tmp/watch_k1b.sh > tmp/watch_k5.sh; FIRST=16000 nohup setsid bash tmp/watch_k5.sh k5 > logs/watch_k5.log 2>&1 < /dev/null &

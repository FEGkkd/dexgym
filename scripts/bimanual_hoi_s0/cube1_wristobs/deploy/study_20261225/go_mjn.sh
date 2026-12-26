# refit of the two-arm simulation: after the exams of k6_19000; 3 rounds, about 18 min each
cd /DATA/dexgym/wristobs/tmp/ruler; for i in $(seq 180); do grep -q "arm k6_19000" ../../logs/watch_k6.log && break; sleep 5; done
bash eki_mjn.sh mjn 2; touch ../../logs/mjn.done

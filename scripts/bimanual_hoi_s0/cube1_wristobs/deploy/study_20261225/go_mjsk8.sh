# the selected hands for every k8 checkpoint, as soon as its other exams are done
cd /DATA/dexgym/wristobs; for K in 22000 23000 24000 25000 26000; do until grep -q "press.*k8_$K" logs/watch_k8.log; do pgrep -f "watch_k[8].sh" >/dev/null || exit; sleep 10; done; echo "$(date +%H:%M) mjs $(bash tmp/ruler/mjexam2.sh mjs 47 k8_$K)"; done

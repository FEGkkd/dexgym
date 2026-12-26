cd /DATA/dexgym/wristobs/tmp/dr; date +%T
[ -s pool.sh.new ] && mv pool.sh.new pool.sh; pgrep -af "^bash pool.sh" || { rm -f batch_000.json pool.at rest.json; (setsid nohup bash pool.sh > pool.log 2>&1 < /dev/null &); }
D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy
(setsid nohup bash roll.sh 1 /DATA/dexgym/wristobs/tmp/dr/robot_s39.csv $D/new1_s_39000_low.npz robot 1024 base friction_020 friction_025 friction_066 strength_030 strength_050 zero_3 hand_4 hold late_33 mask_on > roll_1.log 2>&1 < /dev/null &)
(setsid nohup bash roll.sh 0 /DATA/dexgym/wristobs/tmp/dr/train_s39.csv $D/new1_s_39000_low.npz train 1024 base zero_off strength_off mask_off hand_off friction_measured late_off > roll_0.log 2>&1 < /dev/null &)
sleep 27; tail -2 roll_1.log | cut -c1-300;  tail -2 roll_0.log | cut -c1-300; pgrep -af "^bash pool.sh"; cat pool.log; date +%T; pgrep -af "check_si[m]" | grep -oE "sim2sim/[a-z0-9_A-Z.-]+ " | sort | uniq -c; ls -t ../../logs | head -4; ls

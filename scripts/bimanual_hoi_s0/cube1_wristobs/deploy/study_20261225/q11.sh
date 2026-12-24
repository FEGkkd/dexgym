# confirmation on 64 other hands (second, separate fit of the two-arm simulation): were the averages only lucky on the first 64?
cd /DATA/dexgym/wristobs; for p in "kc_06000 kb_09000 kd_11000" "k1_06000 k1_09000 k1_10000" "fc_46000 v_42000" "s_39000 x_41000 h1_41000"; do bash tmp/ruler/mjexam.sh mjv 64 $p; sleep 4; done > logs/mjexam_mjv.log 2>&1; echo q11 done >> logs/mjexam_mjv.log

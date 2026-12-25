# the full recipe at the iterations where the lean one will be compared with it: both sets of 64 hands each
cd /DATA/dexgym/wristobs; (bash tmp/ruler/mjexam.sh mjw 64 k1_04000 k1_05000; sleep 3; bash tmp/ruler/mjexam.sh mjv 64 k1_04000 k1_05000; sleep 3; bash tmp/ruler/mjexam.sh mjv 64 k1_07000 k1_08000 k2_11000) > logs/mjexam_q12.log 2>&1; echo q12 done >> logs/mjexam_q12.log

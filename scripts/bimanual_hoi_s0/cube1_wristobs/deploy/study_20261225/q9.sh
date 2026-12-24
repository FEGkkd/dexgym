# one gap taken away at a time, corrected exam (no camera error), two middling policies, 64 hands each; small batches so that the checkpoints of the training get their turn
cd /DATA/dexgym/wristobs; bash tmp/ruler/mjexam.sh mjw 64 fb_43000 > logs/mjexam_fb.log 2>&1; sleep 3
for k in hard_early hand_offset arm_delay zero strength friction joint_fric vision start; do KEYS=$k TAGX=c0_${k}_ bash tmp/ruler/mjabl.sh mjw 64 fb_43000 x_41000; sleep 5; done
echo q9 done

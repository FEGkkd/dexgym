cd /DATA/dexgym/wristobs/code; S=scripts/bimanual_hoi_s0/cube1_wristobs
L=artifacts/cube_new1/deploy/new1_kd_11000_low.npz; [ -s $L ] || bash $S/sim2sim/run.sh ../deploy/swap_net.py artifacts/cube_new1/deploy/n15_s3_a.npz artifacts/cube_new1/runs/new1_kd/checkpoint_11000.actor.pt $L > ../logs/kd_export.log 2>&1
cd ..; bash tmp/ruler/mjexam.sh mjw 64 kd_11000 fc_48000 > logs/mjexam_kd.log 2>&1

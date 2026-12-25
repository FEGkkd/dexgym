# slowexp.sh RUN ITER OUTNAME: network RUN/ITER in the robot package of the slowed clip new1s (17.3 s); makes the base package once
cd /DATA/dexgym/wristobs/code; S=scripts/bimanual_hoi_s0/cube1_wristobs; R=$1; F=$(printf %05d $2); O=artifacts/cube_new1/deploy/new1_$3_low.npz; B=artifacts/cube_new1s/deploy/base.npz; mkdir -p artifacts/cube_new1s/deploy
if [ ! -s $B ]; then
  for T in new1 new1s; do TRAJ=$T CARD= nice -n 5 bash $S/remote.sh bash scripts/supermimic/host.sh $S/deploy/swap_clip.py artifacts/cube_new1/deploy/n15_s3_a.npz artifacts/cube_new1s/deploy/base_$T.npz 2>&1 | grep -vE "^Module|^Warp" | tail -3; done; mv artifacts/cube_new1s/deploy/base_new1s.npz $B; fi
bash $S/sim2sim/run.sh ../deploy/swap_net.py $B artifacts/cube_new1/runs/new1_$R/checkpoint_$F.actor.pt $O 2>&1 | tail -1

# 39000 flying itself as installed, normal friction, with everything it saw and wanted recorded: which input makes it lift and turn the left wrist at 7.5-8.0 s on the robot?
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; rm -f logs/clobs.done
env LITTLE=0.06,15 EXTRA='{"skin":[0.1,3],"until":450,"truth":1,"obs":1}' BAND_DEG=11.46 RUN=new1_s ITER=39000 GROUPS=corr SEED0=24 bash $D/gap_closed.sh cl_obs 6; echo done > logs/clobs.done

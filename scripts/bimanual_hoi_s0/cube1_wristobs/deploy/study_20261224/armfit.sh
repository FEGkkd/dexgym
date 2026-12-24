# the hands standing off against the block as fitted from the contacts of all 8 robot runs, on top of the installed correction (left +4 mm in y): does the free end sink at 8.2 s and does it stall at 11.5 s?
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; rm -f logs/armfit.done; F=0.6,4.2,-0.2,-1.6,-0.3,-1.5
env ARM_ADD=$F LITTLE=0.06,15 EXTRA='{"skin":[0.1,3],"until":625,"truth":1}' BAND_DEG=11.46 RUN=new1_s ITER=39000 GROUPS=corr SEED0=24 bash $D/gap_closed.sh arm_fit 4
env ARM_ADD=0.9,6.3,-0.3,-2.4,-0.4,-2.2 LITTLE=0.06,15 EXTRA='{"skin":[0.1,3],"until":625,"truth":1}' BAND_DEG=11.46 RUN=new1_s ITER=39000 GROUPS=corr SEED0=24 bash $D/gap_closed.sh arm_fit15 4
echo done > logs/armfit.done

# what the policy sees in the simulation when hands and block do exactly what they did on the robot (robot commands, block drawn along the robot's path all the way), with the installed corrections: 8 random robots each for G and H
import json,os,sys,numpy as np; sys.path.insert(0,'scripts/bimanual_hoi_s0/cube1_wristobs/deploy'); import gap_draw as g
H='/DATA/dexgym/wristobs/tmp/rep2/'; S=json.load(open(H+'starts.json')); J=[]; M=json.load(open('scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json')); K=dict(zero_deg=M['zero_deg'],hands_mm=[[.15,1.4,2.15],[-.15,-1.4,-2.15]],finger_band_deg=11.46)
for i in range(8):
    for r in 'GH': J.append(dict(g.robot(np.random.default_rng([91,i]),False),noise=1,cal_mm=2,cal_deg=1.2,age_ms=[30,60],even=1,guard=1,vel=30,slow='fit',bundle=sys.argv[1],correct=K,name=f's_{i}_{r}',seed=950+i,start=S[r],replay=H+r+'.npy',pull=[H+r+'_cube.npy',2,625],until=625,skin=[.1,3],obs=1,hkv=[.4,.25],hfric=[round(max(x,.6)*1.35,2) for x in M['friction_deg']]))
print(json.dumps(J))

# the policy takes over late on the robot's own path (run H, not used for training): from 8.4, 9.4, 10.4 or 11.4 s on it has to bring the block back and finish
import json,os,sys,numpy as np; sys.path.insert(0,'scripts/bimanual_hoi_s0/cube1_wristobs/deploy'); import gap_draw as g
H='/DATA/dexgym/wristobs/tmp/rep2/'; S=json.load(open(H+'starts.json')); J=[]; M=json.load(open('scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json')); K=dict(zero_deg=M['zero_deg'],hands_mm=[[.15,1.4,2.15],[-.15,-1.4,-2.15]],finger_band_deg=11.46)
for t in (420,470,520,570):
    for i in range(8): J.append(dict(g.robot(np.random.default_rng([91,i]),False),noise=1,cal_mm=2,cal_deg=1.2,age_ms=[30,60],even=1,guard=1,vel=30,slow='fit',bundle=sys.argv[1],correct=K,name=f'p{t}_{i}_H',seed=950+i,start=S['H'],replay=H+'H.npy',replay_until=t,pull=[H+'H_cube.npy',2,t],skin=[.1,3]))
print(json.dumps(J))

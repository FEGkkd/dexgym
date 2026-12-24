# start states for training: 24 random robots (as measured) drawn along the path of run G from the start to 13.6 s with its own commands; every state the simulated hands and block pass through on the way
import json,os,sys,numpy as np; sys.path.insert(0,'scripts/bimanual_hoi_s0/cube1_wristobs/deploy'); import gap_draw as g
H='/DATA/dexgym/wristobs/tmp/rep2/'; S=json.load(open(H+'starts.json')); J=[]
for i in range(24): J.append(dict(g.robot(np.random.default_rng([55,i]),False),noise=0,cal_mm=0,cal_deg=0,vel=30,slow='fit',bundle=sys.argv[1],until=680,name=f'p680_{i:02d}_G',seed=970+i,start=S['G'],replay=H+'G.npy',pull=[H+'G_cube.npy',2,680],skin=[.1,3],truth=1))
print(json.dumps(J))

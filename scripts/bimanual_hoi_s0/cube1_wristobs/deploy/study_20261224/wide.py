import json,os,sys,numpy as np; sys.path.insert(0,'scripts/bimanual_hoi_s0/cube1_wristobs/deploy'); import gap_draw as g
H='/DATA/dexgym/wristobs/tmp/rep2/'; S=json.load(open(H+'starts.json')); J=[]
for i in range(48):
    u=np.random.default_rng([4711,i]); r='GH'[i%2]; q=g.robot(np.random.default_rng([78,i]),False); lo,hi=np.log(.15),np.log(1.2)
    q['by_name']={k:[round(float(np.exp(u.uniform(lo,hi))),3),0] for k in q['by_name']}; q['tors']=round(float(u.choice([0,u.uniform(.001,.012)])),4) or None
    q['hkp']=(np.array(q['hkp'])*np.repeat(u.uniform(.5,1.3,10),4)).round(3).tolist(); q['zero']=(np.array(q['zero'])+u.normal(size=40)*1.5).round(2).tolist(); q['arm_mm']=(np.array(q['arm_mm'])+u.normal(size=(2,3))*2.5).round(2).tolist(); q['hlag']=(np.array(q['hlag'])*u.uniform(.5,2)).round(4).tolist()
    J.append(dict(q,noise=0,cal_mm=0,cal_deg=0,vel=30,slow='fit',bundle=sys.argv[1],until=442,name=f'w_{i:02d}_{r}',seed=900+i,start=S[r],replay=H+r+'.npy',pull=[H+r+'_cube.npy',2,405],skin=[.1,float(u.choice([1,2,3,4]))],grams=round(float(u.uniform(60,80)),1)))
print(json.dumps(J))

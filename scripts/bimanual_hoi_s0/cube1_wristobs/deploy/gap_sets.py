# random gap sets: samp.py N SEED OUT.json   (seed 1: first round with finger thickness; seed 2 and up: measured ranges, no finger thickness; seed 3 and up: also another friction on every finger)
import json,sys,numpy as np
n,seed=int(sys.argv[1]),int(sys.argv[2]); rng=np.random.default_rng(seed); out={}
for i in range(n):
    if seed==1:
        w=[(np.r_[rng.normal(size=3)*4,rng.normal(size=3)*1.5]).round(2).tolist() for _ in range(2)]
        out[f's{seed}x{i:03d}']=dict(wrist=w,zero=round(float(rng.normal()*2.5),2),mu=round(float(rng.uniform(.3,.55)),3),glove=[round(float(g:=rng.uniform(0,1.5)),2),round(float(g+.5),2)],hkp=[round(float(rng.uniform(.3,1.)),2),1.,1.,1.],hfric=round(float(rng.uniform(.7,1.8)),2),amps=1.5,hlag=round(float(rng.uniform(0,.02)),3))
    else:
        w=[(np.r_[rng.normal(size=3)*3,rng.normal(size=3)*1.]).round(2).tolist() for _ in range(2)]
        out[f's{seed}x{i:03d}']=dict(wrist=w,zero=round(float(rng.normal()*1.5),2),mu=round(float(rng.uniform(.3,.53)),3),hkp=[round(float(rng.uniform(.3,.8)),2),*[round(float(x),2) for x in rng.uniform(.6,1.2,3)]],hfric=round(float(rng.uniform(.8,1.6)),2),amps=1.5,hlag=round(float(rng.uniform(0,.015)),3),start_add=np.r_[rng.normal(size=3)*1.5,rng.normal(size=3)*2.].round(2).tolist())
if seed>=3:   # friction differs from finger to finger, as chris measured 0.317, 0.487 and 0.537 in different trials
    for v in out.values(): v['by_name']={f'{h}_finger{f}_':[round(float(rng.choice([.317,.487,.537])),3),0] for h in 'lr' for f in range(1,6)}
json.dump(out,open(sys.argv[3],'w'))

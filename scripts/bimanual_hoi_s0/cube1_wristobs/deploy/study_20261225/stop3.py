# the second turn (4.4-4.9 s) in all runs with an arm stop there and in those without: right wrist joints, commanded path speed and reversal
import numpy as np
from pathlib import Path
B=Path("/DATA/dexgym/wristobs/tmp/flip/runs")
def rq(q): x,y,z,w=np.moveaxis(q,-1,0); return x,y,z,w
def ang(a,b): d=np.abs((a*b).sum(-1)).clip(0,1); return np.degrees(2*np.arccos(d))
for r,t in (("20261225T180143","k6_20000 STOP"),("20261225T142621","k4_15000 STOP"),("20261225T142749","k4_15000 STOP"),("20261225T142514","k4_15000 ok"),("20261225T142924","k4_15000 ok"),("20261225T131022","fc46 ok"),("20261225T131343","fc46 ok"),("20261225T131628","fc46 ok"),("20261225T131755","fc46 ok")):
    d=B/r; i=np.load(d/"info.npy"); n=int((i[:,0]>0).sum()); J=np.degrees(np.load(d/"joints.npy")[:n]); q=J[:,7:14]; v=np.gradient(q,axis=0)*50; C=np.load(d/"cmd.npy")[:n]; w=C[:,7:14]; s=ang(w[1:,3:],w[:-1,3:])*50; p=np.linalg.norm(np.diff(w[:,:3],axis=0),axis=1)*50*1000
    a,b=220,min(n,248); k=np.abs(v[a:b]).argmax(0)+a
    print(t.ljust(14),"n",n,"| R5 deg/s 4.56-4.8 s"," ".join("%4.0f"%x for x in v[228:min(n,241):2,4]),"| R6"," ".join("%4.0f"%x for x in v[228:min(n,241):2,5]),"| R7"," ".join("%4.0f"%x for x in v[228:min(n,241):2,6]),"| cmd rot deg/s"," ".join("%3.0f"%x for x in s[228:min(n-1,241):2]))

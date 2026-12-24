# facts table of GPU conditions: s39 / h1 / x41 by phase, lag at 5.5-6.1 s, and the robot-like signature of the late loss (long axis > +15 deg behind at 10.9 s, block > 5 mm high at 10.5 s)
import sys; sys.path.insert(0,"."); from a9 import *; from a7 import load,out
print("robot: s39 first turn lost 0/12, lag 7/12, late lost 4/4; h1 late lost 0/7; x41 first turn stuck 2/2; signature in 3-4 of 4 s39, 0 of 7 h1")
for f in sys.argv[1:]:
    G,A,_=load([f]); n=G.shape[1]; late,early=out(G,A); X=[simf(f,p) for p in (0,1,2)]; iz=NAMES.index("block rz"); hz=NAMES.index("block z"); deg=[np.load(f)["z"][p][...,0].astype(float) for p in (0,1,2)]
    pad=lambda Y: Y if Y.shape[1]>=120 else np.concatenate([Y,np.full((n,120-Y.shape[1],Y.shape[2]),np.nan)],1); X=[pad(x) for x in X]
    sig=[(np.nanmax(x[:,107:112,iz],1)>15)&(np.nanmax(x[:,102:107,hz],1)>5) for x in X]; behind=[np.nanmax(x[:,107:112,iz],1)>15 for x in X]; al=~early[0]; lag=(np.nanmax(deg[0][:,54:61],1)>35)&al; mid=(~G[0])&(A[0]>=5.8)&(A[0]<9.5)
    a9_=al&~mid; h9=(~early[1])&~((~G[1])&(A[1]>=5.8)&(A[1]<9.5)); st=early[2]|(np.nanmax(deg[2][:,20:58],1)>50); p=lambda a,b: "%4d/%-4d %3.0f%%"%(a.sum(),b.sum(),100*a.sum()/max(b.sum(),1))
    print("%-24s | s39 first turn lost %s | lag %s | s39 late %s | h1 late %s | x41 first turn lost %s, or >50 deg off %s | long axis behind s39 %d h1 %d x41 %d, signature s39 %d h1 %d | s39 late & h1 ok %d, reverse %d"%(f.split("/")[-1][2:-4],p(early[0],np.ones(n,bool)),p(lag,al),p(late[0]&a9_,a9_),p(late[1]&h9,h9),p(early[2],np.ones(n,bool)),p(st,np.ones(n,bool)),(behind[0]&a9_).sum(),(behind[1]&h9).sum(),behind[2].sum(),(sig[0]&a9_).sum(),(sig[1]&h9).sum(),(late[0]&G[1]).sum(),(late[1]&G[0]).sum()))

import lib; lib.SUC=["172811"]; lib.NOON=[]
from lib import *; from q4 import blk,err; from whysum import left_z; Wm=WR[:3,:3]
for r in ["164723","172811"]:
    o=rec(r); c,ok=blk(o); mm,rv=err(c); e=np.linalg.norm(rv,axis=1); n=len(c); i=np.arange(90,120); g=i-9; l=np.degrees(o["cmd"][:,14:]-o["joints"][:,14:])[385:391].mean(0)
    print(r,n,"start %.0f mm"%np.median(mm[3:10]),np.median(rv[3:10],0).round(0),"R wrist height 1.8-2.4 s %.1f"%(1e3*(o["wrist"][i,1,:3]-wref[g,1,:3])@Wm.T)[:,2].mean(),"load thumb0 thumb1 ring0",l[[20,21,32]].round(1),"left end lowest 8.2-8.8 s %.0f"%min(left_z(c[k+2],k) for k in range(410,440,2)),"err at 4 4.5 5 5.5 6 6.5 8 8.5 9.5 10 11 12 end",[int(round(e[int(t*50)])) for t in (4,4.5,5,5.5,6,6.5,8,8.5,9.5,10,11,12)]+[int(round(np.median(e[-5:])))],"age max %.0f"%o["info"][:n,2].max())
from scipy.stats import fisher_exact as F, binomtest as B
print("6/7",B(6,7).proportion_ci(),"6/6",B(6,6).proportion_ci(),"8/8",B(8,8).proportion_ci(),"6/6 vs 0/2",F([[6,0],[0,2]])[1],"8/8 vs 0/2",F([[8,0],[0,2]])[1])
for r in lib.__dict__ and ["130614","130909","163822","164134","164342","164458","164723","172811"]:
    o=rec(r); c,ok=blk(o); print(r,"left end lowest 8.2-8.8 s %.0f mm"%min(left_z(c[k+2],k) for k in range(410,440,2)),end="; ")

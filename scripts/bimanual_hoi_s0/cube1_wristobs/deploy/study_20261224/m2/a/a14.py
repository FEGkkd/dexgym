# the simulated late losses of s39000 against the real ones: block error (own axes), height, hands that hold it, right middle and thumb load, 9.5-13 s
import sys; sys.path.insert(0,"."); from a9 import *; from a7 import load,out
f=sys.argv[1]; G,A,N=load([f]); late,early=out(G,A); X=simf(f,0); H=simf(f,1); m=late[0]&G[1]; ok=G[0]&G[1]; at=A[0]
iz=NAMES.index("block rz"); ix=NAMES.index("block rx"); iy=NAMES.index("block ry"); hz=NAMES.index("block z"); lm=NAMES.index("load Rmiddle2"); lt=NAMES.index("load Rthumb1")
R_={r:robf(r) for r in ("130614","130909","175227","175429")}
print(f,"late loss with h1 ok",m.sum()); T=[95,100,104,108,112,116,120,122,124,126,130,140]
print("time".ljust(26)," ".join("%6.1f"%((5*t+4)/50) for t in T))
def row(l,Y,i,ag=np.nanmedian): print(l.ljust(26)," ".join("%6.1f"%ag(Y[:,t,i]) if np.isfinite(Y[:,t,i]).any() else "     -" for t in T))
pad=lambda x: np.r_[x[:142],np.full((max(0,142-len(x)),x.shape[1]),np.nan)]; TT=X.shape[1]; T=[t for t in T if t<TT]; RR=np.array([pad(x) for x in R_.values()])
for l,i in (("err long axis",iz),("err x",ix),("err y",iy),("height mm",hz),("load Rmiddle j3",lm),("load Rthumb j2",lt)):
    row("sim s39 lost  "+l,X[m],i); row("sim s39 ok    "+l,X[ok],i); row("robot s39     "+l,RR,i)
z=X[m][:,:,iz]; e=np.nanmax(np.abs(z[:,100:]),1); print("sign of the long-axis error at the last recorded control: positive",(np.array([q[np.isfinite(q)][-1] for q in z])>0).sum(),"of",m.sum(),"; reached 45 deg before the end",(e>45).sum(),"; block more than 60 mm away",(np.nanmax(np.linalg.norm(X[m][:,100:,NAMES.index('block x'):NAMES.index('block x')+3],axis=2),1)>60).sum(),"; still there at the end, only turned",((at[m]<0)).sum())

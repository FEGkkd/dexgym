# as armfit3, with a limit on the joint acceleration: does it explain the extra error after a hard reversal?
import numpy as np, json, os, sys
W="/DATA/dexgym/wristobs/"; A=W+"code/artifacts/cube_new1/sim2sim/armrep2/"; D=json.load(open(W+"tmp/armrep/dirs.json")); T=.004; j=int(sys.argv[1])
C,Q,M,N=[],[],[],[]
for r in sorted(os.listdir(A)):
    if not os.path.exists(A+r+"/arms.npy"): continue
    a=np.degrees(np.load(A+r+"/arms.npy")); d=D[r]; q=np.degrees(np.load(d+"joints.npy")[:,j]); n=int((np.load(d+"info.npy")[:,0]>0).sum()); m=min(n,len(a)//5); c=np.full(3600,a[m*5-1,j]); c[:m*5]=a[:m*5,j]; x=np.full(720,np.nan); x[:m]=q[:m]; C.append(c); Q.append(x); M.append(m); N.append(r[-6:])
C,Q=np.array(C),np.array(Q); v=np.gradient(C,axis=1)/T; k=25
turn=np.zeros_like(C); turn[:,2*k:]=np.minimum(np.abs(v[:,2*k:]),np.abs(v[:,:-2*k]))*(np.sign(v[:,2*k:])!=np.sign(v[:,:-2*k]))
late=np.zeros_like(Q,bool)
for i in range(len(C)):
    for t in np.where(turn[i,::5]>35)[0]: late[i,max(t-3,0):t+8]=True
late&=np.isfinite(Q); allw=np.isfinite(Q); allw[:,:10]=False
P=[(d,w,z,am) for d in (.032,.04,.048,.056) for w in (30,40,60,90) for z in (.85,1.,1.2,1.5) for am in (400,600,800,1000,1300,1700,2500,1e9)]; p=np.array(P); w2=(p[:,1]**2)[None]; dz=(2*p[:,2]*p[:,1])[None]; am=p[:,3][None]; x=np.repeat(C[:,:1],len(P),1); u=np.zeros_like(x); K=np.round(p[:,0]/T).astype(int); O=np.empty((C.shape[0],720,len(P)),np.float32)
for i in range(3600):
    if i%5==0: O[:,i//5]=x
    g=C[:,np.maximum(i-K,0)]; u+=T*np.clip(w2*(g-x)-dz*u,-am,am); x=x+T*u
E=O-Q[:,:,None]; ea=np.sqrt(np.nanmean(np.where(allw[:,:,None],E,np.nan)**2,(0,1))); el=np.sqrt(np.nanmean(np.where(late[:,:,None],E,np.nan)**2,(0,1))); s=np.argsort(ea+el)
print("LR"[j//7]+str(j%7+1),"controls after a hard reversal",int(late.sum()),"| best with limit",[tuple(float(y) for y in P[i])+(round(float(ea[i]),3),round(float(el[i]),3)) for i in s[:3]]); f=[i for i in s if P[i][3]>1e8][:1]; print("   best without",[tuple(float(y) for y in P[i][:3])+(round(float(ea[i]),3),round(float(el[i]),3)) for i in f])
i=s[0]; c5=C[:,::5]; e=c5-O[:,:,i]; er=c5-Q
for n,(a,b,l) in enumerate(zip(e,er,late)):
    if l.any(): print("  ",N[n],"mean error size after reversals: recorded %.2f model %.2f | largest: recorded %.2f model %.2f at %.2f s"%(np.abs(b[l]).mean(),np.abs(a[l]).mean(),np.abs(b[l]).max(),np.abs(a[l]).max(),np.where(l)[0][np.abs(a[l]).argmax()]*.02))

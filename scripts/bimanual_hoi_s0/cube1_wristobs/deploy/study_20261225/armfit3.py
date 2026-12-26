# response of the REAL arm to the controller's joint command (command from the replay of the robot runs through the robot's own controller code), against the lab's arm; leave-one-run-out
import numpy as np, os, json
W="/DATA/dexgym/wristobs/"; A=W+"code/artifacts/cube_new1/sim2sim/armrep2/"; D=json.load(open(W+"tmp/armrep/dirs.json")); T=.004
def load(r):
    a=np.degrees(np.load(A+r+"/arms.npy")); d=D[r]; q=np.degrees(np.load(d+"joints.npy")[:,:14]); n=int((np.load(d+"info.npy")[:,0]>0).sum()); st=np.load(d+"stamps.npy")[:n,0]; st=(st-st[0])/(1e9 if st[-1]>1e12 else 1.)
    m=min(n,len(a)//5); return a[:,:14],a[:,14:],q[:m],m,st[:m]
R={r:load(r) for r in sorted(os.listdir(A)) if os.path.exists(A+r+"/arms.npy")}
print({r[-6:]:(v[3],round(float(v[4][-1]-(v[3]-1)*.02),3)) for r,v in R.items()})
from scipy.signal import cont2discrete, lfilter, lfilter_zi
from multiprocessing import Pool
def sim(c,delay,w,z):  # second order after a delay, 250 Hz
    k=int(round(delay/T)); u=np.concatenate([np.repeat(c[:1],k),c[:len(c)-k]]) if k else c; b,a,_=cont2discrete(([w*w],[1,2*z*w,w*w]),T); b=b.ravel(); return lfilter(b,a,u,zi=lfilter_zi(b,a)*u[0])[0]
def fit(j):
    g=[]
    for delay in np.arange(.0,.093,.004):
        for w in (12,16,20,25,30,40,60,90):
            for z in (.6,.7,.85,1.,1.2,1.5):
                e=0; n=0
                for r,(c,s,q,m,st) in R.items(): x=sim(c[:m*5,j],delay,w,z)[::5]; e+=((x[10:]-q[10:,j])**2).sum(); n+=m-10
                g.append((np.sqrt(e/n),delay,w,z))
    g.sort(); es=np.sqrt(sum(((s[:m*5:5,j]-q[:,j])[10:]**2).sum() for c,s,q,m,st in R.values())/sum(m-10 for _,_,_,m,_ in R.values())); return j,es,g[:3]
best={}
with Pool(7) as p:
    for j,es,g in p.imap(fit,range(14)): best[j]=g[0]; print("LR"[j//7]+str(j%7+1),"lab rms %.2f deg"%es,"| fit rms %.2f delay %.0f ms w %d z %.2f"%(g[0][0],g[0][1]*1e3,g[0][2],g[0][3]),"| next",[tuple(float(y) for y in np.round(x,3)) for x in g[1:3]],flush=True)
json.dump({str(k):[float(x) for x in v[1:]] for k,v in best.items()},open(W+"tmp/m2/armfit3.json","w"))
# what the controller would see: its command against the fitted joints; and against the recorded ones; largest error around each stop
for r,(c,s,q,m,st) in R.items():
    x=np.stack([sim(c[:,j],*best[j][1:]) for j in range(14)],1); e=np.abs(c-x); er=np.abs(c[:m*5:5]-q); el=np.abs(c-s); k=np.unravel_index(e[:m*5].argmax(),(m*5,14)); kr=np.unravel_index(er.argmax(),er.shape)
    print(r[-6:],"n",m,"| largest error: lab %.2f"%el[:m*5].max(),"| fitted %.2f %s at %.2f s"%(e[:m*5].max(),"LR"[k[1]//7]+str(k[1]%7+1),k[0]*T),"| recorded joints %.2f %s at %.2f s"%(er.max(),"LR"[kr[1]//7]+str(kr[1]%7+1),kr[0]*.02),"| s over 4.8: fitted %.2f recorded %.2f"%((e[:m*5].max(1)>4.8).sum()*T,(er.max(1)>4.8).sum()*.02),"| last 0.1 s: fitted %.2f recorded %.2f"%(e[m*5-25:m*5].max(),er[-5:].max()) if m<700 else "")

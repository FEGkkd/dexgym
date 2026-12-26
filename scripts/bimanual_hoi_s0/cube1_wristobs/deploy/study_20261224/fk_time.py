# error against the reference over time: failed and successful exam runs at x2/x3, and how fast the reference turns
import numpy as np,json,sys
S='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'
src=open('/DATA/dexgym/wristobs/tmp/mode.py').read().split("X,Y,L")[0]; exec(src)
ang=lambda a,b:np.degrees(2*np.arccos(np.clip(np.abs((a*b).sum(-1)),0,1)))
q=oref[:,3:7]; sp=ang(q[1:],q[:-1])*50
for g in (sys.argv[1].split('+'),):
    E=[];G=[];C=[]
    for t in g:
        for j in json.load(open(S+t+'/stick.json')):
            h=np.load(S+t+'/'+j['name']+'/hands.npz'); e=h['err']; n=len(e); G.append(n>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60); E.append(np.concatenate([e[:,1],np.full(714,np.nan)])[:714]); C.append(np.concatenate([e[:,0],np.full(714,np.nan)])[:714])
    E,G,C=np.array(E),np.array(G),np.array(C)
    print('t s | ref speed deg/s | rot err success 50/90 | failed 25/50/75 (still running) | pos err success, failed mm | P(success | err>15, 15-25, >25 now)')
    for t in np.arange(4,14.2,.5):
        i=int(t*50); r=max(i-9,0); f=~G&np.isfinite(E[:,i]); b=lambda m:'%d/%d'%(G[m].sum(),m.sum()); x=E[:,i]
        print('%5.1f | %4.0f | %3.0f %3.0f | %3.0f %3.0f %3.0f (%d) | %3.0f %3.0f | %s %s %s'%(t,sp[r:r+25].mean(),*np.nanpercentile(E[G,i],[50,90]),*(np.percentile(E[f,i],[25,50,75]) if f.any() else (0,0,0)),f.sum(),np.nanmedian(C[G,i]),np.nanmedian(C[f,i]) if f.any() else 0,b(x<15),b((x>=15)&(x<25)),b(x>=25)))

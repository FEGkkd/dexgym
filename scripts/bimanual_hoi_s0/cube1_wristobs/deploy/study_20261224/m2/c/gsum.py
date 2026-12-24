import numpy as np,sys
z=np.load('/DATA/dexgym/wristobs/tmp/m2/c/'+sys.argv[1]+'.npz'); m=int(z['m']); R=z['rec']; tab={}
for i,n in enumerate(z['names']):
    c,p=n.split(' | '); r=R[i*m:i*m+m]; al=r[...,-1]>0; rot=np.linalg.norm(r[...,:3],axis=-1); rot=np.where(al,rot,180.); k=min(58,rot.shape[1]-1); w=rot[:,30:k+1]
    tab.setdefault(c,{})[p]='stuck %2d lag %2d Rz %4.1f'%((rot[:,k]>60).sum(),((rot[:,k-3]>30)&(rot[:,k]<=60)).sum(),np.median(r[:,18:25,11]))   # stuck: more than 60 deg off or lost at 5.8 s; lag: more than 30 deg off at 5.5 s but not stuck
P=list(next(iter(tab.values()))); print('of',m,'robots','condition'.ljust(22),' | '.join(p.ljust(24) for p in P))
for c,d in tab.items(): print(c.ljust(34),' | '.join(d[p].ljust(24) for p in P))

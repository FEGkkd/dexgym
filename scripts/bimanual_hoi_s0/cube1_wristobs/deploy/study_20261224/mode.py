# do the simulated runs whose left end sinks fail the same way as the robot? wrists, block and finger loads, sinking runs against the others and the robot
import numpy as np,glob,sys
src=open('/DATA/dexgym/wristobs/tmp/wtruth.py').read().split("D=[]\n")[0]; exec(src); W=b['world_from_reference'].astype(float)
def left_z(c,i):
    g=max(i-9,0); A=Rot.from_quat(c[3:7]).as_matrix()[:,2]; s=np.sign((ref[g,0,:3]-ref[g,1,:3])@A); e=W[:3,:3]@(c[:3]+s*.05*A); o=oref[g]; B_=Rot.from_quat(o[3:7]).as_matrix()[:,2]; s=np.sign((ref[g,0,:3]-ref[g,1,:3])@B_); return 1e3*(e-W[:3,:3]@(o[:3]+s*.05*B_))[2]
X,Y,L,NM,Q0=[],[],[],[],[]
for g in sys.argv[1:]:
    for d in sorted(glob.glob(S+g+'/*')):
        try: t=np.load(d+'/truth.npy'); h=np.degrees(np.load(d+'/hands.npz')['hands'])
        except Exception: continue
        if len(t)<430: continue
        X.append(all_(t[:,40:54],t[:,54:61])); Y.append(min(left_z(t[i,54:61],i) for i in (412,416,420,424))); L.append(h[:620,:40][385:395].mean(0)-h[:620,40:][385:395].mean(0)); Q0.append((h[395,40:]-h[382,40:])/.26); NM.append(g+'/'+d.split('/')[-1])
X,Y,L,Q0=np.array(X),np.array(Y),np.array(L),np.array(Q0); k=Y<-13; print(len(Y),'runs,',k.sum(),'sink:',[f'{n} {y:.0f}' for n,y in zip(np.array(NM)[k],Y[k])])
c=[2,3,5,6,7,8,9,10,13,14,16,17]
print('time  '+' '.join('%14s'%n[j] if 0 else '%12s'%['Lx','Ly','Lz','Lrx','Lry','Lrz','Rx','Ry','Rz','Rrx','Rry','Rrz','bx','by','bz','brx','bry','brz'][j] for j in c),'  robot mean | sinking | others')
for t in (375,385,390,395,400,405,410,415,420): print('%.2f'%(t/50),' '.join('%3.0f|%3.0f|%3.0f '%((B[0][t,j]+B[1][t,j])/2,np.nanmedian(X[k,t,j]),np.nanmedian(X[~k,t,j])) for j in c))
r=np.mean([(rob[q]['cf']-rob[q]['q'])[385:395].mean(0) for q in 'GH'],0); print('load at 7.7-7.9 s:',' '.join('%s %.0f|%.0f|%.0f'%(N[j],r[j],np.median(L[k,j]),np.median(L[~k,j])) for j in (1,8,12,16,18,20,22,24,28,32,36)))
r=np.mean([(rob[q]['q'][395]-rob[q]['q'][382])/.26 for q in 'GH'],0); print('finger speed 7.64-7.9 s, deg/s:',' '.join('%s %.0f|%.0f|%.0f'%(N[j],r[j],np.median(Q0[k,j]),np.median(Q0[~k,j])) for j in (20,21,22,23,24,28,32,33,36)))

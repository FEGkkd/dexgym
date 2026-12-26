# one count for every test group: runs whose left end is more than 12 mm below the reference at some time between 8.2 and 8.5 s, out of the runs that got to 8.2 s (robot: 2 of 2, -20 and -23 mm)
import numpy as np,glob,sys
src=open('/DATA/dexgym/wristobs/tmp/mode.py').read().split("X,Y,L")[0]; exec(src)
def count(path,key):
    v=[]
    for d in path:
        try: c=np.load(d+'/hands.npz')['cube']
        except Exception: continue
        if len(c)>424: v.append(min(left_z(c[i],i) for i in range(410,426,2)))
    return np.array(v)
for a in sys.argv[1:]:
    p=[d for g in a.split('+') for d in sorted(glob.glob(S+g+'/*'))]; v=count(p,0); print('%-60s runs %d, of them to 8.5 s %d, sink >12 mm: %d, > 18 mm: %d, median %.0f'%(a,len(p),len(v),(v<-12).sum(),(v<-18).sum(),np.median(v)))
for r in 'GH': o=np.load(f'/DATA/dexgym/wristobs/tmp/rep2/{r}_cube.npy'); print('robot',r,round(min(left_z(o[i+2],i) for i in range(410,426,2))))

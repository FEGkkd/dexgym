# over all simulated runs of 39000 flying itself: what predicts that the left end of the block sinks at 8.4 s? finger load (command minus angle) at 7.6-8.0 s, and is the robot's load there in the runs that sink?
import numpy as np,glob,os; from scipy.spatial.transform import Rotation as Rot
exec(open('/DATA/dexgym/wristobs/tmp/zs.py').read().split("sim=[]")[0]); W=b['world_from_reference'].astype(float)
def left_z(c,i):
    A=Rot.from_quat(c[3:7]).as_matrix()[:,2]; g=max(i-9,0); s=np.sign((ref[g,0,:3]-ref[g,1,:3])@A); e=W[:3,:3]@(c[:3]+s*.05*A); o=oref[g]; B=Rot.from_quat(o[3:7]).as_matrix()[:,2]; s=np.sign((ref[g,0,:3]-ref[g,1,:3])@B); return 1e3*(e-W[:3,:3]@(o[:3]+s*.05*B))
F,Y,G=[],[],[]
for g in os.environ['GS'].split(','):
    for d in sorted(glob.glob(S+g+'/*')):
        try: z=np.load(d+'/hands.npz'); h,c=z['hands'],z['cube']
        except Exception: continue
        if len(h)<425: continue
        e=np.degrees(h[:,:40]-h[:,40:]); F.append(np.r_[e[380:400].mean(0),e[350:375].mean(0)]); Y.append(np.mean([left_z(c[i],i)[2] for i in (418,420,422)])); G.append(g)
F,Y,G=np.array(F),np.array(Y),np.array(G); print(len(Y),'runs; left end at 8.4 s against the reference, mm: 5/50/95 %',np.percentile(Y,[5,50,95]).round(1),'sunk over 12:',(Y<-12).sum())
rb=np.array([np.r_[(rob[r]['cf']-rob[r]['q'])[380:400].mean(0),(rob[r]['cf']-rob[r]['q'])[350:375].mean(0)] for r in 'GH']); lo,hi=np.percentile(F,[1,99],0); names=[n+' 7.6-8.0' for n in N]+[n+' 7.0-7.5' for n in N]
c=np.array([np.corrcoef(F[:,j],Y)[0,1] for j in range(80)]); i=np.argsort(-np.abs(c))[:12]
print('strongest links to sinking (correlation; robot G/H; median of runs that sink / that do not):'); [print('  %-20s %+.2f  robot %.1f/%.1f  sink %.1f  not %.1f'%(names[j],c[j],rb[0,j],rb[1,j],np.median(F[Y<-12,j]),np.median(F[Y>-6,j]))) for j in i]
print('robot outside the 1-99 % range of all these runs:',['%s %.1f/%.1f [%.1f,%.1f]'%(names[j],rb[0,j],rb[1,j],lo[j],hi[j]) for j in range(80) if min(rb[:,j])>hi[j]+.3 or max(rb[:,j])<lo[j]-.3])
sd=F.std(0)+.3; dist=np.array([np.sqrt((((F[:,:40]-r[:40])/sd[:40])**2).mean(1)) for r in rb]).mean(0); k=np.argsort(dist)[:25]; print('25 runs whose finger loads at 7.6-8.0 s are closest to the robot: left end',np.sort(Y[k]).round(0).tolist(),'from',{g:int((G[k]==g).sum()) for g in set(G[k])},'| distance best %.2f median %.2f'%(dist.min(),np.median(dist)))

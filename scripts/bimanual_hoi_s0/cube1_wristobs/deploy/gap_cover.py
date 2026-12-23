# gap_cover.py [TAG]: do the random gaps cover the robot runs? per run: distribution of the simulated turn at 4 s, share of draws within 15 deg, and the common draw that fits all six best
import numpy as np,glob,os,json,sys; from collections import defaultdict; from scipy.spatial.transform import Rotation as Rot; from scipy.stats import spearmanr
R='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'; H='/DATA/dexgym/wristobs/tmp/rep/'; TAG=(sys.argv[1:] or ['gapr'])[0]; K=json.load(open(f'/DATA/dexgym/wristobs/tmp/{TAG}.json')); D=defaultdict(dict)
def turn(c): M=Rot.from_quat(c[:,3:7]); return np.r_[0,np.cumsum((M[:-1].inv()*M[1:]).as_rotvec(degrees=True)[:,2])]
Q={k:np.load(f'{H}{k}_cube.npy') for k in 'ABCDEF'}; T={k:float(np.median(turn(Q[k])[min(200,len(Q[k])-3)-2:][:5])) for k in Q}; when=dict(A='20:40',B='21:02',C='22:18',D='22:27',E='22:37',F='22:52')
for f in glob.glob(R+TAG+'/*/hands.npz')+glob.glob(R+TAG+'_*/*/hands.npz'):
    s,k=os.path.basename(os.path.dirname(f)).rsplit('_',1); c=np.load(f)['cube']; m=min(len(c),len(Q[k]),240); e=np.degrees((Rot.from_quat(c[:m,3:7]).inv()*Rot.from_quat(Q[k][:m,3:7])).magnitude()); D[s][k]=(e[100:].mean() if m>100 else 90,turn(c)[min(200,m-1)])
S=[s for s in D if len(D[s])==6]; print(len(S),'draws')
for k in 'ABCDEF':
    t=np.array([D[s][k][1] for s in S]); e=np.array([D[s][k][0] for s in S]); print(when[k],'robot %3.0f | sim 10/50/90%% %3.0f %3.0f %3.0f | under 45 deg %2.0f%% | turn within 15 deg of the robot %2.0f%% | mean difference under 15 deg %2.0f%%, best %2.0f'%(T[k],*np.percentile(t,[10,50,90]),100*(t<45).mean(),100*(abs(t-T[k])<15).mean(),100*(e<15).mean(),e.min()))
F={s:np.mean([D[s][k][0] for k in D[s]]) for s in S}; o=sorted(F,key=F.get); print('mean difference over draws: best %.0f median %.0f'%(F[o[0]],np.median(list(F.values()))))
for s in o[:3]: print(s,'%.0f'%F[s],{when[k]:int(D[s][k][1]) for k in 'ABCDEF'},'zero',K[s]['zero'][::4])
Z=np.array([K[s]['zero'][::4] for s in S]); y=np.array([np.mean([D[s][k][1] for k in 'ABCDEF']) for s in S]); X=dict(zero_mean=Z.mean(1),zero_thumbs=Z[:,[0,5]].mean(1),friction=[np.mean([v[0] for v in K[s]['by_name'].values()]) for s in S],joint_friction=[np.mean(K[s]['hfric']) for s in S],lag=[np.mean(K[s]['hlag']) for s in S])
print('rank correlation with the mean turn:',{k:round(spearmanr(v,y)[0],2) for k,v in X.items()})

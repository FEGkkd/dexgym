# which gaps make the lab block behave like the robot's: fit of every random gap set over the six runs, and what the good sets have in common
import numpy as np,sys,glob,os,json; from collections import defaultdict; from scipy.spatial.transform import Rotation as Rot
tag=sys.argv[1]; R='code/artifacts/cube_new1/sim2sim/'; H='tmp/rep'; K=json.load(open(f'tmp/{tag}.json')); D=defaultdict(dict)
def turn(c): M=Rot.from_quat(c[:,3:7]); return np.r_[0,np.cumsum((M[:-1].inv()*M[1:]).as_rotvec(degrees=True)[:,2])]
Q={k:np.load(f'{H}/{k}_cube.npy') for k in 'ABCDEF'}; TR={k:turn(Q[k]) for k in Q}
for f in glob.glob(R+tag+'_*/*/hands.npz'):
    s,k=os.path.basename(os.path.dirname(f)).rsplit('_',1); c=np.load(f)['cube']; m=min(len(c),len(Q[k]),240); a=Rot.from_quat(c[:m,3:7]); b=Rot.from_quat(Q[k][:m,3:7]); e=np.degrees((a.inv()*b).magnitude())
    x=min(200,m-1); D[s][k]=(e[100:].mean() if m>100 else 90,turn(c)[x],np.median(TR[k][x-2:x+3]))
S={s:v for s,v in D.items() if len(v)==6}; print(len(S),'complete sets; robot turn at tick 200',{k:int(np.median(TR[k][min(200,len(Q[k])-1)-2:][:5])) for k in Q})
fit={s:np.mean([x[0] for x in v.values()]) for s,v in S.items()}; o=sorted(fit,key=fit.get)
for s in o[:10]: print(s,'%.0f deg'%fit[s],{k:'%.0f/%.0f'%(S[s][k][0],S[s][k][1]) for k in sorted(S[s])},json.dumps(K[s]))
print('fit quantiles',np.percentile(list(fit.values()),[0,10,25,50,75,100]).round(1).tolist(),'| share of sets where the first turn (tick 200) stays below 45 deg, by run',{k:round(float(np.mean([S[s][k][1]<45 for s in S])),2) for k in 'ABCDEF'})
P={}
for i,h in enumerate('LR'):
    for j,n in enumerate(('x','y','z','rx','ry','rz')): P[f'{h} {n}']=[K[s]['wrist'][i][j] for s in o] if 'wrist' in K[o[0]] else [0]*len(o)
for n in ('zero','mu','hfric','hlag'): P[n]=[K[s].get(n,0) for s in o]
P['kp rest']=[np.mean(np.ravel(K[s].get('hkp',1))[1:]) if np.ndim(K[s].get('hkp',1)) else 1 for s in o]
for i,n in enumerate(('x','y','z','rx','ry','rz')): P['block '+n]=[K[s].get('start_add',[0]*6)[i] for s in o]
for h in 'lr':
    for i,n in enumerate(('thumb','index','middle','ring','little')): P[f'mu {h} {n}']=[K[s].get('by_name',{}).get(f'{h}_finger{i+1}_',[0])[0] for s in o]
P['kp root']=[np.ravel(K[s].get('hkp',1))[0] for s in o]; P['glove']=[K[s].get('glove',[0])[0] for s in o]; y=np.array([fit[s] for s in o]); t=np.array([np.mean([S[s][k][1] for k in 'ABCDEF']) for s in o])
print('correlation with the fit error (negative: more of it fits better) and with the mean turn'); A=np.array([(np.array(v)-np.mean(v))/(np.std(v)+1e-9) for v in P.values()]).T
b=np.linalg.lstsq(np.c_[A,np.ones(len(y))],y,rcond=None)[0]; bt=np.linalg.lstsq(np.c_[A,np.ones(len(y))],t,rcond=None)[0]
for i in np.argsort(-abs(b[:-1])): n=list(P)[i]; print('  %-8s fit %.1f deg per sigma, turn %.0f deg per sigma, corr %.2f'%(n,b[i],bt[i],np.corrcoef(P[n],y)[0,1]))

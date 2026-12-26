# which hidden errors make the wide test (group real, the same 32 robots for every checkpoint) fail? success rate per robot over all checkpoints, against its errors
import json,subprocess,sys,os,numpy as np
D='code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/'; P='/DATA/dexgym/venv/bin/python'
g=sys.argv[1]; T=sys.argv[2:]
J=json.loads(subprocess.run([P,D+'gap_draw.py','closed','x','8'],env=dict(os.environ,GROUPS=g),capture_output=True,text=True).stdout); names=[j['name'] for j in J]
S=[]; W={}
for t in T:
    r={x['name']:x for x in json.load(open(f'code/artifacts/cube_new1/sim2sim/{t}/stick.json'))}; S.append([r[n]['result']=='end' for n in names])
    for n in names:
        if r[n]['result']!='end': W.setdefault(n,[]).append(len(np.load(f'code/artifacts/cube_new1/sim2sim/{t}/{n}/hands.npz')['hands'])*.02)
S=np.array(S); s=S.mean(0); print('per checkpoint',dict(zip(T,S.sum(1).tolist())),'| robots never solved',int((s==0).sum()),'always',int((s==1).sum()))
F=('thumb','index','middle','ring','little'); X={}
for j in J:
    z=np.array(j['zero']).reshape(10,4); k=np.array(j['hkp']).reshape(10,4)[:,0]; f=[j['by_name'][f'{h}_finger{i+1}_'][0] for h in 'lr' for i in range(5)]
    for i in range(10): X.setdefault('zero '+'LR'[i//5]+' '+F[i%5],[]).append(z[i,0]); X.setdefault('strength '+'LR'[i//5]+' '+F[i%5],[]).append(k[i]); X.setdefault('friction '+'LR'[i//5]+' '+F[i%5],[]).append(f[i])
    X.setdefault('strength mean',[]).append(k.mean()); X.setdefault('friction mean',[]).append(np.mean(f)); X.setdefault('joint friction',[]).append(np.mean(j['hfric'])); X.setdefault('zero mean',[]).append(z[:,0].mean()); X.setdefault('zero |.|',[]).append(np.abs(z[:,0]).mean())
    X.setdefault('lag L',[]).append(np.ravel(j['hlag'])[0]); X.setdefault('lag R',[]).append(np.ravel(j['hlag'])[-1]); a=np.array(j['arm_mm']); d=a[1]-a[0]; [X.setdefault('hands '+'xyz'[i],[]).append(d[i]) for i in range(3)]; X.setdefault('hands |.|',[]).append(np.linalg.norm(d)); X.setdefault('start '+j['name'][:2],[])
    for r in ('r1','r2','r3','r4'): X.setdefault('start '+r,[]).append(float(j['name'].startswith(r+'_')))
rk=lambda v: np.argsort(np.argsort(v)).astype(float)
C=sorted(((np.corrcoef(rk(np.array(v,float)) if not k.startswith('start') else v,rk(s))[0,1],k,min(v),max(v)) for k,v in X.items() if len(v)==len(J) and np.std(v)>0),key=lambda x:-abs(x[0]))
for c in C[:14]: print('%+.2f  %s  (%.2f to %.2f)'%c)
t=np.concatenate([W[n] for n in W]); print('failure times s: ',np.histogram(t,[0,3,4,4.5,5,5.5,6,7,8,9,10,12,14.5]))

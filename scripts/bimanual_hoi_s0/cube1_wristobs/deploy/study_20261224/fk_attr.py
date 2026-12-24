# new exam: which drawn property of the simulated robot goes with failure (all runs of the given groups pooled); success = held to the end and within 30 deg
import numpy as np,json,sys,os
S='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'
src=open('/DATA/dexgym/wristobs/tmp/mode.py').read().split("X,Y,L")[0]; exec(src); TAGS=sys.argv[1:]
R=[]
for g in TAGS:
    for j in json.load(open(S+g+'/stick.json')):
        d=S+g+'/'+j['name']
        try: h=np.load(d+'/hands.npz')
        except Exception: continue
        e=h['err']; c=h['cube']; n=len(e); good=n>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60
        k=n
        while k>0 and e[k-1,1]>20: k-=1
        j.update(g=g,good=good,end=n/50,leave=k/50,sink=min(left_z(c[i],i) for i in (410,414,418,422,424)) if n>426 else np.nan,early=float(np.median(e[330:350,1])) if n>350 else np.nan); R.append(j)
ok=np.array([r['good'] for r in R]); print(len(R),'runs, success',ok.sum())
by={}
for r in R: by.setdefault(r['name'].split('_')[-1],[]).append(r['good'])
print('per robot seed:',{k:f'{sum(v)}/{len(v)}' for k,v in sorted(by.items())})
f=[r for r in R if not r['good']]; print('failed: ends s',np.percentile([r['end'] for r in f],[10,25,50,75,90]).round(1),'leaves the reference (>20 deg) s',np.percentile([r['leave'] for r in f],[10,25,50,75,90]).round(1)); 
h=np.histogram([r['leave'] for r in f],[0,3,5,6,6.5,7,7.5,8,8.5,9,10,12,14.4]); print('  leaves in bins',[(f'{a:g}-{b:g}',int(c)) for a,b,c in zip(h[1][:-1],h[1][1:],h[0])])
print('sink at 8.2-8.5 s: failed median %.0f, success median %.0f; error at 6.6-7 s deg failed %.0f success %.0f'%(np.nanmedian([r['sink'] for r in f]),np.nanmedian([r['sink'] for r in R if r['good']]),np.nanmedian([r['early'] for r in f]),np.nanmedian([r['early'] for r in R if r['good']])))
print('keys',[k for k in R[0] if k not in('bundle','spring','correct')])
F={}
def add(n,fn):
    try: F[n]=np.array([fn(r) for r in R],float)
    except Exception as x: print(n,'skipped',repr(x)[:80])
m=lambda v,a,b:np.mean(v[a:b])
mu=lambda r:np.resize(r.get('mus',r['mu']) if r.get('mus') is not None else r['mu'],10)
for i,n in enumerate(['L thumb','L index','L middle','L ring','L little','R thumb','R index','R middle','R ring','R little']):
    add('strength '+n,lambda r,i=i:r['hkp'][4*i]); 
    for q in range(4): add(f'zero {n} {q}',lambda r,i=i,q=q:r['zero'][4*i+q])
add('strength mean L',lambda r:np.mean(r['hkp'][:20])); add('strength mean R',lambda r:np.mean(r['hkp'][20:]))
for k in ('mu','mm','deg','age'): 
    if k in R[0]: add(k,lambda r,k=k:np.mean(r[k]))
for k in ('hlag','fmu','mus','fingers_mu','hand_mu','arm_add','hands','lag','delay'):
    if k in R[0]:
        for q in range(np.size(R[0][k])): add(f'{k}{q}',lambda r,k=k,q=q:np.ravel(r[k])[q])
o=[]
for n,v in F.items():
    if v.std()<1e-6: continue
    c=np.corrcoef(v,ok)[0,1]; o.append((-abs(c),n,c,v[ok].mean() if ok.any() else 0,v[~ok].mean()))
print('strongest links (correlation with success; mean of successes, failures)'); [print('   %-22s %+.2f  %.2f %.2f'%(n,c,a,b)) for _,n,c,a,b in sorted(o)[:14]]

# replay inputs of all 12 runs (like m2/mkrep.py), letters a-g lag, h-l no lag; and cases_b.py
from b1 import *
out=Path(W+'tmp/m2/b/rep'); out.mkdir(exist_ok=True); cal=json.loads((RUNS/'cal.json').read_text()); starts={}
for name,r in zip('abcdefghijkl',LAG+NO):
    run=[p for p in RUNS.iterdir() if p.name.endswith(r)][0]; g=C.Geometry(B0,cal); meta=json.loads((run/'meta.json').read_text()); ref=C.mat(B0.d['object_ref'][0]); n=int((np.load(run/'info.npy')[:,0]>0).sum()); np.save(out/f'{name}.npy',np.load(run/'cmd.npy')[:n])
    t=np.load(run/'stamps.npy')[:n,0]-meta['t0']; poses=np.load(run/'poses.npy'); poses=poses[(poses[:,0]!=0)&(np.abs(poses[:,5:]).sum(1)>0)]; x=[g.reference_camera@C.mat(p) for p in poses[:,2:]]
    sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]; s=min(sym,key=lambda s: C.angle((C.inv(ref)@x[8]@s)[:3,:3])); first=[C.inv(ref)@p@s for p in x[:20]]
    starts[name]=np.median([np.r_[1e3*k[:3,3],R.from_matrix(k[:3,:3]).as_rotvec(degrees=True)] for k in first],0).round(1).tolist(); np.save(out/f'{name}_cube.npy',np.array([C.pose7(x[min(np.searchsorted(poses[:,0],v),len(x)-1)]@s) for v in t])); print(name,r,n,starts[name],meta['calibration'])
(out/'starts.json').write_text(json.dumps(starts))
a=open(W+'tmp/why/cases_why.py').read(); assert a.count("tmp/why/rep/")==1; open(W+'tmp/m2/b/cases_b.py','w').write(a.replace('tmp/why/rep/','tmp/m2/b/rep/'))
a=open(W+'tmp/why/whyrep.sh').read(); a=a.replace('../tmp/why/cases_why.py','../tmp/m2/b/cases_b.py').replace('/DATA/dexgym/wristobs/tmp/why/$T.json','/DATA/dexgym/wristobs/tmp/m2/b/$T.json'); open(W+'tmp/m2/b/brep.sh','w').write(a)
for r in LAG+NO: # does the correction differ between the runs?
    m=O[r]['meta']; print(r,m['policy_sha'][:8],{k:(str(v)[:120]) for k,v in m.items() if k in ('config','fingers','columns')})

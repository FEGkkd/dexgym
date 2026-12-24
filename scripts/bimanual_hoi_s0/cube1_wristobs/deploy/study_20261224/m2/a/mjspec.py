# the centre of a GPU spec as MuJoCo exam options (replaces the exam's ARM_ADD, the measured scatter stays): prints name={json} for s39000, joined, x41000
import json,sys,numpy as np
sp=json.load(open(sys.argv[1])); tag=sys.argv[2]; scale=float(sys.argv[3]) if len(sys.argv)>3 else 1.; a=lambda k,n: np.array([sp["add"].get(f"{k}:{i}",0.) for i in range(n)])*scale; D="artifacts/cube_new1/deploy/new1_"
h=a("hand_mm",6).reshape(2,3)*[1,1,-1]; h=h-np.array([[.6,4.2,-.2],[-1.6,-.3,-1.5]]); z=a("zero",10); st=np.repeat(np.clip(.8+a("strength",10),.45,1.15),4).round(3).tolist()   # bias (reference axes, believed - real) -> real - believed in world axes: x and y keep the sign, z turns
add={str(4*f+q):round(float(z[f]),2) for f in range(10) for q in (0,2,3)}
for n,b in (("s39","s_39000"),("h1","h1_41000"),("x41","x_41000")): print(f"{n}_{tag}="+json.dumps(dict(bundle=f"{D}{b}_low.npz",arm=h.round(2).ravel().tolist(),add40=add,hkp=st)))

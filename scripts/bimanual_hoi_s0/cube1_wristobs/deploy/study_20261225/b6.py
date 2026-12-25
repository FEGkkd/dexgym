# b6.py NAME: 24 of the exam hands mjs whose middle, ring and little fingers of both hands and left index reach 6 deg less (short7: k8_22000 8 of 24, fc_46000 19; on the robot k8 failed the third turn in 2 of 9, fc46 in 0 of 6)
import sys,json,copy,numpy as np; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/ruler"); import eki_mjn as M
p=sys.argv[1]; h=dict(np.load(M.W+"mjs_hands.npz")); O=[]; b=np.tile([1,0,1,1],10)
for j in M.cases(h,[p],range(24)):
    j["seed"]+=3000; q=np.array(j["zero"],float) if np.ndim(j.get("zero")) else float(j.get("zero") or 0)*b; k=copy.deepcopy(j); r=q.copy()
    for s,f in ((1,2),(1,3),(1,4),(0,1),(0,2),(0,3)): r[20*s+4*f:20*s+4*f+4]+=-6*np.array([1,0,1,1])
    k["zero"]=r.tolist(); k["name"]=p+"__"+j["name"].split("__")[1]; O.append(k)
json.dump(O,open(f"/DATA/dexgym/wristobs/tmp/why/b6_{p}.json","w")); print(len(O))

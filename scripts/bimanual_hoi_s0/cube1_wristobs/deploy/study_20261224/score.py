# score.py GROUP[+GROUP...]...: per test the runs that got to the end, and those that count as success on the robot (chris 2026-12-24 14:40: the block is not dropped and at the end is within 30 deg of the reference)
import numpy as np,glob,sys
for a in sys.argv[1:]:
    n=end=good=0; last=[]
    for t in a.split('+'):
        for f in sorted(glob.glob(f"/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/{t}/*/hands.npz")):
            e=np.load(f)["err"]; n+=1
            if len(e)>=714: end+=1; d=float(np.median(e[-5:,1])); last.append(d); good+=d<=30 and e[-5:,0].max()<60
    print(f"  {a}: success (held, within 30 deg) {good}/{n}, end {end}/{n}, deg off at the end: median {np.median(last) if last else -1:.0f}, largest {max(last) if last else -1:.0f}")

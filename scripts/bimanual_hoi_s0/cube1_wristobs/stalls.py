# stalls.py TAG...: per test how many runs got to the end, how many ended a face behind with the block still in the hands (as on the robot 2026-12-24 13:06), and the rest
import numpy as np,glob,sys
for t in sys.argv[1:]:
    n=done=face=rest=0; late=[]
    for f in sorted(glob.glob(f"/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/{t}/*/hands.npz")):
        e=np.load(f)["err"]; n+=1
        if len(e)>550: late.append(e[550,1])
        if len(e)>=714: done+=1
        elif np.median(e[-10:,1])>85 and e[-10:,0].max()<45: face+=1
        else: rest+=1
    print(f"  {t}: end {done}/{n}, a face behind {face}, other {rest}, block off at 11 s median {np.median(late) if late else -1:.0f} deg")

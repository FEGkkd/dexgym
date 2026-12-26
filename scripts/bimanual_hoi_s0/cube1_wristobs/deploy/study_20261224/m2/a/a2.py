# simulated successes: which finger presses on the block when (N, median over runs), and the reference turn of the block about its long axis
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; import glob
S=W+"code/artifacts/cube_new1/sim2sim/"; F_=[]
for d in sorted(glob.glob(S+"wy_00_x1_32/*/hands.npz")):
    h=np.load(d); e=h["err"]
    if len(e)>=714 and np.median(e[-5:,1])<30: F_.append(h["force"][:714,:11])
F_=np.array(F_); print(len(F_),"successful runs; median normal force N per finger; block turn against 8 s: angle about own long axis deg, tilt of the long axis deg, height mm")
n=[h+f for h in "LR" for f in ("thu","ind","mid","rin","lit")]+["palm"]; print("time  "," ".join("%5s"%x for x in n),"  turn tilt  z")
R0=R.from_quat(oref[391,3:7])
for t in range(375,700,10):
    g=t-9; q=R.from_quat(oref[g,3:7]); a=(R0.inv()*q); ax=(WR[:3,:3]@q.as_matrix())[:,2]; tw=np.degrees(2*np.arctan2(a.as_quat()[2],a.as_quat()[3])); tw=(tw+180)%360-180
    print("%5.1f "%(t/50)," ".join("%5.1f"%x for x in np.median(F_[:,t-2:t+3].mean(1),0)),"%5.0f"%tw,"%4.0f"%np.degrees(np.arcsin(ax[2])),"%4.0f"%(1e3*(WR[:3,:3]@oref[g,:3])[2]-1e3*(WR[:3,:3]@oref[391,:3])[2]))

# finger load (command minus read angle, deg) and command, robot against the MuJoCo exam at 1x friction, same policy: where does the simulated hand carry the block differently from the real one?
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; import glob
S=W+"code/artifacts/cube_new1/sim2sim/"
def robot(r): o=rec(r); return np.degrees(np.c_[o["cmd"][:,14:],o["joints"][:,14:]])
def sims(g): return [np.degrees(np.load(d)["hands"]) for d in sorted(glob.glob(S+g+"/*/hands.npz")) if len(np.load(d)["hands"])>=714]
G={"rob s39":[robot(r) for r in "130614 130909 175227 175429".split()],"sim s39":sims("e_new1_s_39000_x1_32"),"rob h1":[robot(r) for r in "163822 164134 164342 164458 164723 172811 173151".split()],"sim h1":sims("e_new1_h1_41000_x1_32")}
print({k:len(v) for k,v in G.items()})
Wd=[(8.4,8.8),(8.8,9.3),(9.3,9.7),(9.7,10.1),(10.1,10.5),(10.5,10.9),(10.9,11.4),(11.4,12),(12,12.6)]
print("load of the bending joints 1+3 (deg) per finger | robot s39 / sim s39 / robot h1 / sim h1"); print(" "*9," ".join(("%.1f-%.1f"%w).rjust(19) for w in Wd))
for f in range(10):
    row=[]
    for a,b in Wd:
        i,j=int(50*a),int(50*b); row.append("/".join("%4.1f"%np.mean([(x[i:j,4*f+q]-x[i:j,40+4*f+q]).mean() for x in G[k] for q in (0,2)]) for k in G))
    print(("LR"[f//5]+F[f%5]).ljust(9)," ".join(row))
print("command minus reference, same joints")
for f in range(10):
    row=[]
    for a,b in Wd:
        i,j=int(50*a),int(50*b); g=np.minimum(np.arange(i,j)-9,704); rf=np.degrees(qref[g]); row.append("/".join("%4.0f"%np.mean([(x[i:j,4*f+q]-rf[:,4*f+q]).mean() for x in G[k] for q in (0,2)]) for k in G))
    print(("LR"[f//5]+F[f%5]).ljust(9)," ".join(row))

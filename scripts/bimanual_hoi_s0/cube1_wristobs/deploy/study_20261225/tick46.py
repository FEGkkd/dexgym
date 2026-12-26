# tick by tick 7.40-7.80 s: height of the right end, block turn about y, and gaps of the fingers that differ, per run
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2"); import gap46 as G46; from gap46 import *
G46.T=np.arange(370,392,2)
if __name__=="__main__":
    z=np.load(W+"tmp/m2/deep46.npz",allow_pickle=True); E=z["E"]
    with Pool(6) as p: R=p.map(G46.rob,RR)
    a=np.stack([x[0] for x in R]); print("t | per run 1..6: block deg about y | right middle gap | right ring gap | right little gap | left middle gap | left ring gap | left thumb gap")
    for i,k in enumerate(G46.T): print("%.2f |"%(k/50)," | ".join(" ".join("%3.0f"%v for v in x) for x in (E[:,k,4],a[:,i,7],a[:,i,8],a[:,i,9],a[:,i,2],a[:,i,3],a[:,i,0])))

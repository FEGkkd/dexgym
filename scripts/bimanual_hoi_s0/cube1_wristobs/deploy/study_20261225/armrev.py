# which arm measure in the two-arm simulation separates the policies that stopped the real arm (s_39000 1 of 3 full runs, k4_15000 2 of 3) from those that never did (fc_46000 0/6, v_42000 0/7)?
import numpy as np,glob,sys; from multiprocessing import Pool
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def one(f):
    a=np.load(f)
    if len(a)<500: return None
    c,q=a[:,:14],a[:,14:28]; e=np.degrees(c-q); v=np.degrees(np.gradient(c,axis=0))*250; k=25  # 0.1 s
    m=abs(e).max(1); turn=np.maximum(0,-np.sign(v[k:])*np.sign(v[:-k])*np.minimum(abs(v[k:]),abs(v[:-k])))  # speed on both sides of a reversal within 0.1 s
    tr=turn.max(1); ov=(m>4.5).sum()/250
    return ov,(m>4.5).any(),tr.max(),tr.argmax()/250,(tr>30).sum()/250,m.max()
if __name__=="__main__":
    with Pool(8) as p:
        for k in sys.argv[1:]:
            fs=sorted(glob.glob(B+f"my_mjw_*/{k}__*/arms.npy"))[:64]; r=[x for x in p.map(one,fs) if x]
            if not r: print(k,"none"); continue
            r=np.array(r,float); print("%-10s n %d | s above 4.5 deg: mean %.3f, hands with any %.2f | hardest reversal deg/s median %.0f at %.1f s, time with >30 both ways %.2f s | max err %.2f"%(k,len(r),r[:,0].mean(),r[:,1].mean(),np.median(r[:,2]),np.median(r[:,3]),r[:,4].mean(),r[:,5].max()))

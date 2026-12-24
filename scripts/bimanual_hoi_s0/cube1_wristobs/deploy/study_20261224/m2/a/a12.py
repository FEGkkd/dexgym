# real runs against the MuJoCo exam robots (which carry the measured scatter): features in which all real runs lie on one side, ranked by distance in exam sd; s39000 flying
import sys; sys.path.insert(0,"."); from a9 import *; import glob,json
S_=W+"code/artifacts/cube_new1/sim2sim/"; K_=rec("163822")["meta"]["config"]["correction"]
def group(gs,late): 
    out=[]
    for g_ in gs:
        for d in sorted(glob.glob(S_+g_+"/*/")):
            f=mjf(d,K_); f=np.r_[f,np.full((142-len(f),f.shape[1]),np.nan)]; out.append(f)
    return np.array(out)
if __name__=="__main__":
    early=group(["e_new1_s_39000_x1_32","e_new1_h1_41000_x1_32"],0); s39=group(["e_new1_s_39000_x1_32"],0); h1=group(["e_new1_h1_41000_x1_32"],0)
    ALL="130614 130909 175227 175429 175638 163822 164134 164342 164458 164723 172811 173151".split(); R_={r:robf(r) for r in ALL}
    def comp(X,rs,a,b,top=8):
        S=win(X,a,b); S=S[np.isfinite(S).all(1)]; Y=np.array([win(R_[r],a,b) for r in rs if len(R_[r])>=int(b*10)]); m,s=S.mean(0),np.maximum(S.std(0),.5); z=(Y-m)/s; cons=np.abs(z).min(0)*(np.sign(z).min(0)==np.sign(z).max(0)); cons[[40+j for j in range(40) if j%4==1]]=0; o=np.argsort(-cons)[:top]
        print("%4.1f-%4.1f sim %d real %d, share of features with mean beyond 2 sd %2.0f%%: "%(a,b,len(S),len(Y),100*(np.abs(z.mean(0))>2).mean())," ; ".join("%s %+.1f vs %+.1f (%.1f)"%(NAMES[i],Y[:,i].mean(),m[i],z.mean(0)[i]) for i in o if cons[i]>.7))
    print("both policies are the same network until 5.8 s")
    for a in np.arange(.4,5.7,.75): comp(early,ALL,a,a+.75)
    print("s39000 flew"); [comp(s39,ALL[:5],a,a+.6) for a in (5.8,6.4,7.0,7.6,8.2)]; [comp(s39,ALL[:4],a,a+.5) for a in (8.8,9.3,9.8)]
    print("joined flew"); [comp(h1,ALL[5:],a,a+.6) for a in (5.8,6.4,7.0,7.6,8.2,8.8,9.4,10.0,10.6,11.2,11.8)]

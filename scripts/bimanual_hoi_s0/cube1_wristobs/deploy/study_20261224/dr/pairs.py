import numpy as np,glob,csv,re
from math import comb
R="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def L(d,g=None):
    o={}
    for x in d.split("+"):
        for f in glob.glob(R+x+"/*/hands.npz"):
            n=f.split("/")[-2]
            if g and f"_{g}_" not in n: continue
            e=np.load(f)["err"]; o[n+x[-3:]]=bool(len(e)>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60)
    return o
def p2(b,c):
    n=b+c; k=min(b,c); return min(1.,2*sum(comb(n,j) for j in range(k+1))/2**n) if n else 1.
def cmp(what,a,b,g=None):
    A,B=L(a,g),L(b,g); k=[x for x in A if x in B]; lost=sum(A[x] and not B[x] for x in k); won=sum(B[x] and not A[x] for x in k); r=[what,a+(":"+g if g else ""),b,len(k),sum(A[x] for x in k),sum(B[x] for x in k),round(p2(lost,won),4)]; print(*r,sep=" | "); return r
rows=[]
def c(*a): rows.append(cmp(*a))
for g in ("real","fixed"):
    pre={"real":"aligned_new1_m_28000"}.get(g)
    if pre: 
        for x in ("n_new1_n_29000","n_new1_n_30000","q_new1_q_29000","q_new1_q_30000","q_new1_q_31000","aligned_new1_m_29000"): c("m28000 -> "+x[2:]+" "+g,pre,x,g)
c("n30000 -> p31000 fixed","n_new1_n_30000","p_new1_p_31000","fixed"); c("n30000 -> p31000 real","n_new1_n_30000","p_new1_p_31000","real")
c("n29000 -> q29000 fixed","n_new1_n_29000","q_new1_q_29000","fixed")
for x in ("1","2","3"):
    a=f"conf_new1_r_32000_x{x}_16+conf_new1_r_32000_x{x}_8"
    for it in (35000,36000,38000,41000): c(f"r32000 -> s{it} x{x}",a,f"conf_new1_s_{it}_x{x}_16+conf_new1_s_{it}_x{x}_8")
    c(f"m28000 -> r32000 x{x}",f"conf_new1_m_28000_x{x}_16+conf_new1_m_28000_x{x}_8",a)
for g,s in (("0.7","32"),("1","32"),("2","32"),("3","32")):
    for a,b in (("r_32000","s_39000"),("m_28000","s_39000"),("s_36000","s_39000"),("s_39000","u_43000"),("s_39000","v_40000"),("s_39000","v_41000"),("s_39000","v_43000"),("s_39000","x_41000"),("v_41000","x_41000"),("s_39000","z_40000"),("g_21000","s_39000")):
        A,B=(f"e_new1_{y}_x{g}_{s}" for y in (a,b))
        if len(glob.glob(R+A+"/*/hands.npz"))>=32 and len(glob.glob(R+B+"/*/hands.npz"))>=32: c(f"{a} -> {b} x{g}",A,B)
for g in ("2","3"): c(f"v41000 -> x41000 x{g} seeds 32+40",f"e_new1_v_41000_x{g}_32+e_new1_v_41000_x{g}_40",f"e_new1_x_41000_x{g}_32+e_new1_x_41000_x{g}_40")
w=csv.writer(open("/DATA/dexgym/wristobs/tmp/dr/history_pairs.csv","w")); w.writerow("what,before,after,robots,success_before,success_after,p_paired".split(",")); w.writerows(rows)

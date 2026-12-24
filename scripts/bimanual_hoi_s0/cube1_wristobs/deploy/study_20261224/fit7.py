exec(open('fit6.py').read().split("base=np.zeros(16)")[0]); from multiprocessing import Pool
# x: left mm in its wrist frame, right mm in its wrist frame, common shift of both hands in the world (camera calibration), left mm world, right mm world
def dist(x,row):
    k,d0,g,R,arm,Rb=row; o=d0.copy()
    for h in (0,1): s=slice(5*h,5*h+5); o[s]+=g[s]@(R[h]@x[3*h:3*h+3]+x[6:9]+x[9+3*h:12+3*h])
    return o
M={'world, each hand (as installed)':np.r_[np.zeros(9),np.ones(6)]>0,'wrist, each hand':np.r_[np.ones(6),np.zeros(9)]>0,'wrist + common world':np.r_[np.ones(9),np.zeros(6)]>0,'wrist + world':np.r_[np.ones(6),np.zeros(3),np.ones(6)]>0}
def fit(rw,mask,pr=.15):
    def res(xf):
        x=np.zeros(15); x[mask]=xf; o=[]
        for r in rw: d=dist(x,r); f=FO[min(r[0]+1,713)]; o+=[np.minimum(0,d+2.),np.where(f>.5,np.tanh(np.maximum(d+1,0)/5)*2.5,0)]
        return np.r_[np.concatenate(o),pr*xf*np.sqrt(len(rw)/40)]
    x=np.zeros(15); x[mask]=least_squares(res,np.zeros(mask.sum()),loss='soft_l1').x; return x
def cost(x,rw):
    d=np.array([dist(x,r) for r in rw]); f=np.array([FO[min(r[0]+1,713)] for r in rw])>.5; return 100*(d<-3).mean(),np.maximum(0,-d-2).mean(),100*(d[f]>3).mean()
last={r:(200 if r in old else 525) for r in D}; RW={r:rows([r],last[r]) for r in D}
def job(a): n,out=a; tr=sum((RW[r] for r in D if r!=out),[]); x=fit(tr,M[n]); return n,out,x,(cost(x,RW[out]) if out else None)
if __name__=='__main__':
    ins=np.r_[np.zeros(9),inst]; z=np.zeros(15)
    with Pool(12) as p: Q=p.map(job,[(n,o) for n in M for o in [None]+list(D)],chunksize=1)
    w={r:len(RW[r]) for r in D}; av=lambda c,rs:' / '.join('%.2f'%v for v in np.average([c[r] for r in rs],0,[w[r] for r in rs]))
    print('each run judged with a correction fitted WITHOUT it: overlap over 3 mm % / mean excess mm / carrying fingers over 3 mm away %'); print('%-34s old runs %-22s new runs %s'%('no correction',av({r:cost(z,RW[r]) for r in D},old),av({r:cost(z,RW[r]) for r in D},new))); print('%-34s old runs %-22s new runs %s'%('installed',av({r:cost(ins,RW[r]) for r in D},old),av({r:cost(ins,RW[r]) for r in D},new)))
    for n in M:
        c={o:v for a,o,x,v in Q if a==n and o}; X_=np.array([x for a,o,x,v in Q if a==n and o]); x=[x for a,o,x,v in Q if a==n and not o][0]; m_=M[n]
        print('%-34s old runs %-22s new runs %s'%(n,av(c,old),av(c,new))); print('     mm',x[m_].round(1),' +- (jackknife)',(X_[:,m_].std(0)*np.sqrt(len(X_)-1)).round(1))
    for h in (0,1): print('LR'[h],'wrist axes in the world at the start and at 7.5 s:',[r[3][h].T.round(1).tolist() for r in RW[new[0]] if r[0] in (10,375)])

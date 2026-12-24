# which part of what the policy sees makes its commands differ between the groups: replace one part of the observation of every run by the mean of the other group
from b1 import *; from q1 import H as HH
F_=len(P0.ahead); per=F_*38; f=net('s_39000'); X={r:O[r]['obs'] for r in LAG+NO}
idx={}
B=per+36+20+20+6+3+130
def add(k,a,b): idx.setdefault(k,[]).extend(range(a,b))
for h in range(2):
    s=h*B; add('wrist',s,s+F_*9); add('ref fingers',s+F_*9,s+F_*29); add('wrist',s+F_*29,s+per); add('block',s+per,s+per+36); add('fingers',s+per+36,s+per+76); add('wrist',s+per+76,s+per+85); add('history',s+per+85,s+B)
add('wrist',2*B,2*B+9); print({k:len(v) for k,v in idx.items()},X[LAG[0]].shape)
Wm=WR[:3,:3]
def cm(U,t): # raw action to mm world / deg (one step contribution, before the filter)
    g=min(max(t-9,0),704); out=[]
    for h in range(2): out.append(25*(R.from_quat(wref[g,h,3:]).apply(U[:,40+3*h:43+3*h])@Wm.T))
    return np.c_[out[0],out[1],np.degrees(.25)*U[:,:40]]
nm=['Lx','Ly','Lz','Rx','Ry','Rz']+J
for a,z in ((160,175),(175,185),(185,195),(195,205),(205,215)):
    D={}; 
    for t in range(a,z):
        xl=np.array([X[r][t] for r in LAG]); xn=np.array([X[r][t] for r in NO]); ul,un=cm(f(xl),t),cm(f(xn),t); D.setdefault('all',[]).append(ul.mean(0)-un.mean(0)); D.setdefault('l',[]).append(ul); D.setdefault('n',[]).append(un)
        for k,i in idx.items():
            y=xl.copy(); y[:,i]=xn[:,i].mean(0); y2=xn.copy(); y2[:,i]=xl[:,i].mean(0); D.setdefault(k,[]).append(.5*((ul-cm(f(y),t)).mean(0)+(cm(f(y2),t)-un).mean(0)))
    ul,un=np.mean(D['l'],0),np.mean(D['n'],0); s=np.sqrt((ul.var(0)*7+un.var(0)*5)/10+.5**2); d=np.mean(D['all'],0); o=np.argsort(-np.abs(d/s))[:9]
    print('%.2f-%.2f s, wanted (unfiltered) command lag minus no lag, mm / deg; share by part of the observation'%(a/50,z/50)); 
    for j in o: print('  %-9s %5.1f (sd %.1f) |'%(nm[j],d[j],s[j]),' '.join('%s %.1f'%(k,np.mean(D[k],0)[j]) for k in ('block','fingers','wrist','history')))

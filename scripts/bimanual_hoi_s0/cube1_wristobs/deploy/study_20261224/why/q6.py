# question 6: three successes were 50 deg behind at 5.5-6 s, four other runs of the same policy (39000 until 5.8 s) were not: when and in what do they part
from lib import *; from q4 import blk,err; from q1b import D as D1
A_=['163822','164134','164342']; B_=['164458','164723','130614','130909']; T=[100,150,180,190,200,205,210,215,220,225,230,240,250,260,270,280,290]
print('\nQ6 long axis error per run'); 
for r in A_+B_: print(r,' '.join('%4.0f'%D1[r]['block behind long axis'][t] for t in T))
print('time',' '.join('%8.1f'%(t/50) for t in T)); n=0
R_=[]
for k in D1['130614']:
    row=[];first=None;s=0
    for t in T:
        a=np.array([D1[r][k][t-1:t+2].mean() for r in A_]); b=np.array([D1[r][k][t-1:t+2].mean() for r in B_]); sep=(a.min()>b.max() or a.max()<b.min()) and abs(a.mean()-b.mean())>1.2; s+=sep
        if sep and first is None: first=t
        row.append('%3.0f|%3.0f%s'%(a.mean(),b.mean(),'*' if sep else ' '))
    if s>=3 and first<=230: R_.append((first,k,row))
for f,k,row in sorted(R_)[:40]: print('%-22s'%k,' '.join('%8s'%x for x in row))
from whysum import runs
for g in ('e_new1_s_39000_x0.7_32','e_new1_s_39000_x1_32','e_new1_h1_41000_x0.7_32','e_new1_h1_41000_x1_32'):
    e=np.array([[h['err'][i,1] for i in (225,250,275,300,325)] for _,_,h in runs(g) if len(h['err'])>330]); print(g,'n',len(e),'runs > 25 deg off at 4.5 5.0 5.5 6.0 6.5 s:',(e>25).sum(0),'> 40:',(e>40).sum(0),'median',np.median(e,0).round(0))

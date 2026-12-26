# figure: after 9 s, 39000 alone (4 runs) against the joined policy (8 runs): block angle error, bend and load of the right middle finger's middle joint
import sys; sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/why'); src=open('/DATA/dexgym/wristobs/tmp/why/fig.py').read().split("OUT=W+")[0]; exec(src)
import lib
def rr(r):
    for d in ('m2','why','flip'):
        d=Path(W+'tmp/'+d+'/runs')
        if any(p.name.endswith(r) and (p/'obs.npy').exists() for p in d.iterdir()): lib.RUNS=d; return rec(r)
F_='130614 130909 175227 175429'.split(); O_='163822 164134 164342 164458 164723 172811 173151 184935'.split(); c=14+20+4*2+2
sm=lambda v,k=9: np.convolve(np.r_[[v[0]]*(k//2),v,[v[-1]]*(k//2)],np.ones(k)/k,'valid'); A=[];B=[];C_=[]
for col,rs in ((BLUE,O_),(OR,F_)):
    for r in rs:
        o=rr(r); t=np.arange(len(o['cmd']))/50; m=np.degrees(o['cmd'][:,c]); a=np.degrees(o['joints'][:,c]); q,_=blk(o); _,rv=err(q); A.append((col,t,sm(np.linalg.norm(rv,axis=1)))); B.append((col,t,sm(m))); C_.append((col,t,sm(m-a)))
f=Fig(1180,470); f.t(40,26,'9 秒以后：39000 轮的右手中指弯得少、压得轻，方块随后转不完（实机记录）',18); f.legend(40,54,[(OR,'39000 轮单独跑（4 次，都没转完）'),(BLUE,'拼接版（8 次，都转完）')])
xt=(8,9,10,11,12,13)
f.panel(70,140,290,250,'方块转角离参考多远','度',(8,13),(0,90),xt,(0,30,60,90),A)
f.panel(440,140,290,250,'右手中指中间关节弯多少（指令）','度',(8,13),(30,62),xt,(30,40,50,60),B)
f.panel(810,140,290,250,'这个关节压得多重','度，指令减实际角度，越大压得越重',(8,13),(-4,10),xt,(0,5,10),C_)
f.im.save('/DATA/dexgym/wristobs/tmp/m2/after_9s.png')

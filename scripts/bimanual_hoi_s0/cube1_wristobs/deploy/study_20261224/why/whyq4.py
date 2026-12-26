# (1) the robot's own commands of the failed runs to the end, block let go at 9.4 s, at four frictions: does the simulated block do what the real one did?  (2) takeover at 9.4 s with 2 and 3 x friction  (3) exams without the correction and with s41000 as second half
import json,subprocess,time
src=open('/DATA/dexgym/wristobs/tmp/why/whyq.py').read(); exec(src[:src.index('Q=[')]); src=open('/DATA/dexgym/wristobs/tmp/why/whyq3.py').read(); K=None; exec([l for l in src.split('\n') if l.startswith('D=')][0])
N=lambda n: f'{D}{n}_low.npz'
c=lambda f,t: f'cmdGH{t}_f{f}='+json.dumps(dict(bundle=N('s_39000'),rep=['GH',t],correct=K,fr=f,until=600))
t=lambda f,n: f'GH470_{n}-f{f}='+json.dumps(dict(bundle=N(n),rep=['GH',470],replay_until=470,correct=K,fr=f))
def go(sh,tag,g,s,n,vs): subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/'+sh,tag,N('s_39000'),'0',str(g),str(s),str(n)]+vs); time.sleep(3)
go('whyrep.sh','wc_cmd470_x1_32',1,32,2,[c(f,470) for f in (.7,1,2,3)])
go('whyrep.sh','wf_GH470_x1_32',1,32,2,[t(f,n) for f in (2,3) for n in ('s_39000','x_41000')])
for a,g,b in (('n_s39nc',.7,v('s39',tag='nocorr',correct=None)),('n_h1nc',.7,v('h1',tag='nocorr',correct=None)),('n_s41',.7,v('s41')),('n_s41',1,v('s41')),('n_s39nc',1,v('s39',tag='nocorr',correct=None))): go('whysim.sh',f'wy_{a}_x{g}_32',g,32,8,[b])

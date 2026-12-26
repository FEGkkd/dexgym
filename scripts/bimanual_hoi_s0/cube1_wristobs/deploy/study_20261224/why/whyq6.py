# as on the robot: 39000 computes along until 5.8 s (own history right), then the second half takes over, from the recorded states of the three runs that were 50 deg behind (L M N) and the two on track (P Q)
import json,subprocess,time
src=open('/DATA/dexgym/wristobs/tmp/why/whyq.py').read(); exec(src[:src.index('Q=[')]); src=open('/DATA/dexgym/wristobs/tmp/why/whyq3.py').read(); K=None; exec([l for l in src.split('\n') if l.startswith('D=')][0])
v=lambda n,t,r: f'{r}{t}_j-{n}='+json.dumps(dict(bundle=B[n],rep=[r,t],replay_until=t,correct=K))
for g,r,s,n in ((.7,'LMN',32,2),(1,'LMN',32,2),(1,'LMN',36,2)): subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whyrep.sh',f'wt_{r}290j_x{g}_{s}',B['s39'],'0',str(g),str(s),str(n)]+[v(x,290,r) for x in ('s39','h1','s41','v41')]); time.sleep(3)

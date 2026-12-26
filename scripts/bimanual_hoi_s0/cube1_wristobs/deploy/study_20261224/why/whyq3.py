# the policies take over from the state of real runs: recorded commands with the block drawn along its recorded path until control T, then the policy alone to the end
# GH = failed noon runs, from 8.0 and 9.4 s; LMN = successes that were 50 deg behind at 5.8 s, from there
import json,subprocess,time
D='artifacts/cube_new1/deploy/new1_'; M=json.load(open('/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/measured_hand.json')); K=dict(zero_deg=M['zero_deg'],hands_mm=[[.15,1.4,2.15],[-.15,-1.4,-2.15]],finger_band_deg=11.46)
v=lambda n,t,r: f'{r}{t}_{n}='+json.dumps(dict(bundle=f'{D}{n}_low.npz',rep=[r,t],replay_until=t,correct=K))
for g,t,r,s in ((.7,290,'LMN',32),(.7,470,'GH',32),(1,290,'LMN',34),(1,470,'GH',34),(.7,400,'GH',36),(.7,290,'LMN',36)):
    subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whyrep.sh',f'wt_{r}{t}_x{g}_{s}',D+'s_39000_low.npz','0',str(g),str(s),'2']+[v(n,t,r) for n in ('s_39000','x_41000','s_41000','v_41000')]); time.sleep(3)

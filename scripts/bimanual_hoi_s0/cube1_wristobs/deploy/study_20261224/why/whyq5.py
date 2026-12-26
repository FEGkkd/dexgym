import subprocess,time
src=open('/DATA/dexgym/wristobs/tmp/why/whyq3.py').read(); exec(src[:src.index('for g,t,r,s in')])
for g,t,r,s in ((1,290,'LMN',34),(.7,290,'LMN',36)): subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whyrep.sh',f'wt_{r}{t}_x{g}_{s}',D+'s_39000_low.npz','0',str(g),str(s),'2']+[v(n,t,r) for n in ('s_39000','x_41000','s_41000','v_41000')]); time.sleep(3)

import re,sys
src=open('/DATA/dexgym/wristobs/tmp/why/whyq.py').read(); exec(src[:src.index('Q=[')])
Q=[('h_s41v41',1,32,4,[v('s41',1),v('v41',1)]),('n_s41',.7,32,8,[v('s41')]),('n_s39nc',.7,32,8,[v('s39',tag='nocorr',correct=None)]),('n_h1nc',.7,32,8,[v('h1',tag='nocorr',correct=None)]),('h_s39h1',2,32,4,[v('s39',1),v('h1',1)]),
   ('n_s41',1,32,8,[v('s41')]),('h_s39h1',1,36,4,[v('s39',1),v('h1',1)]),('n_s39nc',1,32,8,[v('s39',tag='nocorr',correct=None)]),('h_u43z40',1,32,4,[v('u43',1),v('z40',1)]),('n_v41',.7,32,8,[v('v41')]),('n_v41',1,32,8,[v('v41')]),('h_s39h1',3,32,4,[v('s39',1),v('h1',1)])]
for t,g,s,n,vs in Q: subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whysim.sh',f'wy_{t}_x{g}_{s}',B['s39'],'0',str(g),str(s),str(n)]+vs); time.sleep(3)

# is "the right thumb and ring press half as hard at 7.7 s" the network or the state; and does the load on the robot follow the friction: robot against simulation groups, likelihood of each friction
from lib import *; from whysum import runs
o={r:rec(r) for r in NOON+SUC}
print('filtered command (deg) of R thumb1 and ring0 at 7.70-7.80 s: noon',[np.degrees(o[r]['cmd'][385:391,[14+21,14+32]]).mean(0).round(1).tolist() for r in NOON],'successes',[np.degrees(o[r]['cmd'][385:391,[14+21,14+32]]).mean(0).round(1).tolist() for r in SUC])
print('measured angle:',[np.degrees(o[r]['joints'][385:391,[14+21,14+32]]).mean(0).round(1).tolist() for r in NOON+SUC])
# load time courses 7.0-8.2
for j in (20,21,32):
    print(J[j],'load at',' '.join('%6.2f'%(t/50) for t in range(350,412,5)))
    for lab,rs in (('noon',NOON),('succ',SUC)): print('   ',lab,'          ',' '.join('%6.1f'%np.mean([np.degrees(o[r]['cmd'][t,14+j]-o[r]['joints'][t,14+j]) for r in rs]) for t in range(350,412,5)))
    for g in ('e_new1_s_39000_x0.7_32','e_new1_s_39000_x1_32','e_new1_h1_41000_x0.7_32'):
        h=np.degrees([x['hands'][:420] for _,_,x in runs(g) if len(x['hands'])>=420]); print('    %-14s'%g[7:21],' '.join('%6.1f'%np.median(h[:,t,j]-h[:,t,40+j]) for t in range(350,412,5)))

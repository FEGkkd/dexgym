# queue of simulation batches of 32 runs for the question why the joined policy succeeds; each batch takes tmp/sim.lock by itself, results sim2sim/wy_*
import json,subprocess,sys,time
D='artifacts/cube_new1/deploy/'; W='/DATA/dexgym/wristobs/tmp/why/b/'
B=dict(s39=D+'new1_s_39000_low.npz',h1=D+'new1_h1_41000_low.npz',s41=W+'s39_s_41000.npz',v41=W+'s39_v_41000.npz',u43=W+'s39_u_43000.npz',z40=W+'s39_z_40000.npz')
HOLD=[376,392,{"20":-6.5,"21":-6.5,"22":-5,"23":2,"32":-4.5,"33":6,"34":-3}]
v=lambda b,hold=0,**x: f'{b}{"_hold" if hold else ""}{"_"+x.pop("tag") if "tag" in x else ""}='+json.dumps(dict(bundle=B[b],**({'hold':HOLD} if hold else {}),**x))
Q=[(g,s,n,vs) for g,s,n,vs in [
 (1,32,4,[v('s39',1),v('h1',1)]),(0.7,32,4,[v('s39',1),v('h1',1)]),
 (1,32,4,[v('s41',1),v('v41',1)]),(0.7,32,4,[v('s41',1),v('v41',1)]),
 (0.7,32,8,[v('s41')]),(1,32,8,[v('s41')]),
 (0.7,32,8,[v('s39',tag='nocorr',correct=None)]),(0.7,32,8,[v('h1',tag='nocorr',correct=None)]),
 (1,36,4,[v('s39',1),v('h1',1)]),(0.7,36,4,[v('s39',1),v('h1',1)]),
 (1,36,4,[v('s41',1),v('v41',1)]),(0.7,36,4,[v('s41',1),v('v41',1)]),
 (1,32,8,[v('s39',tag='nocorr',correct=None)]),
 (1,32,4,[v('u43',1),v('z40',1)]),(0.7,32,4,[v('u43',1),v('z40',1)]),
 (0.7,32,8,[v('v41')]),(1,32,8,[v('v41')])]]
for i,(g,s,n,vs) in enumerate(Q[int(sys.argv[1]) if len(sys.argv)>1 else 0:],int(sys.argv[1]) if len(sys.argv)>1 else 0):
    subprocess.run(['bash','/DATA/dexgym/wristobs/tmp/why/whysim.sh',f'wy_{i:02d}_x{g}_{s}',B['s39'],'0',str(g),str(s),str(n)]+vs); time.sleep(3)

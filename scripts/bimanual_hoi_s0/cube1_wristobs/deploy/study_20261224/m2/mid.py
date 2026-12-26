# check of the helper's main lead, written independently: right middle finger tip joint and thumb, command and command minus angle, per run; today's 184935 is new data
import sys; sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/why'); import lib; from lib import *
lib.RUNS=Path('/DATA/dexgym/wristobs/tmp/flip/runs'); lib.RUNS2=Path('/DATA/dexgym/wristobs/tmp/m2/runs')
def rr(r):
    for d in (Path("/DATA/dexgym/wristobs/tmp/m2/runs"),Path("/DATA/dexgym/wristobs/tmp/why/runs"),Path("/DATA/dexgym/wristobs/tmp/flip/runs")):
        if any(p.name.endswith(r) and (p/"obs.npy").exists() for p in d.iterdir()): lib.RUNS=d; return rec(r)
F='130614 130909 175227 175429'.split(); O='163822 164134 164342 164458 164723 172811 173151 184935'.split()
w=[(9.0,9.4),(9.7,10.1),(10.5,10.9),(10.8,11.2),(12.0,12.5)]; j={'Rmid3':14+20+4*2+3,'Rmid2':14+20+4*2+2,'Rthu2':14+20+2}
for k,c in j.items():
    print(k,'command deg / load deg (command-angle)')
    for lab,rs in (('s39',F),('h1',O)):
        for r in rs:
            o=rr(r); q=np.degrees(o['joints'][:,c]); m=np.degrees(o['cmd'][:,c]); print('  ',lab,r,' | '.join('%.1f-%.1f: %5.1f %5.1f'%(a,b,m[int(50*a):int(50*b)].mean(),(m-q)[int(50*a):int(50*b)].mean()) for a,b in w))

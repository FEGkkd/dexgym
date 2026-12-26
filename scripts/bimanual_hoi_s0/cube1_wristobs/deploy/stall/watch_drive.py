# watch_drive.py: waits until the console drives the robot, then keeps the last 1.5 s of every thread's state of the control process (reads /proc only, 1 ms steps,
# one efficiency core, lowest priority). When the session faults, the record is written to stall_<time>.json. Changes nothing, sends nothing.
import os,sys,time,subprocess,json
from collections import deque
os.sched_setaffinity(0,{31}); os.nice(10); EV=os.path.expanduser('~/.local/state/dex-sim2real/events.jsonl'); HERE=os.path.dirname(os.path.abspath(__file__)); DRIVE=('preparing','placing','closing','grasped','running','holding')
def tail():
    with open(EV,'rb') as f: f.seek(0,2); f.seek(max(0,f.tell()-3000)); return json.loads(f.read().splitlines()[-1])
def attach():
    pid=int(subprocess.run(['pgrep','-f','sim2real/worker.py'],capture_output=True,text=True).stdout.split()[0]); T=[]
    for t in sorted(os.listdir(f'/proc/{pid}/task'),key=int):
        b=f'/proc/{pid}/task/{t}/'; T.append((int(t),os.open(b+'stat',os.O_RDONLY),os.open(b+'schedstat',os.O_RDONLY),os.open(b+'wchan',os.O_RDONLY),open(b+'comm').read().strip()))
    return pid,T
end=time.time()+float(sys.argv[1])
while time.time()<end:
    if tail()['phase'] not in DRIVE: time.sleep(1); continue
    pid,T=attach(); ring=deque(maxlen=1500); chk=nt=time.time(); print(time.strftime('%T'),'watching',pid,len(T),'threads',flush=True)
    try:
        while True:
            time.sleep(.001); r=[time.time()]
            for tid,a,b,w,c in T:
                s=os.pread(a,300,0); s=s[s.rindex(b')')+2:].split(); x=os.pread(b,64,0).split(); r.append((s[0].decode(),int(x[0]),int(x[1]),int(x[2]),int(s[7]),int(s[9]),int(s[36]),os.pread(w,40,0).decode()))
            ring.append(r)
            if r[0]-chk>.1:
                chk=r[0]; e=tail()
                if e['phase']=='fault': n=HERE+'/stall_'+time.strftime('%H%M%S')+'.json'; json.dump(dict(event=e,threads=[(t[0]-pid,t[4]) for t in T],ring=list(ring)),open(n,'w')); print(time.strftime('%T'),e['message'][:80],n,flush=True); break
                if e['phase'] not in DRIVE: break
                if r[0]-nt>5 and len(os.listdir(f'/proc/{pid}/task'))!=len(T): nt=r[0]; [os.close(z) for t in T for z in t[1:4]]; pid,T=attach(); ring.clear()
    except (OSError,ProcessLookupError): pass
    for t in T:
        for z in t[1:4]:
            try: os.close(z)
            except OSError: pass
    time.sleep(1)

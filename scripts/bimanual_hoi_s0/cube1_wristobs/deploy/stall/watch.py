# watch.py SECONDS: passive look at the threads of the console's control process (reads /proc only, 1 ms steps, one efficiency core, lowest priority).
# Reports moments where one thread runs >8 ms without a break, waits for a CPU >4 ms or sits in D state >4 ms, with what the others did.
import os,sys,time,subprocess,json
from collections import deque
os.sched_setaffinity(0,{31}); os.nice(19)
pid=int(subprocess.run(['pgrep','-f','sim2real/worker.py'],capture_output=True,text=True).stdout.split()[0]); T=[]
for t in sorted(os.listdir(f'/proc/{pid}/task'),key=int):
    b=f'/proc/{pid}/task/{t}/'; T.append((int(t),os.open(b+'stat',os.O_RDONLY),os.open(b+'schedstat',os.O_RDONLY),b+'wchan'))
def look():
    r=[]
    for tid,a,b,w in T:
        s=os.pread(a,300,0); s=s[s.rindex(b')')+2:].split(); x=os.pread(b,64,0).split(); r.append((s[0].decode(),int(x[0]),int(x[1]),int(x[2]),int(s[7]),int(s[9]),int(s[36])))
    return time.time(),r
EV=os.path.expanduser('~/.local/state/dex-sim2real/events.jsonl')
def busy():
    with open(EV,'rb') as f: f.seek(0,2); f.seek(max(0,f.tell()-3000)); x=f.read().splitlines()[-1]
    return not any(('"phase":"%s"'%p).encode() in x for p in('fault','idle','observing','stopped'))
def vm(): return {k:int(v) for k,v in (l.split() for l in open('/proc/vmstat')) if k in('compact_stall','allocstall_normal','allocstall_movable','pgmajfault','thp_fault_alloc')}
v0=vm(); chk=time.time()
end=time.time()+float(sys.argv[1]); prev=look(); seg={i:prev for i in range(len(T))}; ring=deque(maxlen=90); n=0; late=0; mx=[0]*len(T); last=0; mainlong=[]
while time.time()<end:
    time.sleep(.001); c=look(); n+=1; late=max(late,c[0]-prev[0]); ring.append(c); hit=None
    for i in range(len(T)):
        s,run,wait,k,mi,ma,cpu=c[1][i]; o=seg[i]
        if k!=o[1][i][3]: seg[i]=c; dr=0
        else: dr=(run-o[1][i][1])/1e6; mx[i]=max(mx[i],dr)
        if dr>8: hit=(i,'runs %.1f ms without a break'%dr)
        if (wait-prev[1][i][2])>4e6: hit=(i,'waited %.1f ms for a CPU'%((wait-prev[1][i][2])/1e6))
        if s=='D' and c[0]-o[0]>.004: hit=(i,'in D for %.1f ms'%(1e3*(c[0]-o[0])))
    if hit and c[0]-last>.2:
        last=c[0]; print(time.strftime('%H:%M:%S',time.localtime(c[0]))+'.%03d'%(c[0]%1*1000),'thread',T[hit[0]][0]-pid,hit[1],'| wchan',[open(w).read()[:22] for _,_,_,w in T],'| 40 ms run', [round((c[1][i][1]-ring[max(0,len(ring)-40)][1][i][1])/1e6,1) for i in range(len(T))],flush=True)
    prev=c
    if c[0]-chk>1:
        chk=c[0]
        if busy(): print('robot in use, stopping'); break
print('samples',n,'largest own gap %.1f ms'%(1e3*late),'threads',[t[0]-pid for t in T],'longest run without a break ms',[round(x,1) for x in mx])
v1=vm(); print({k:v1[k]-v0[k] for k in v0})

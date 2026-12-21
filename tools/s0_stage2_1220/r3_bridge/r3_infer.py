"""Isolated R3 inference. The only output is a numeric diagnostic summary."""
import json,sys,os,socket,time
from pathlib import Path
# Restrict only this worker to already-allowed performance cores on Intel hybrid CPUs.
# No core reservation, realtime priority, clock/power changes or external affinity changes.
def worker_cores():
    spec=Path('/sys/devices/cpu_core/cpus')
    if spec.is_file() and os.environ.get('R3_PC_ONLY','1')=='1':
        cpus=set()
        for entry in spec.read_text().strip().split(','):
            ends=list(map(int,entry.split('-')))
            cpus.update(range(ends[0],ends[-1]+1))
        common=cpus & os.sched_getaffinity(0)
        if common:os.sched_setaffinity(0,common)
if __name__=='__main__':worker_cores()
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from r3_core import Core, LAB
from r3_io import profile, accepted, ARCHIVE, SHA

def main():
    with socket.socket(fileno=int(sys.argv[1])) as ch:
        def send(**result):
            ch.send(json.dumps(result,allow_nan=False).encode())
        mode=sys.argv[2]
        if mode not in ('shadow','fixture','logged'):raise ValueError('Unknown mode')
        cfg=profile(ARCHIVE) if mode!='shadow' else profile()
        if mode=='shadow' and not accepted(cfg):
            raise ValueError('标定未验收')
        core=Core(None if mode=='logged' else cfg)
        # Exercise the complete code path, then discard EVERY bit of rollout state.
        with np.load(LAB/'field_1000/motion.npz') as src:
            q0=src['q'][0]
        with np.load(LAB/'field_1000/camera.npz') as src:
            pc0=src['pc'][0]
        for _ in range(16):
            warm=core.step(q0[core.arm_qpos],q0[core.hand_qpos],pc0)
            core.tcp_targets(warm['cmd'][:14].reshape(2,7))
        core.reset()
        send(ready=True,sha=SHA,profile=cfg['profile_id'] if mode!='logged' else 'sim',
             backend=core.backend,device=core.device)
        while True:
            packet=ch.recv(65536)
            if not packet:break
            try:
                if len(packet)!=54*8+1024*6*4:raise ValueError('invalid packet size')
                q=np.frombuffer(packet,dtype='<f8',count=54)
                pc=np.frombuffer(packet,dtype='<f4',offset=54*8).reshape(1024,6).copy()
                start=time.perf_counter()
                row=core.step(q[:14],q[14:],pc)
                cmd=row['cmd']
                tcp=core.tcp_targets(cmd[:14].reshape(2,7))
                ms=1000*(time.perf_counter()-start)
                send(step=int(row['step']),inference_ms=ms,net_ms=core.net_ms,backend=core.backend,device=core.device,obs=len(row['x']),residual=len(row['action']),
                     tcp_shape=list(tcp.shape),fingers=len(cmd[14:]),finite=bool(np.isfinite(cmd).all()))
            except Exception as e:
                send(error=str(e))
                break
if __name__=='__main__':main()

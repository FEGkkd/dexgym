"""One-shot R3 observation diagnostics, a monitor, or explicit dry inference. No actuators."""
from pathlib import Path
import os, argparse, json, select, socket, subprocess, sys, time
from collections import Counter
import numpy as np
from r3_io import HERE, ROOT, CFG, SHA, Feedback, Display, accepted, read, profile
from r3_depth_fast import FastDepthAdapter
from r3_ros_camera import Camera

class Child:
    def __init__(self, mode, cal):
        self.c, other=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        self.c.settimeout(45)
        with other:
            backend=os.environ.get('R3_BACKEND','cuda_graph')
            self.p=subprocess.Popen(['bash','r3_launch.sh',backend,'r3_infer.py',str(other.fileno()),mode],
                    cwd=HERE,pass_fds=(other.fileno(),),stdout=sys.stderr)
        try:
            ready=self.recv()
            self.device=ready.pop('device')
            self.backend=backend
            if ready!=dict(ready=True,sha=SHA,profile='sim' if mode=='logged' else cal['profile_id'],backend=backend):raise RuntimeError('模型或标定版本不一致')
            self.c.settimeout(1.)
            self.pump=None
            self.expected=1
        except Exception:
            self.close()
            raise
    def recv(self):
        data=self.c.recv(2048)
        if not data:raise RuntimeError('R3 计算进程已退出')
        v=json.loads(data)
        if 'error' in v:raise ValueError(v['error'])
        return v
    def send(self,arm,hand,pc):
        a=np.asarray(arm);h=np.asarray(hand)
        if (a.shape!=(14,) or h.shape!=(40,) or pc.shape!=(1024,6) or not np.isfinite(pc).all()
             or not np.isfinite(a).all() or not np.isfinite(h).all() or np.max(abs(a))>2*np.pi or np.max(abs(h))>np.pi):
            raise ValueError('关节或点云输入异常，请核对维度和 rad 单位')
        self.c.send(np.r_[a,h].astype('<f8').tobytes()+pc.astype('<f4',copy=False).tobytes())
        if self.pump is not None:
            deadline=time.monotonic()+.50
            while not select.select([self.c],[],[],0)[0]:
                if time.monotonic()>deadline:raise TimeoutError('计算进程无响应')
                self.pump()
        data=self.recv()
        if (data.get('obs'),data.get('residual'),data.get('tcp_shape'),data.get('fingers'),data.get('finite'))!=(667,52,[2,3,4],40,True):
            raise ValueError('输出契约不符')
        if (data.get('step')!=self.expected or data.get('backend')!=self.backend or
                data.get('device')!=self.device or not 0<=data.get('net_ms',-1)<=data.get('inference_ms',-1)):
            raise ValueError('推理拍号、设备或计时异常')
        self.expected+=1
        return data
    def close(self):
        self.c.close()
        try:self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.terminate()
            self.p.wait(5)

def policy(**kw):
    return dict(dict(cmd_count=0,overruns=0,sha=SHA,step=0,total=944,inference_ms=None),**kw)

def extra(cal,metrics):
    bad=[]
    if not accepted(cal):bad.append('手眼标定未验收')
    if metrics.get('brightness') is None and metrics.get('frame_luma',255)<15:
        bad.append('画面亮度过低，请检查照明')
    if metrics.get('brightness') is not None and metrics['brightness']<15:
        bad.append('点云亮度中位数过低，请检查照明')
    return bad

def main(mode,seconds):
    import rclpy
    from rclpy.node import Node
    cal=profile()
    cfg=read(CFG)
    adapter=FastDepthAdapter(cfg,cal,require_native=True)
    child=None
    view=Display()
    rows=[]; packet_ids=set(); errs=Counter(); last_print=0
    rclpy.init()
    node=Node('s0_r3_readonly',enable_rosout=False,start_parameter_services=False)
    try:
        if mode=='shadow' and accepted(cal):
            child=Child('shadow',cal)
            child.pump=lambda:rclpy.spin_once(node,timeout_sec=.0003)
        cam=Camera(node,adapter,cfg)
        fb=Feedback(node)
        started=next_tick=time.monotonic()
        frozen=None
        complete=False
        last_stamps=None
        deadlines=0
        loops=0
        chain=policy()
        checked=False
        ready_samples=0
        while rclpy.ok() and (not seconds or time.monotonic()-started<seconds):
            t=time.monotonic()
            if t<next_tick:
                rclpy.spin_once(node,timeout_sec=min(.005,next_tick-t))
                continue
            late=t-next_tick
            next_tick+=.02
            if late>.02:next_tick=t+.02
            now=time.time_ns()
            loops+=1
            pc,cm,bad=cam.snapshot(now)
            joints,jm,issues=fb.snapshot(time.time_ns())
            bad=list(bad)+issues+extra(cal,cm)
            if time.monotonic()-last_print>=1 or not checked:
                checked=True
                if profile()!=cal:frozen='标定已变更，需重新启动检查'
            if mode=='shadow' and frozen is None and not complete:
                stamps=jm.get('sample_ns',[])
                if last_stamps is not None and (len(stamps)!=4 or any(new<=old for new,old in zip(stamps,last_stamps))):
                    bad.append('本拍四路关节反馈未全部更新')
                if bad or joints is None or pc is None:
                    if chain['step']:frozen='输入中断，本轮隔离推理已锁停'
                    ready_samples=0
                elif late>=.02:
                    if chain['step']:frozen='错过控制周期，本轮已锁停'
                    ready_samples=0
                else:
                    last_stamps=stamps
                    ready_samples+=1
                    if ready_samples>=10:
                        try:
                            if profile()!=cal:raise RuntimeError('标定已变更')
                            if time.monotonic()>=next_tick:raise TimeoutError('输入处理超时')
                            result=child.send(*joints,pc)
                            chain=policy(**result,cycle_ms=(time.monotonic()-next_tick+.02)*1000)
                            if time.monotonic()>next_tick:
                                chain['overruns']=1
                                frozen='单拍超过 20 ms，本轮已锁停'
                            elif chain['step']>=944:complete=True
                        except (RuntimeError,ValueError,OSError) as e:
                            frozen='隔离推理已锁停 '+str(e)
            if frozen:bad.append(frozen)
            status='现场只读 · 不发送动作' if mode=='monitor' else '现场隔离推理 · 不发送动作'
            if child:status+=' · '+child.backend
            if complete:status+=' · 已完成 944 拍'
            elif bad:status+=' · 推理阻断'
            state=dict(online=True,mode='live',status=status,blocked=bad,output_enabled=False,
                       policy=chain,camera=cm,joints=jm,calibration=dict(id=cal['profile_id'],accepted=accepted(cal)))
            view.put(state,pc)
            if time.monotonic()-last_print>=1:
                last_print=time.monotonic()
                print(json.dumps(state,ensure_ascii=False,allow_nan=False),flush=True)
            if time.monotonic()>t+.02-late:deadlines+=1
            if seconds and t-started>=1.:
                errs.update(bad)
                if pc is not None:
                    packet_ids.add(cm['depth_stamp_ns'])
                    rows.append([cm[k] for k in ['depth_age_ms','rgb_age_ms','brightness','valid_count']]+[(time.monotonic()-t)*1000])
        if seconds:
            result=dict(mode=mode,duration=time.monotonic()-started,valid_ticks=len(rows),unique_clouds=len(packet_ids),
                scheduled_loops=loops,late_loops=deadlines,inferred=chain['step'],completed=complete,
                blockers=dict(errs),columns=['depth_age_ms','rgb_age_ms','brightness','valid_count','work_ms'],
                p50_p95=np.percentile(rows,[50,95],axis=0).tolist() if rows else None,policy=chain)
            print(json.dumps(result,ensure_ascii=False),flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        if child is not None:child.close()
        view.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('monitor','shadow'))
    p.add_argument('--seconds',type=int,default=0)
    a=p.parse_args()
    if a.seconds<0:p.error('seconds must be non-negative')
    main(a.mode,a.seconds)

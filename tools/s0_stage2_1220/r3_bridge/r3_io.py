"""Actual-feedback input and display-only endpoint. No ROS command path."""
from pathlib import Path
from collections import Counter
import fcntl
import json
import os
import socket
import struct
import sys
import threading
import time
import numpy as np

HERE=Path(__file__).resolve().parent
STAGE=Path.home()/'dexgym/tools/s0_stage2_1220'
TOOLS=Path.home()/'teleop_ws/tools'
OBS=TOOLS/'cube1_observe'
sys.path.insert(0,str(OBS))
import robot
SIDES=('left','right')
NAMES=[f'{side}_{digit}{i}' for side in 'lr' for digit in ('THJ','FFJ','MFJ','RFJ','LFJ') for i in range(4)]
ROOT=Path.home()/'.local/state/dex-sim2real'
CAL=Path.home()/'hoi_ws/calibrations/d435_robot'
CFG=Path.home()/'dexgym/tools/s0_d435_1218/d435.json'
SHA='641d876b479396939d8f6cc70d43c6414572ad4a329473866465ebef2e066b06'
def read(p):
    return json.loads(p.read_text())

def profile(pid=None):
    if pid is None:pid=read(CAL/'active.json')['profile_id']
    if not pid or Path(pid).name!=pid or pid.startswith('.'): raise ValueError('标定 ID 错误')
    c=read(CAL/'profiles'/pid/'calibration.json')
    if c['profile_id']!=pid: raise ValueError('标定文件与启用记录不一致')
    return c

def accepted(c):
    gates=c.get('gates',{})
    keys={'reproj_p90_px','leave_one_pose_out_p90_px','left_right_mm','left_right_deg','samples_per_arm','complete_run'}
    return c.get('accepted') is True and keys<=set(gates) and all(x is True for x in gates.values())

ARCHIVE='20261218T125937.613946Z-02b2dd47'

class Feedback:
    """The arm positions and the Wuji SDK receipt times share the host epoch."""
    def __init__(self,node=None):
        if read(OBS/'frame_config.json')['feedback']!=NAMES:raise ValueError('手指名称契约已变更')
        self.node=node
        self.samples={}; self.last={}; self.bad={}; self.drops=Counter()
        self.topics={}; self.driver=None
        if node is not None:
            from sensor_msgs.msg import JointState
            from manus_wuji_interfaces.msg import HandState
            from tianji_interfaces.msg import RobotState
            from rclpy.qos import qos_profile_sensor_data as qos
            for side in SIDES:
                for kind,typ,tail in [('arm',JointState,'arm/joint_states'),('hand',HandState,'hand/state')]:
                    key=(kind,side)
                    name='/'+side+'_'+tail
                    self.topics[key]=name
                    def reader(k,s):
                        return lambda msg:self.add(k,s,msg,time.time_ns())
                    node.create_subscription(typ,name,reader(kind,side),qos)
            self.topics['driver']='/tianji/robot_state'
            node.create_subscription(RobotState,self.topics['driver'],self.driver_msg,qos)
        self.graph={};self.graph_at=-1
    def driver_msg(self,m):
        try:
            st=robot._stamp(m.header.stamp,time.time_ns())
            if st<=self.last.get('driver',0):raise ValueError('时钟不递增')
            self.last['driver']=st
            ok=m.feedback_valid and m.connected and not (m.left_error or m.right_error or m.state==3)
            self.driver=(st,bool(ok))
        except (ValueError,TypeError,AttributeError):
            self.driver=None

    def add(self,kind,side,m,now):
        key=kind,side
        try:
            if side not in SIDES:raise ValueError('side')
            if kind=='arm':
                st,p=robot.arm(m,side,now)
                age_from=st
            elif kind=='hand':
                if m.feedback_source!='wuji_hand2':raise ValueError('手指非 SDK 反馈')
                j=SIDES.index(side)*20
                st,p=robot.hand(m,side,now,NAMES[j:j+20])
                age_from=min(st,robot._stamp(m.header.stamp,now)-int(max(m.age_ms)*1e6))
            else:raise ValueError('kind')
            if np.max(abs(p))>(np.pi*2 if kind=='arm' else np.pi):raise ValueError('关节量纲异常')
            previous=self.last.get(key,0)
            if st<previous:raise ValueError('时间倒退')
            if st==previous:
                if key not in self.samples or not np.array_equal(self.samples[key][1],p):
                    raise ValueError('重复帧内容冲突')
                self.drops[kind+side]+=1
                return
            self.last[key]=st
            self.samples[key]=(st,p,age_from);self.bad.pop(key,None)
        except (ValueError,TypeError,AttributeError,OverflowError) as e:
            self.samples.pop(key,None)
            self.drops[kind+side]+=1
            self.bad[key]=str(e)
    def snapshot(self,now):
        reasons=[]; vals={'arm':[],'hand':[]}; ages=[]; stamps=[]
        if self.node is not None and now-self.graph_at>250_000_000:
            self.graph={key:self.node.count_publishers(topic) for key,topic in self.topics.items()}
            self.graph_at=now
        for kind,label in [('arm','臂'),('hand','手')]:
            for side,cn in zip(SIDES,'左右'):
                key=(kind,side)
                sample=self.samples.get(key)
                if self.graph.get(key,1)!=1:
                    reasons.append(cn+label+'反馈发布者 '+str(self.graph[key])+' 个')
                elif sample is None:
                    reasons.append(cn+label+'反馈缺失 '+self.bad.get(key,''))
                elif not 0<=now-sample[2]<robot.MAX_AGE_NS:
                    reasons.append(cn+label+'反馈超时或时钟异常')
                else:
                    stamps.append(sample[0]);ages.append((now-sample[2])/1e6)
                    vals[kind].extend(sample[1])
        span=(max(stamps)-min(stamps))/1e6 if len(stamps)==4 else None
        if span is not None and span>20:reasons.append('四路反馈时间差超过一拍')
        if self.node is not None and (self.graph.get('driver')!=1 or not self.driver or
            not self.driver[1] or not 0<=now-self.driver[0]<robot.MAX_AGE_NS):
            reasons.append('双臂驱动未提供有效状态')
        diag=dict(arm_count=len(vals['arm']),hand_count=len(vals['hand']),
                  sample_ns=stamps,max_age_ms=max(ages,default=None),skew_ms=span,dropped=dict(self.drops))
        return (None if reasons else (np.array(vals['arm']),np.array(vals['hand']))),diag,reasons

class Display:
    """One-way same-user Unix socket. A connection can only read a snapshot."""
    def __init__(self,root=ROOT):
        root.mkdir(mode=0o700,parents=True,exist_ok=True)
        self.lock=(root/'r3-monitor.lock').open('a')
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.path=root/'r3-view.sock'
        if self.path.is_socket():self.path.unlink()
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
        self.sock.bind(str(self.path));self.sock.listen(3);self.sock.settimeout(.25)
        self.snapshot=None;self.end=threading.Event()
        self.worker=threading.Thread(target=self.loop,daemon=True)
        self.worker.start()
    def put(self,info,pc):
        self.snapshot=(time.monotonic_ns(),info,pc)
    def loop(self):
        while not self.end.is_set():
            try:
                c,_=self.sock.accept()
                with c:
                    c.settimeout(.25)
                    if struct.unpack('3i',c.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))[1]!=os.getuid():continue
                    snap=self.snapshot
                    if not snap:continue
                    t,state,pc=snap
                    out=dict(state,sampled_mono_ns=t)
                    if pc is not None:
                        out['cloud']=np.round(pc.astype(float),5).tolist()
                    c.sendall(json.dumps(out,allow_nan=False,separators=(',',':')).encode()+b'\n')
            except (OSError,ValueError,TypeError):continue
    def close(self):
        self.end.set();self.worker.join(1)
        self.sock.close()
        if self.path.is_socket():self.path.unlink()
        self.lock.close()

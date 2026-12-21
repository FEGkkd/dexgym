"""50 Hz recorded-input tests. No rclpy.init(), transport to hardware, or action output."""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import time
from threading import Thread, Event

import numpy as np
from realsense2_camera_msgs.msg import Extrinsics
from sensor_msgs.msg import Image, CameraInfo
from r3_io import Feedback, Display, STAGE, TOOLS, CFG, ARCHIVE, read, profile
from r3_monitor import Child, policy
from r3_ros_camera import Camera
from r3_depth import DepthAdapter
from r3_depth_fast import FastDepthAdapter
from r3_fixture import make, stamp
from r3_view import read_r3

PERIOD = 20_000_000
N = 944
clock = time.monotonic_ns


class OfflineNode:
    def create_subscription(self, *args):
        return None

    def count_publishers(self, topic):
        return 1


def camera(cal):
    cfg = read(CFG)
    fast = FastDepthAdapter(cfg,cal,require_native=True)
    if not fast.native: raise RuntimeError('Missing native D435 adapter')
    cam = Camera(OfflineNode(),fast,cfg)
    msgs = {}
    with np.load(TOOLS.parent/'artifacts/d435_handeye_20261218_185510/goto.npz') as a:
        ref,diag = DepthAdapter(cfg,cal).convert(a['depth'],a['color'])
        test,other = fast.convert(a['depth'],a['color'])
        np.testing.assert_array_equal(test,ref)
        if diag!=other: raise AssertionError('D435 scan mismatch')
        for key,source in [('rgb','color'),('depth','depth')]:
            data = a[source]
            info = CameraInfo()
            msg = Image()
            msg.header.frame_id = info.header.frame_id = cfg[source]['frame']
            msg.height = info.height = data.shape[0]
            msg.width = info.width = data.shape[1]
            info.k = a['Kc' if key=='rgb' else 'Kd'].reshape(9).astype(float)
            info.distortion_model = cfg[source]['model']
            cam._receive(key+'_info',info)
            msg.encoding = 'rgb8' if key=='rgb' else '16UC1'
            msg.step = data.nbytes//data.shape[0]
            msg.data = data.tobytes()
            msgs[key] = msg
        ext = Extrinsics()
        ext.rotation = a['R_depth_to_color'].astype(float).ravel().tolist()
        ext.translation = a['t_depth_to_color'].astype(float).ravel().tolist()
        cam._receive('ext',ext)
    return cam,msgs


def summarize(ms):
    return [round(float(v),4) for v in np.percentile(ms,[50,95,99,100])]


def measure(kind,root,save):
    cal=profile(ARCHIVE)
    folder=STAGE/'sim2sim_r3/field_1000'
    with np.load(folder/'motion.npz') as a:
        q=a['q'][:-1,:54]
        depth_age=np.arange(N)*20-a['depth']
        color_age=np.arange(N)*20-a['color']
    invalid=(depth_age>200)|(color_age>250)|(abs(depth_age-color_age)>100)|(depth_age<0)|(color_age<0)
    if q.shape != (N,54): raise ValueError('Unexpected recording')
    if kind=='raw':
        cam,msgs=camera(cal)
        packets=np.arange(N)*3//5
    else:
        with np.load(folder/'camera.npz') as a:
            pc,idx=a['pc'],a['idx']
            packets=np.searchsorted(idx,np.arange(N),side='right')-1
    fresh=np.r_[True,np.diff(packets)>0]
    # Both live and test warm the real message parser BEFORE arming the clock.
    # No warm-up sample survives into the test and tick 1 is timed.
    probe=Feedback()
    for _ in range(3):
        now=time.time_ns()
        for name,side,msg in make(q[0],now):
            probe.add(name,side,msg,now)
        if probe.snapshot(now)[2]:raise AssertionError('Feedback warm-up')
    fb=Feedback()
    child=Child('fixture' if kind=='raw' else 'logged',cal)
    view=Display(root)
    stop=Event()
    reads=[]
    def sample():
        while not stop.wait(.2):
            state=read_r3(root)
            reads.append(state['online'] and len(state.get('cloud',()))==1024 and
                         state['output_enabled'] is False and state['policy']['cmd_count']==0)
    thread=Thread(target=sample,daemon=True)
    columns=['wake','camera','feedback','ipc_roundtrip','net_sync','core_tcp','work','finish']
    times=np.zeros((N,len(columns)))
    try:
        gc.collect()
        thread.start()
        epoch=time.time_ns()+30_000_000
        start=clock()+30_000_000
        for i,p in enumerate(packets):
            due=start+i*PERIOD
            wait=due-clock()
            if wait>0:time.sleep(wait*1e-9)
            t0=clock()
            now=time.time_ns()
            if kind=='raw':
                if fresh[i]:
                    capture=epoch+int(p)*1_000_000_000//30-60_000_000
                    for key in ('rgb','depth'):
                        stamp(msgs[key].header.stamp,capture-(4_000_000 if key=='rgb' else 0))
                        cam._receive(key,msgs[key])
                pts,cm,bad=cam.snapshot(time.time_ns())
                if bad or pts is None:raise ValueError((i,bad))
            else:
                pts=pc[p]
                cm=dict(points=len(pts),depth_age_ms=depth_age[i],rgb_age_ms=color_age[i])
            t1=clock()
            for name,side,msg in make(q[i],now):
                fb.add(name,side,msg,now)
            joints,jm,bad=fb.snapshot(time.time_ns())
            if joints is None or bad:raise ValueError((i,bad))
            if profile(ARCHIVE)!=cal:raise ValueError('Calibration changed')
            t2=clock()
            reply=child.send(*joints,pts)
            t3=clock()
            if reply['step']!=i+1:raise ValueError('Skipped tick')
            view.put(dict(online=True,output_enabled=False,mode='replay',status='offline',blocked=[],
                          calibration=dict(id=kind,accepted=None),camera=cm,joints=jm,policy=policy(**reply)),pts)
            end=clock()
            times[i]=[(t0-due)*1e-6,(t1-t0)*1e-6,(t2-t1)*1e-6,(t3-t2)*1e-6,reply['net_ms'],
                      reply['inference_ms'],(end-t0)*1e-6,(end-due)*1e-6]
        left=start+PERIOD*N-clock()
        if left>0:time.sleep(left*1e-9)
        elapsed=(clock()-start)*1e-9
    finally:
        stop.set()
        if thread.is_alive():thread.join()
        child.close()
        view.close()
    late=np.flatnonzero(times[:,-1]>20)
    if save:
        with open(save,'x') as f:
            np.savetxt(f,np.column_stack((np.arange(1,N+1),fresh,times)),delimiter=',',fmt='%.6f',
                       header=','.join(['tick','new_packet']+columns),comments='')
    print(json.dumps(dict(mode=kind,backend=child.backend,device=child.device,steps=N,
          packets=int(fresh.sum()),raw_unique_frames=1 if kind=='raw' else None,
          historical_bad_timing=int(invalid.sum()) if kind=='logged' else None,hardware_commands=0,
          display_reads=len(reads),display_failed=reads.count(False),elapsed_s=round(elapsed,5),
          hz=round(N/elapsed,4),misses=len(late),late_ticks=(late+1).tolist(),work_over_20=int((times[:,-2]>20).sum()),
          ms_p50_p95_p99_max={k:summarize(col) for k,col in zip(columns,times.T)},
          camera_new_ms=summarize(times[fresh,1]))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',nargs='?',default='raw',choices=('raw','logged'))
    p.add_argument('--csv')
    a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='r3-') as folder:
        measure(a.kind,Path(folder),a.csv)

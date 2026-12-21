"""Hardware-free contract test. Genuine D435 file, synthetic messages from simulated joint samples."""
import json, time
import numpy as np
from r3_io import Feedback, STAGE, HERE, TOOLS, CFG, read, profile, accepted, NAMES, ARCHIVE
from r3_depth import DepthAdapter
from r3_monitor import Child, extra
from sensor_msgs.msg import JointState
from manus_wuji_interfaces.msg import HandState

def stamp(t,n):
    t.sec,t.nanosec=divmod(n,10**9)

def make(q,now):
    out=[]
    for j,side in enumerate(['left','right']):
        a=JointState()
        a.name=[side+'_j'+str(k) for k in range(7,0,-1)]
        a.position=q[j*27:j*27+7][::-1].tolist()
        stamp(a.header.stamp,now-7_000_000)
        h=HandState();h.side=side;h.connected=True
        h.feedback_source='wuji_hand2'
        h.joint_names=NAMES[j*20:(j+1)*20][::-1]
        h.position=q[j*27+7:j*27+27][::-1].tolist()
        h.age_ms=[1.]*20
        h.position_valid=[True]*20;h.online=[True]*20;h.stale=[False]*20
        stamp(h.header.stamp,now-4_000_000)
        stamp(h.received_stamp,now-5_000_000)
        out.extend([('arm',side,a),('hand',side,h)])
    return out

def check_joints(q):
    fb=Feedback();now=time.time_ns()
    def all_ok():
        for k,s,m in make(q,now):fb.add(k,s,m,now)
        data,info,issues=fb.snapshot(now)
        assert not issues and data is not None,issues
        np.testing.assert_array_equal(data[0],q[np.r_[0:7,27:34]])
        np.testing.assert_array_equal(data[1],q[np.r_[7:27,34:54]])
        return data
    valid=all_ok()
    assert fb.snapshot(now+100_000_000)[0] is None
    for key in ('name','position','stale','feedback_source','time','old','connected','side','duplicate'):
        now+=20_000_000
        all_ok()
        k,s,m=make(q,now)[0 if key in ('name','position','time','old','duplicate') else 3]
        if key=='name':m.name[0]=m.name[1]
        if key=='position':m.position[0]=np.nan
        if key=='duplicate':m.position[0]+=1.
        if key=='stale':m.stale[0]=True
        if key=='feedback_source':m.feedback_source='simulation'
        if key=='time':stamp(m.header.stamp,now+100)
        if key=='old':stamp(m.header.stamp,now-15_000_000)
        if key=='connected':m.connected=False
        if key=='side':m.side='left'
        fb.add(k,s,m,now)
        assert fb.snapshot(now)[0] is None,key
    now+=20_000_000
    all_ok()
    for k,s,m in make(q,now+30_000_000)[:2]:fb.add(k,s,m,now+30_000_000)
    assert fb.snapshot(now+30_000_000)[0] is None
    return valid

if __name__=='__main__':
    cal=profile(ARCHIVE)
    cfg=read(CFG)
    ad=DepthAdapter(cfg,cal)
    with np.load(TOOLS.parent/'artifacts/d435_handeye_20261218_185510/goto.npz') as a:
        ad.check_intrinsics(a['Kd'],a['Kc'])
        np.testing.assert_allclose(a['R_depth_to_color'].reshape(3,3).T,cfg['ext']['R'])
        np.testing.assert_allclose(a['t_depth_to_color'].reshape(3),cfg['ext']['t'])
        pc,diag=ad.convert(a['depth'],a['color'])
    if cal['profile_id']=='20261218T125937.613946Z-02b2dd47':
        np.testing.assert_allclose(pc,np.load(STAGE/'sim2sim_r3/real_goto.npy'),rtol=0,atol=1e-6)
    assert not accepted(dict(cal,accepted=False))
    assert extra(cal,{'brightness':1})
    with np.load(STAGE/'sim2sim_r3/field_1000/motion.npz') as m:
        q=m['q']
        feedback=check_joints(q[0])
    # Same message types as live. No DDS publishers. Compare joint order at every tick.
    f=Feedback()
    epoch=time.time_ns()
    for i,sample in enumerate(q[:-1]):
        tick=epoch+i*20_000_000
        for k,side,msg in make(sample,tick):f.add(k,side,msg,tick)
        values,diag_j,blocked=f.snapshot(tick)
        assert not blocked and values is not None,(i,blocked)
        np.testing.assert_array_equal(values[0],sample[np.r_[0:7,27:34]])
        np.testing.assert_array_equal(values[1],sample[np.r_[7:27,34:54]])
    assert i+1==944
    child=Child('fixture',cal)
    try:
        fail=0
        for arm,hand in [(feedback[0][:-1],feedback[1]),(feedback[0],np.ones(40)*30)]:
            try:child.send(arm,hand,pc)
            except ValueError:fail+=1
        assert fail==2
        reply=child.send(*feedback,pc)
        assert reply['step']==1
    finally:child.close()
    print(json.dumps(dict(input='archived D435 + synthetic arm and hand ROS messages',camera=diag,
                  joint_checks=True,typed_steps=i+1,reply=reply,output_enabled=False),ensure_ascii=False))

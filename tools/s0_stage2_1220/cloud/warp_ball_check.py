"""First-use MuJoCo-Warp installation check with one free object and a plane."""
import numpy as np
import mujoco as mj
import mujoco_warp as mjw
import warp as wp
import json
wp.init()
xml='<mujoco><option timestep="0.002"/><worldbody><geom type="plane" size="1 1 .1"/><body pos="0 0 .1"><freejoint/><geom type="sphere" size=".025" mass=".1"/></body></worldbody></mujoco>'
m=mj.MjModel.from_xml_string(xml)
d=mj.MjData(m)
wp.set_device('cuda:0')
wm=mjw.put_model(m)
wd=mjw.put_data(m,d,nworld=2,nconmax=12,njmax=64)
err=[]
for i in range(160):
    mj.mj_step(m,d)
    mjw.step(wm,wd)
    z=wd.qpos.numpy()[:,2]
    err.append(float(np.max(np.abs(z-d.qpos[2]))*1000))
out=dict(steps=len(err),max_mm=max(err),end_mm=err[-1],z_cpu=float(d.qpos[2]),z_gpu=float(z[0]))
print(json.dumps(out,allow_nan=False))
assert out['max_mm']<0.5

"""Render a gt_suite trace of the clip in env.sh: policy (left) | reference (right), real time, object error overlay.
usage (env.sh sourced, via host.sh): render_trace.py TRACE.npz OUT.mp4 [--label TEXT]"""
import argparse, os, subprocess
os.environ.setdefault('MUJOCO_GL', 'egl')
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import xyzw_to_wxyz
from dexgym.tasks.direct.bimanual_hoi_s0.ppo_render import ffmpeg_path
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
W, H, FPS = 640, 480, 25

ap = argparse.ArgumentParser()
ap.add_argument('trace', type=Path); ap.add_argument('out', type=Path); ap.add_argument('--label', default='POLICY')
a = ap.parse_args()
_, model, ref, _ = open_cube1_scene(os.environ['LIBRARY'], os.environ['CLIP'], None, os.environ['Q'])
z = dict(np.load(a.trace)); fr = z['frame_index']; n = len(fr)
lay = Layout(model); dp = mujoco.MjData(model); dr = mujoco.MjData(model)
rend = mujoco.Renderer(model, height=H, width=W)
cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = .55; cam.azimuth = 132.; cam.elevation = -18.
a.out.parent.mkdir(parents=True, exist_ok=True)
proc = subprocess.Popen([ffmpeg_path(), '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pixel_format',
                         'rgb24', '-video_size', f'{2*W}x{H}', '-framerate', str(FPS), '-i', '-', '-an', '-vcodec',
                         'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', str(a.out)], stdin=subprocess.PIPE)
for i in list(range(0, n, 2)) + [n - 1] * FPS:  # 50 Hz controls at 25 fps = real time
    f = int(fr[i])
    dp.qpos[lay.finger_qpos] = z['actual_finger_q'][i]
    dp.qpos[lay.wrist_qpos] = xyzw_to_wxyz(z['actual_wrist_pose'][i])
    dp.qpos[lay.object_qpos] = xyzw_to_wxyz(z['actual_object_pose'][i])
    dr.qpos[lay.finger_qpos] = ref.q_ref[f]
    dr.qpos[lay.wrist_qpos] = xyzw_to_wxyz(ref.wrist_pose_ref[f])
    dr.qpos[lay.object_qpos] = xyzw_to_wxyz(ref.object_pose_ref[f])
    cam.lookat[:] = ref.object_pose_ref[f][:3]
    imgs = []
    for d in (dp, dr):
        mujoco.mj_kinematics(model, d); rend.update_scene(d, camera=cam); imgs.append(rend.render().copy())
    img = Image.fromarray(np.concatenate(imgs, 1)); g = ImageDraw.Draw(img)
    po, go = z['actual_object_pose'][i], ref.object_pose_ref[f]
    pe = 1000 * np.linalg.norm(po[:3] - go[:3])
    re = np.degrees((Rotation.from_quat(po[3:]) * Rotation.from_quat(go[3:]).inv()).magnitude())
    g.rectangle((0, 0, 2 * W, 26), fill='black')
    g.text((10, 6), f'{os.environ["CLIP"]}  step {f:04d}/{ref.control_intervals}  t={f*.02:5.2f}s   object error '
           f'{pe:5.1f} mm {re:5.1f} deg', fill='orange' if (pe > 10 or re > 15) else 'white')
    g.text((10, 30), a.label, fill='white'); g.text((W + 10, 30), 'REFERENCE', fill='white')
    proc.stdin.write(np.asarray(img).tobytes())
proc.stdin.close(); assert proc.wait() == 0; rend.close(); print('wrote', a.out, n, 'controls')

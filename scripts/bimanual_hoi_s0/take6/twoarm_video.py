"""Video of one whole two-arm run (twoarm.sh run) from what it stored: front view and the robot's own camera, with the part of the task and the block's error.
usage (training machine, LAB_HOME and LAB_FONT set, MUJOCO_GL=egl): twoarm_video.py RUN_DIR BUNDLE.npz ROLES.npy OUT.mp4 TITLE [still]"""
import os, subprocess, sys
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation as R

run, bundle, roles, out, title = sys.argv[1:6]
still = len(sys.argv) > 6
font = lambda s: ImageFont.truetype(os.environ["LAB_FONT"], s)
arms, truth, z, role = np.load(f"{run}/arms.npy")[4::5, 14:], np.load(f"{run}/truth.npy"), np.load(bundle), np.load(roles)[:, 0]
m = mj.MjModel.from_xml_path(os.environ["LAB_HOME"] + "/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml")
d = mj.MjData(m)
at = [m.joint(f"Joint{j}_{s}").qposadr[0] for s in "LR" for j in range(1, 8)]
hand = [m.joint(i).qposadr[0] for i in range(m.njnt) if m.joint(i).name[:2] in ("l_", "r_")]
assert len(hand) == 40
block, W = m.joint("cube1_free").qposadr[0], z["world_from_reference"]
opt = mj.MjvOption(); opt.geomgroup[:] = [1, 1, 0, 0, 1, 1]; opt.sitegroup[:] = 0
w, h, top = 720, 480, 72
render = mj.Renderer(m, h, w)
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = (W @ np.r_[z["object_ref"][:, :3].mean(0), 1])[:3]; cam.distance, cam.azimuth, cam.elevation = .75, 90, -20
near = mj.MjvCamera(); near.type = mj.mjtCamera.mjCAMERA_FREE
near.lookat[:] = cam.lookat; near.distance, near.azimuth, near.elevation = .55, 60, -45
sym = [R.from_rotvec(v).as_matrix() for v in [(0, 0, k * np.pi / 2) for k in range(4)]]
sym += [s @ R.from_rotvec((np.pi, 0, 0)).as_matrix() for s in sym]
ref = R.from_quat(z["object_ref"][:, 3:]).as_matrix()
part = {(True, False): "左手单独", (True, True): "双手一起", (False, True): "右手单独", (False, False): ""}


def frame(i):
    d.qpos[at] = arms[i]; d.qpos[hand] = truth[i, :40]
    x = truth[i, 54:61]; q = (R.from_matrix(W[:3, :3]) * R.from_quat(x[3:])).as_quat()
    d.qpos[block:block + 3] = W[:3, :3] @ x[:3] + W[:3, 3]; d.qpos[block + 3:block + 7] = q[[3, 0, 1, 2]]
    mj.mj_kinematics(m, d); mj.mj_camlight(m, d)
    views = []
    for c in (cam, near):
        render.update_scene(d, camera=c, scene_option=opt); views.append(render.render().copy())
    g = int(truth[i, 61]); B = R.from_quat(x[3:]).as_matrix()
    e = min(np.degrees(np.arccos(np.clip((np.trace(ref[g].T @ B @ s) - 1) / 2, -1, 1))) for s in sym)
    im = Image.new("RGB", (2 * w, h + top), "white"); im.paste(Image.fromarray(np.concatenate(views, 1)), (0, top)); t = ImageDraw.Draw(im)
    t.text((14, 6), title, fill=(20, 60, 160), font=font(24))
    t.text((14, 40), f"{i / 50:4.1f} 秒   {part[tuple(bool(v > .5) for v in role[g])]}   方块比参考差 {e:3.0f}°，{1000 * np.linalg.norm(x[:3] - z['object_ref'][g, :3]):3.0f} 毫米", fill=(20, 20, 20), font=font(22))
    return np.asarray(im)


if still:
    Image.fromarray(np.concatenate([frame(i) for i in (100, len(truth) // 2, len(truth) - 1)])).save(out)
else:
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * w}x{h + top}", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                           "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for i in range(0, len(truth), 2):
        ff.stdin.write(frame(i).tobytes())
    ff.stdin.close(); ff.wait()
print(out)

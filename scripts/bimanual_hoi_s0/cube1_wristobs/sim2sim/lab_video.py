"""Video of one lab_new1.py run: view from the front of the desk and the D435 view.  usage: PLACE=text [PUSH=text] lab_video.py RUN/lab.npz OUT.mp4 TITLE [still]"""
import sys, os, subprocess, numpy as np, mujoco as mj
from pathlib import Path; from PIL import Image, ImageDraw, ImageFont
H = Path(os.environ['LAB_HOME']); FN = os.environ['LAB_FONT']; F = lambda s: ImageFont.truetype(FN, s)
src, out, title = sys.argv[1:4]; still = len(sys.argv) > 4; z = np.load(src); q, ph, E = z['qpos'], np.array(z['phase']), z['E']; W, HH, T = 848, 480, 76
m = mj.MjModel.from_xml_path(str(H/'dexgym/tools/s0_sim2sim_lab_20261218/lab.xml')); d = mj.MjData(m); opt = mj.MjvOption(); opt.geomgroup[:] = [1, 1, 0, 0, 1, 1]; opt.sitegroup[:] = 0; r = mj.Renderer(m, HH, W, max_geom=2600)
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE; cam.lookat[:] = [0, -.44, 1.19]; cam.distance, cam.azimuth, cam.elevation = .86, 90, -24        # standing in front of the desk, facing the robot
def draw(c): r.update_scene(d, camera=c, scene_option=opt); r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1; r.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0; return r.render().copy()
cap = ['双手先合拢', os.environ['PLACE'], '松手，方块自己待住', '策略在跑']; EV = list(z['events']) if os.environ.get('PUSH') else []; EL = 15; idx = [i for i in range(len(q)) if not (ph[i] == 0 and i < 60)]; n0 = int((ph < 3).sum())
if still: idx = [int(np.flatnonzero(ph == 0)[-1]), int(np.flatnonzero(ph == 2)[-1]), n0+int(.5*(len(q)-n0))]
ff = None if still else subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{2*W}x{HH+T}', '-r', '25', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-threads', '3', '-crf', '23', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
S = []
for i in idx:
    d.qpos[:] = q[i]; mj.mj_kinematics(m, d); mj.mj_camlight(m, d); im = Image.new('RGB', (2*W, HH+T), 'white'); im.paste(Image.fromarray(np.concatenate([draw(cam), draw('d435_rgb')], 1)), (0, T)); g = ImageDraw.Draw(im)
    g.text((14, 6), title, fill=(20, 60, 160), font=F(24)); g.text((165, 6), cap[ph[i]], fill=(20, 20, 20), font=F(24))
    if ph[i] == 3: k = min(2*(i-n0)+1, len(E)-1); e = E[k]; any(t <= k < t+EL+10 for t in EV) and g.text((W+470, 6), os.environ['PUSH'], fill=(200, 30, 30), font=F(24)); g.text((W+14, 6), f'方块和参考差 {e[0]:.0f} 毫米，{e[1]:.0f} 度', fill=(180, 30, 30) if e[1] > 30 or e[0] > 20 else (40, 40, 40), font=F(24))
    g.text((14, 42), '站在桌前看机器人', fill=(90, 90, 90), font=F(18)); g.text((W+14, 42), 'D435 看到的画面', fill=(90, 90, 90), font=F(18))
    if still: S.append(np.asarray(im))
    else: ff.stdin.write(im.tobytes())
if still: Image.fromarray(np.concatenate(S)).save(out)
else: ff.stdin.close(); ff.wait()
print(out, len(idx), 'frames', flush=True)

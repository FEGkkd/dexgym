"""Pose policy sidecar: cube poses of the localizer + joint feedback in, one command per request out.

It never talks to the robot. The Sim2Real worker asks for one step per 20 ms tick and sends the result through its own exclusive
controller channel, with every stop it already has.
Socket ~/.local/state/dex-sim2real/pose-drive.sock (SOCK_SEQPACKET, JSON):
  status -> ready, blockers, warnings, pose link numbers      pose -> newest cube pose (for the page)
  reset {fingers, start: 0} -> a new episode                  step -> cmd (54): two wrist poses xyz+xyzw in the reference frame, 40 fingers
Without a cube pose for max_age_ms the policy is paused: step keeps answering the last command and the reference waits.
It goes on when the pose is back within resume_s; later, or when the block was seen away from the hands, it stays paused until the operator stops.
Missing or stale joint feedback is an error, never a command.
"""
import argparse, gc, hashlib, json, os, select, shutil, socket, sys, time
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
R3 = Path.home()/'dexgym/tools/s0_stage2_1220/r3_bridge'
sys.path[:0] = [str(HERE), str(R3)]


def fast_cores():
    """Only the performance cores of this hybrid CPU, no priority change (as r3_infer.py)."""
    spec = Path('/sys/devices/cpu_core/cpus')
    if spec.is_file():
        cpus = set()
        for part in spec.read_text().strip().split(','): a = list(map(int, part.split('-'))); cpus.update(range(a[0], a[-1]+1))
        if cpus & os.sched_getaffinity(0): os.sched_setaffinity(0, cpus & os.sched_getaffinity(0))


import numpy as np
import pose_core as C
from r3_io import CAL, NAMES, Feedback, accepted, profile, read

ROOT = Path.home()/'.local/state/dex-sim2real'
SOCK = Path(os.environ.get('POSE_DRIVE_SOCK', ROOT/'pose-drive.sock'))
RUNS = Path(os.environ.get('POSE_DRIVE_RUNS', ROOT/'pose_runs'))
MS = C.MS


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Joints(Feedback):
    """The four checked feedback streams of the R3 sidecar; every arm sample also goes into the pairing buffer."""

    def __init__(self, node, cube): self.cube = cube; self.newest = {}; super().__init__(node, skew_ms=50)

    def add(self, kind, side, m, now):
        super().add(kind, side, m, now); s = self.samples.get((kind, side)); self.newest[kind, side] = m
        if kind == 'arm' and s is not None: self.cube.joints(C.SIDES.index(side), s[0], s[1])

    def load(self):
        """The `effort` of the newest arm and hand messages in the order of the positions, only for the recording: arms the measured joint torque of the Marvin SDK, fingers what the hand SDK
        reports (its limit is set in amperes, the unit of the reading is not documented).  NaN where the driver marks it invalid or sends none."""
        out = np.full(54, np.nan)
        for i, side in enumerate(C.SIDES):
            for kind, at, names in (('arm', 7*i, [f'{side}_j{k}' for k in range(1, 8)]), ('hand', 14+20*i, NAMES[20*i:20*i+20])):
                try:
                    m = self.newest[kind, side]; e = np.array(m.effort, float); own = list(m.name if kind == 'arm' else m.joint_names)
                    if kind == 'hand': e[~np.array(m.effort_valid, bool)] = np.nan
                    out[at:at+len(names)] = e[[own.index(x) for x in names]]
                except (KeyError, AttributeError, TypeError, ValueError, IndexError): pass
        return out


class Recorder:
    """Every tick of an episode as .npy memory maps in pose_runs/<time>/. A recorder error ends the recording, never the control."""

    def __init__(self): self.f = None

    @staticmethod
    def blocker():
        """Every take6 run has to leave a record: no start without room for it (one run is about 45 MB)."""
        try:
            RUNS.mkdir(parents=True, exist_ok=True); free = shutil.disk_usage(RUNS).free
            if not os.access(RUNS, os.W_OK): return '记录文件夹不能写：'+str(RUNS)
            if free < 1e9: return '磁盘只剩 %.1f GB，这次会没有记录，请先腾出空间' % (free/1e9)
        except OSError as e: return '记录文件夹不能用：'+str(e)

    def start(self, total, meta, columns):
        self.f = None
        try:
            from numpy.lib.format import open_memmap
            d = RUNS/time.strftime('%Y%m%dT%H%M%S'); d.mkdir(parents=True, exist_ok=True); n = 3*total

            def mm(k, shape, t, n=n):
                a = open_memmap(d/(k+'.npy'), mode='w+', dtype=t, shape=(n,)+shape)
                with open(d/(k+'.npy'), 'r+b') as g: os.posix_fallocate(g.fileno(), 0, os.fstat(g.fileno()).st_size)     # room now: a full disk later would kill this process on a write
                return a
            self.f = dict(joints=mm('joints', (54,), '<f8'), stamps=mm('stamps', (6,), '<i8'), wrist=mm('wrist', (2, 7), '<f8'), twist=mm('twist', (2, 6), '<f8'), qd=mm('qd', (40,), '<f8'), seen=mm('seen', (4, 2, 7), '<f8'), obs=mm('obs', (columns,), '<f4'), action=mm('action', (52,), '<f4'), cmd=mm('cmd', (54,), '<f8'), effort=mm('effort', (54,), '<f4'), info=mm('info', (5,), '<f8'), poses=mm('poses', (9,), '<f8', 4*n))
            (d/'meta.json').write_text(json.dumps(dict(meta, columns=dict(stamps='now,arm_l,arm_r,hand_l,hand_r,picture', info='step,paused,cube_age_ms,cube_held,compute_ms', poses='picture_ns-t0,arrival_ns-t0,xyz,xyzw', joints='arm_l 7,arm_r 7,hand_l 20,hand_r 20 measured rad', cmd='wrist_l xyz xyzw,wrist_r xyz xyzw,hand_l 20,hand_r 20', effort='as joints: arm torque of the SDK, finger reading of the hand SDK (unit not documented)'), t0=time.time_ns()), ensure_ascii=False)); self.t0 = json.loads((d/'meta.json').read_text())['t0']; self.k = self.p = 0
        except Exception as e: print('record off: '+str(e), file=sys.stderr, flush=True); self.f = None

    def tick(self, **v):
        f = self.f
        if f is None or self.k >= len(f['info']): return
        try:
            for k, x in v.items(): f[k][self.k] = x
            self.k += 1
        except Exception as e: print('record off: '+str(e), file=sys.stderr, flush=True); self.f = None

    def pose(self, stamp, now, p):
        f = self.f
        if f is not None and self.p < len(f['poses']): f['poses'][self.p] = np.r_[float(stamp-self.t0), float(now-self.t0), p]; self.p += 1


class Drive:
    def __init__(self, node, cfg, cal):
        from geometry_msgs.msg import PoseStamped
        from rclpy.qos import qos_profile_sensor_data as qos
        from sensor_msgs.msg import CameraInfo
        self.node, self.cfg, self.cal = node, cfg, cal; path = HERE/'policies'/cfg['policy']; self.sha = digest(path); self.core = C.Core(path, cal=cal, correction=cfg.get('correction'), frame=cfg['frame_id'], max_age_ms=cfg['max_age_ms']); self.cube = self.core.cube
        self.active = (CAL/'active.json').read_bytes(); self.fb = Joints(node, self.cube); self.pictures = deque(maxlen=400); self.seen = deque(maxlen=30); self.info = None; self.graph = (-1, 0); self.rec = Recorder(); self.running = self.gone = False; self.error = ''; self.last = None; self.paused = None; self.n = 0; self.until = 0.; self.ms = deque(maxlen=200)
        node.create_subscription(PoseStamped, cfg['topic'], self.on_pose, qos); node.create_subscription(CameraInfo, cfg['camera']+'/color/camera_info', self.on_info, qos); self.warm()

    def warm(self):
        """Run the whole path once and forget it, so that the first real step is not slower."""
        d = self.core.b.d; now = 10**18; p = C.Policy(self.core.b); w = d['wrist_ref'][0]; seen = np.repeat(C.relative(w, d['object_ref'][0][None])[None], 4, 0)
        for _ in range(3): p.reset(w, np.zeros((2, 6)), d['q_ref'][0]); [p.step(d['q_ref'][0], np.zeros(40), w, np.zeros((2, 6)), seen) for _ in range(12)]
        self.core.g.wrists(d['home'])

    def on_info(self, m): self.pictures.append(m.header.stamp.sec*10**9+m.header.stamp.nanosec); self.info = (m.header.frame_id, m.width, m.height, tuple(m.k))

    def on_pose(self, m):
        now = time.time_ns(); a, q = m.pose.position, m.pose.orientation; st = m.header.stamp.sec*10**9+m.header.stamp.nanosec; p = np.array([a.x, a.y, a.z, q.x, q.y, q.z, q.w])
        self.seen.append(st); self.cube.pose(st, p, m.header.frame_id, now)
        if self.running: self.rec.pose(st, now, p)

    def links(self, now):
        """What must be right about the cube pose before an episode, without the pose value itself."""
        out = []; t, n = self.graph
        if now-t > 500*MS: self.graph = (now, self.node.count_publishers(self.cfg['topic'])); n = self.graph[1]
        if n == 0: out.append('定位程序没有运行（定位窗口被关掉，或采集站正在录制，都会停）')
        elif n > 1: out.append('定位话题有 %d 个发布者，只能留一个' % n)
        recent = [x for x in self.seen if now-x < 1000*MS]
        if n and recent:
            if not self.pictures: out.append('标定过的相机 '+self.cfg['camera']+' 没有画面')
            elif sum(x in self.pictures for x in recent) < .5*len(recent): out.append('定位程序用的不是标定过的相机 '+self.cfg['camera'])
        if self.info and self.info[0] != self.cfg['frame_id']: out.append('相机坐标系名称和标定不一致')
        try: same = (CAL/'active.json').read_bytes() == self.active
        except OSError: same = False
        if not same: out.append('手眼标定已更换，请重启平台后再开始')
        return out

    def link(self, now):
        e = self.cube.error(); lat = sorted(self.cube.latency); r = dict(rate_hz=round(self.cube.rate(), 1), age_ms=None, latency_ms=round(lat[len(lat)//2], 1) if lat else None, latency_p95_ms=round(lat[int(.95*(len(lat)-1))], 1) if lat else None, mm=None, deg=None, counts=dict(self.cube.counts), topic=self.cfg['topic'])
        if e: r.update(age_ms=round((now-e['stamp'])/MS, 1), mm=round(e['mm'], 1), deg=round(e['deg'], 1))
        return r

    def status(self):
        now = time.time_ns(); start = self.cfg['start']; blockers, warnings = [], []; r = self.link(now)
        if not self.running:
            joints, jm, bad = self.fb.snapshot(now); blockers = list(bad)+self.links(now); why = self.cube.check(now, start['max_age_ms'])
            if why and not any('定位' in b for b in blockers): blockers.append(why)
            if not why and r['mm'] is not None:
                far = '方块离起始位置 %.0f mm、%.0f°' % (r['mm'], r['deg'])
                if r['mm'] > start['block_mm'] or r['deg'] > start['block_deg']: blockers.append(far+'，请先放到手里')
                elif r['mm'] > start['hint_mm'] or r['deg'] > start['hint_deg']: warnings.append('提示（不阻断）：'+far)
            if self.rec.blocker(): blockers.append(self.rec.blocker())
            if self.cfg.get('correction'): warnings.append('提示：已补上实测偏差（'+self.cfg['correction'].get('note', '手指零位、双手位置')+'）')
            if not accepted(self.cal): warnings.append('提示：手眼标定未验收（仅提示，不阻断）')
            K = np.array(self.cal['camera']['K']).ravel(); i = self.info
            if i and (i[1], i[2]) == (self.cal['camera']['width'], self.cal['camera']['height']) and np.abs(np.array(i[3])-K).max() > 1.: warnings.append('提示：相机内参和标定时不同')
        else:
            if self.paused: warnings.append(self.pause_text(now))
            if self.rec.f is None: warnings.append('这次运行没有留下记录')
        return dict(ok=True, ready=not self.error, error=self.error, step=self.n, total=self.core.total, start=0, blockers=blockers, warnings=warnings, links=[] if self.running else self.links(now), pose=r, backend='CPU', policy=self.core.b.label, policy_sha=self.sha[:12], calibration=self.cal['profile_id'], calibration_accepted=accepted(self.cal), paused=bool(self.paused), inference_ms=round(float(np.median(self.ms)), 2) if self.ms else None)

    def pause_text(self, now):
        s = (now-self.paused)/1e9
        if self.gone: return '方块已离开双手，策略停在第 %d 拍，不会自动继续。请先点「停止」，再伸手' % self.n
        return '方块位姿丢失，策略停在第 %d 拍保持（%.1f 秒）' % (self.n, s)+('，不再自动继续，请点「停止」' if s > self.cfg['resume_s'] else '')

    def pose(self):
        e = self.cube.error(); now = time.time_ns()
        return dict(ok=True, calibration=self.cal['profile_id'], stamp=None) if e is None else dict(ok=True, calibration=self.cal['profile_id'], stamp=e['stamp'], camera=C.pose7(e['camera']).tolist(), mm=e['mm'], deg=e['deg'], reason=self.cube.reason, bad=self.links(now) if not self.running else [])

    def reset(self, fingers, start):
        if int(start) != 0: raise ValueError('该策略只能从第 0 帧开始')
        now = time.time_ns(); bad = self.links(now)+[x for x in [self.cube.check(now, self.cfg['start']['max_age_ms'])] if x]
        if bad: raise RuntimeError('；'.join(bad))
        f = None if fingers is None else C._array(fingers, (40,), '手指指令'); self.core.reset(f); self.last = self.paused = None; self.gone = False; self.n = 0; self.error = ''; self.running = True; self.until = time.monotonic()+1.
        self.rec.start(self.core.total, dict(policy=self.core.b.info, policy_sha=self.sha, calibration=self.cal['profile_id'], config=self.cfg, fingers=None if f is None else f.tolist()), self.core.b.info['observation']); gc.collect()
        return dict(ok=True, step=0, start=0, total=self.core.total)

    def step(self):
        t0 = time.perf_counter(); self.until = time.monotonic()+1.
        if not self.running: raise RuntimeError('策略未开始')
        now = time.time_ns(); joints, jm, bad = self.fb.snapshot(now)
        if joints is None: raise RuntimeError('关节反馈缺失：'+'；'.join(bad))
        arm, hand = joints; st = jm['sample_ns']; reply = dict(ok=True, feedback_ns=int(max(st)), inputs_ms=1e3*(time.perf_counter()-t0), warnings=[]); why = self.cube.check(now)
        if self.last is not None and (why or self.paused):
            if self.paused is None: self.paused = now
            # Far finds since the last good pose: the block fell out of the hands and people reach for it (2026-12-23 22:37). Never go on by itself then.
            self.gone = self.gone or self.cube.away >= 3
            if why or self.gone or now-self.paused > self.cfg['resume_s']*1e9:
                self.core.state.update(arm, hand, st[:2], st[2:]); self.rec.tick(joints=np.r_[arm, hand], stamps=[now, *st, 0], cmd=self.last, effort=self.fb.load(), info=[self.n, 1, 0, 0, 0])
                return dict(reply, step=self.n, cmd=self.last.tolist(), paused=True, warnings=[self.pause_text(now)], inference_ms=0., total_ms=1e3*(time.perf_counter()-t0))
            self.paused = None
        t1 = time.perf_counter(); r = self.core.step(arm, hand, st[:2], st[2:], now); ms = 1e3*(time.perf_counter()-t1); self.ms.append(ms); cmd = r['cmd']
        if not np.isfinite(cmd).all(): raise RuntimeError('策略输出无效')
        self.n, self.last = r['step'], cmd; self.rec.tick(joints=np.r_[arm, hand], stamps=[now, *st, r['cube_stamp']], wrist=r['wrist'], twist=r['twist'], qd=r['qd'], seen=r['seen'], obs=r['obs'], action=r['action'], cmd=cmd, effort=self.fb.load(), info=[self.n, 0, r['cube_age_ms'], r['cube_held'], ms])
        return dict(reply, step=self.n, cmd=cmd.tolist(), paused=False, inference_ms=ms, total_ms=1e3*(time.perf_counter()-t0), cube_age_ms=round(r['cube_age_ms'], 1), depth_age_ms=round(r['cube_age_ms'], 1))

    def idle(self):
        """The worker stopped asking: the episode is over."""
        if self.running and time.monotonic() > self.until: self.running = False; self.paused = None; self.core.stop()


def serve(parent):
    fast_cores(); import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    cfg, cal = read(HERE/'pose_input.json'), profile(); rclpy.init(args=[]); node = Node('s0_pose_drive', enable_rosout=False, start_parameter_services=False); drive = Drive(node, cfg, cal); ex = SingleThreadedExecutor(); ex.add_node(node)
    SOCK.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if SOCK.is_socket(): SOCK.unlink()
    lis = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); lis.bind(str(SOCK)); os.chmod(SOCK, 0o600); lis.listen(4); clients = []; gc.collect(); gc.freeze(); gc.disable(); full = time.monotonic()+5.
    print('pose drive ready', drive.core.b.label, cal['profile_id'], cfg['topic'], flush=True)
    try:
        while rclpy.ok():
            if parent and os.getppid() != parent: break
            try: ex.spin_once(timeout_sec=.0005)
            except Exception:
                if rclpy.ok(): raise
                break   # stopped by a signal
            drive.idle()
            for s in select.select([lis]+clients, [], [], 0)[0]:
                if s is lis: clients.append(lis.accept()[0]); continue
                try: data = s.recv(4096)
                except OSError: data = b''
                if not data: clients.remove(s); s.close(); continue
                req = None
                try:
                    req = json.loads(data); op = req.get('op')
                    out = drive.step() if op == 'step' else drive.pose() if op == 'pose' else drive.status() if op == 'status' else drive.reset(req.get('fingers'), req.get('start', 0)) if op == 'reset' else (_ for _ in ()).throw(ValueError('unknown op'))
                except Exception as e: out = dict(ok=False, error=str(e)[:400] or type(e).__name__)
                out['id'] = req.get('id') if isinstance(req, dict) else None
                try: s.send(json.dumps(out, ensure_ascii=False, allow_nan=False).encode())
                except (OSError, ValueError): pass
                if gc.get_count()[0] >= 700: gc.collect(0)
            if not drive.running and time.monotonic() > full: gc.collect(); full = time.monotonic()+5.
    finally:
        lis.close(); SOCK.unlink(missing_ok=True); node.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--parent', type=int, default=0); serve(p.parse_args().parent)

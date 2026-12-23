"""Test only, private ROS domain: publishes the robot's feedback topics and the localizer's cube pose, following the policy's commands.
fake_robot.py SCRIPT   SCRIPT: ok | stop_pose (no poses from t=6 s to 6.4 s, then from 9 s for ever) | second (a second pose publisher)
Refuses to run in domain 0."""
import os, sys, time, json, socket, threading
from pathlib import Path
import numpy as np
if os.environ.get('ROS_DOMAIN_ID', '0') == '0' or os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST': sys.exit('private domain only')
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(Path.home()/'dexgym/tools/s0_stage2_1220/r3_bridge')]
import pose_core as C, arm_ik
from r3_io import NAMES, profile
import rclpy
from rclpy.qos import qos_profile_sensor_data as qos
from sensor_msgs.msg import JointState, CameraInfo
from geometry_msgs.msg import PoseStamped
from manus_wuji_interfaces.msg import HandState
from tianji_interfaces.msg import RobotState


class Fake:
    def __init__(self, node, bundle, cal):
        self.drop = False
        self.b = C.Bundle(bundle); self.g = C.Geometry(self.b, cal); self.node = node; d = self.b.d; self.cal = cal
        self.arm = arm_ik.solve(self.g, d['wrist_ref'][0], d['home']); self.hand = d['q_ref'][0].copy(); self.cube = C.mat(d['object_ref'][0]); self.poses = True; self.rng = np.random.default_rng(0); self.queue = []; self.lock = threading.Lock(); self.delay = .045
        p = node.create_publisher; self.pa = {s: p(JointState, f'/{s}_arm/joint_states', qos) for s in C.SIDES}; self.ph = {s: p(HandState, f'/{s}_hand/state', qos) for s in C.SIDES}; self.pr = p(RobotState, '/tianji/robot_state', qos); self.pp = p(PoseStamped, '/m6d_robot/object_pose', 5); self.pc = p(CameraInfo, '/camera/camera/color/camera_info', qos)
    def stamp(self, m, t): m.header.stamp.sec, m.header.stamp.nanosec = int(t//10**9), int(t % 10**9); return m
    def feedback(self):
        t = time.time_ns()
        for s, side in enumerate(C.SIDES):
            m = self.stamp(JointState(), t); m.name = [f'{side}_j{k}' for k in range(1, 8)]; m.position = self.arm[7*s:7*s+7].tolist(); self.pa[side].publish(m)
            h = self.stamp(HandState(), t); h.side = side; h.joint_names = NAMES[20*s:20*s+20]; h.position = self.hand[20*s:20*s+20].tolist(); h.connected = h.enabled = True; h.state = 'ENABLED'; h.feedback_source = 'wuji_hand2'; h.received_stamp = h.header.stamp
            h.online = h.position_valid = h.velocity_valid = h.effort_valid = [True]*20; h.stale = [False]*20; h.age_ms = [1.]*20; self.ph[side].publish(h)
        r = self.stamp(RobotState(), t); r.connected = True; r.feedback_valid = True; r.state = 1; r.enabled = r.homed = True; self.pr.publish(r)
    def picture(self):
        t = time.time_ns(); c = self.stamp(CameraInfo(), t); c.header.frame_id = 'camera_color_optical_frame'; c.width, c.height = self.cal['camera']['width'], self.cal['camera']['height']; c.k = [float(x) for x in np.ravel(self.cal['camera']['K'])]; self.pc.publish(c)
        if self.poses: self.queue.append((time.monotonic()+self.delay, t, C.pose7(C.inv(self.g.reference_camera)@(C.mat(np.r_[self.cube[:3, 3]+[0, 0, -.3], C.pose7(self.cube)[3:]]) if self.drop else self.cube))))
    def flush(self):
        while self.queue and self.queue[0][0] <= time.monotonic():
            _, t, p = self.queue.pop(0); m = self.stamp(PoseStamped(), t); m.header.frame_id = 'camera_color_optical_frame'; a, q = m.pose.position, m.pose.orientation; a.x, a.y, a.z, q.x, q.y, q.z, q.w = [float(x) for x in p]; self.pp.publish(m)


class Client:
    def __init__(self, path): self.s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); self.s.settimeout(3); self.s.connect(str(path)); self.n = 0
    def __call__(self, op, **k):
        self.n += 1; t = time.perf_counter(); self.s.send(json.dumps(dict(k, op=op, id=self.n)).encode()); r = json.loads(self.s.recv(65536)); assert r['id'] == self.n; r['round_ms'] = 1e3*(time.perf_counter()-t); return r


def main(script):
    rclpy.init(); node = rclpy.create_node('fake_robot'); cal = profile(); f = Fake(node, sorted((HERE.parent.parent if False else Path.home()/'dexgym/tools/pose_policy/policies').glob('*.npz'))[-1], cal); stop = threading.Event()
    def world():
        k = 0; t = time.monotonic()
        while not stop.is_set():
            with f.lock: f.feedback(); f.flush(); (k % 7 == 0) and f.picture()      # 200 Hz feedback, 28 pictures a second
            k += 1; t += .005; time.sleep(max(0, t-time.monotonic()))
    if script == 'second': node.create_publisher(PoseStamped, '/m6d_robot/object_pose', 5)
    threading.Thread(target=world, daemon=True).start(); time.sleep(1.); c = Client(os.environ['POSE_DRIVE_SOCK']); w0 = time.monotonic()
    while c('status')['blockers'] and time.monotonic()-w0 < 12: time.sleep(.25)      # discovery can take a few seconds
    print('connected after', round(1+time.monotonic()-w0, 1), 's'); s = c('status'); print('status', json.dumps(s, ensure_ascii=False)); print('pose', json.dumps(c('pose'), ensure_ascii=False)[:330])
    if script == 'second' or s['blockers']: print('reset', c('reset', fingers=f.hand.tolist(), start=0)); return
    print('reset', c('reset', fingers=f.hand.tolist(), start=0)); t0 = time.monotonic(); ms, rt, ages, err, paused, n, last = [], [], [], [], 0, 0, None; b = f.b.d; W = [C.mat(x) for x in b['wrist_ref'][0]]; rel = np.stack([C.inv(W[s])@C.mat(b['object_ref'][0]) for s in range(2)]); t = t0; full = 0
    while n < s['total'] and time.monotonic()-t0 < 30:
        el = time.monotonic()-t0; f.poses = not (script == 'stop_pose' and (6 < el < 6.4 or 8 < el < 9.5 or el > 12))
        f.drop = script == 'drop' and 6 < el < 7.5      # the block falls out of the hands, later something is seen at the old place again
        r = c('step')
        if not r['ok']: print('step', n, r['error']); break
        if script in ('stop_pose', 'drop') and r['paused'] != bool(last): print(round(el, 2), 's paused' if r['paused'] else 's goes on', r['step'], r['warnings'])
        last = r['paused']; paused += r['paused']; full += 1
        if (script == 'stop_pose' and el > 15.5) or (script == 'drop' and el > 11): print('status', c('status')['warnings']); break
        cmd = np.array(r['cmd']); n = r['step']; ms.append(r['inference_ms']); rt.append(r['round_ms']); r['paused'] or ages.append(r['cube_age_ms'])
        q = arm_ik.solve(f.g, cmd[:14].reshape(2, 7), f.arm, 6)
        with f.lock: f.arm = q; f.hand = np.clip(cmd[14:], b['finger_range'][:, 0], b['finger_range'][:, 1]); w = f.g.wrists(q); f.cube = C.mat(b['object_ref'][min(max(n-10, 0), len(b['object_ref'])-1)])
        i = min(max(n-10, 0), len(b['wrist_ref'])-1); err.append(1e3*np.linalg.norm(cmd[:14].reshape(2, 7)[:, :3]-b['wrist_ref'][i][:, :3], axis=1).max()); t += .02; time.sleep(max(0, t-time.monotonic()))
    p = lambda x: np.percentile(x, [50, 95, 99, 100]).round(2).tolist(); print(json.dumps(dict(steps=n, ticks=full, paused=paused, seconds=round(time.monotonic()-t0, 2), inference_ms=p(ms), round_trip_ms=p(rt), cube_age_ms=p(ages), wrist_off_reference_mm=p(err)), ensure_ascii=False)); print('status', json.dumps(c('status'), ensure_ascii=False)); stop.set(); time.sleep(.05)


if __name__ == '__main__': main(sys.argv[1])

"""The whole software chain without a robot: Session (the console's state machine) -> pose sidecar -> Session -> controller packets
-> arm joints solved from those packets -> feedback topics and camera poses in a private ROS domain -> sidecar.
usage: e2e.sh DOMAIN [SIM2REAL_DIR]. In-memory output, synthetic device; refuses domain 0."""
import os, sys, json, time, threading
from pathlib import Path
if os.environ.get('ROS_DOMAIN_ID', '0') == '0' or os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE') != 'LOCALHOST': sys.exit('private domain only')
S = Path(sys.argv[1]).resolve(); sys.path[:0] = [str(S), str(S.parent/'cube1_observe')]; HERE = Path(__file__).resolve().parent; sys.path.append(str(HERE))
import numpy as np
import test_r3_frame0 as base, session, pose_frame0, pose_station
from pose_frame0 import PoseFrameZero, PoseDriveClient, f
pose_frame0.SOCK = Path(os.environ['POSE_DRIVE_SOCK']); pose_frame0.DIR = Path(os.environ.get('POSE_POLICY_DIR') or pose_frame0.DIR); fake = __import__('fake_robot'); import rclpy, arm_ik; C = fake.C


class Client(PoseDriveClient):
    def start(self): threading.Thread(target=self._watch, daemon=True).start()     # the test script has already started the sidecar


pose_frame0.PoseDriveClient = Client; rclpy.init(); node = rclpy.create_node('fake_robot'); policy = PoseFrameZero(); b = policy.bundle; robot = fake.Fake(node, pose_frame0.DIR/'policies'/policy.input['policy'], fake.profile()); D = b.d
robot.arm, robot.hand = D['home'].copy(), np.zeros(40); stop = threading.Event(); port = base.MemoryPort(); dev = base.Device(); say = lambda *a: print(*a, flush=True)


def world():
    k = 0; t = time.monotonic()
    while not stop.is_set():
        with robot.lock: robot.feedback(); robot.flush(); (k % 8 == 0) and robot.picture()
        k += 1; t += .005; time.sleep(max(0, t-time.monotonic()))


def measured():
    """what the robot station reports: joints, and the wrists by the controller's own calibration"""
    w = np.stack([policy.old_bases[s]@robot.g.base_wrist(s, robot.arm[7*s:7*s+7]) for s in range(2)]); dev.overrides.update(arm=robot.arm.copy(), q=robot.hand.copy(), wrist=np.stack([f.pose7(x) for x in w]))


def follow(packet):
    """the controller: TCP pose in each arm base -> joints (the packet alone, nothing from the policy)"""
    T = [f.mat(x)@policy.palms[s] for s, x in enumerate(packet[:14].reshape(2, 7))]; q = arm_ik.solve(robot.g, np.stack([f.pose7(robot.g.reference_base[s]@T[s]) for s in range(2)]), robot.arm, 8)
    with robot.lock: robot.arm = q; robot.hand = packet[14:].copy()


s = session.Session(policy, port, real=lambda: dev, commission=base.FakeCommission(), preparation_only=False)
dev.overrides.update(driver_state='HOMED', left_hand_state='CONNECTED_DISABLED', right_hand_state='CONNECTED_DISABLED', object_source='m6d', air_stream_live=True, disagreement=None, object=f.pose7(policy.placement.table_cubes[0])); robot.cube = C.mat(D['object_ref'][0]); robot.cube[:3, 3] += (0, 0, .15); threading.Thread(target=world, daemon=True).start(); measured(); policy.start_drive(); time.sleep(3)
track, late, inf = [], [], []; t = time.monotonic(); n = 0


def tick(k=1, until=None):
    global t, n
    for _ in range(k):
        s.last_beat = time.monotonic(); t0 = time.monotonic(); s.tick(); late.append(1e3*(time.monotonic()-t0))
        if len(port.frames) > n: follow(port.frames[-1]); n = len(port.frames)
        measured(); t = max(t+.02, time.monotonic()-.05); time.sleep(max(0, t-time.monotonic()))
        if until and until(): return True
    return not until


act = lambda a: s.command(a, s.revision, a in ('prepare', 'close', 'start'), 'offline'); ok = True


def check(name, good, *more):
    global ok; ok &= bool(good); say('ok  ' if good else 'FAIL', name, *more)


tick(5); check('observing', 'prepare' in s.options()[0], s.status()['policy']); act('prepare'); dev.overrides.update(driver_state='ENABLED', arms_enabled=True, command_allowed=True, motion_allowed=True)
check('prepare', tick(1500, lambda: s.phase == 'placing'), s.phase, 'ticks', n, 'close' in s.options()[0]); act('close'); check('close', tick(400, lambda: s.phase == 'grasped'), s.phase); tick(30)
a, why = s.options(); check('start refused while the cube is 150 mm away', 'start' not in a, why); st = robot.g.wrists(robot.arm); check('wrists at frame 0', max(np.linalg.norm(st[k][:3, 3]-D['wrist_ref'][0][k, :3]) for k in range(2)) < 1e-3, 'mm', [round(1e3*float(np.linalg.norm(st[k][:3, 3]-D['wrist_ref'][0][k, :3])), 4) for k in range(2)])
check('fingers at frame 0', np.abs(robot.hand-D['q_ref'][0]).max() < 1e-3)
with robot.lock: robot.cube = C.mat(D['object_ref'][0])
tick(50); a, why = s.options(); check('start offered', 'start' in a, why); act('start'); base_n = len(port.frames); late.clear(); t0 = time.monotonic(); rel = [C.inv(x)@robot.cube for x in robot.g.wrists(robot.arm)]
while s.phase == 'running' and time.monotonic()-t0 < 25:
    k = s.k; i = min(max(k-10, 0), b.states-1)
    with robot.lock: robot.cube = robot.g.wrists(robot.arm)[0]@C.inv(C.mat(D['wrist_ref'][i][0]))@C.mat(D['object_ref'][i])      # the block goes with the left hand as in the reference
    robot.poses = not 5. < time.monotonic()-t0 < 5.8; tick(); inf.append(policy.last_ms); track.append(1e3*max(np.linalg.norm(robot.g.wrists(robot.arm)[x][:3, 3]-D['wrist_ref'][i][x, :3]) for x in range(2)))
robot.poses = True; el = time.monotonic()-t0; p = lambda x: np.percentile(x, [50, 95, 99, 100]).round(2).tolist()
check('run to the end', s.phase == 'holding' and s.k == policy.total, 'step', s.k, 'of', policy.total, 'in %.2f s' % el, 'frames', len(port.frames)-base_n); check('wrist path near the reference', max(track) < 60, 'mm', p(track)); say('     whole tick ms', p(late), ' request ms', p(inf), 'missed steps', sum('跳过' in e['message'] for e in s.events), 'clamped ticks', getattr(s, 'clamp_total', 0))
tick(20); check('holds after the end', s.phase == 'holding'); act('stop'); check('stop', not s.drive, s.phase); say('events', [e['message'] for e in s.events][-6:]); stop.set(); time.sleep(.1); say('ALL OK' if ok else 'FAILED'); os._exit(0 if ok else 1)

"""The whole take6 run through the platform's software without a robot and without ROS: Session (the page's state machine) -> policy process -> Session -> controller packets -> arm joints solved
from those packets -> feedback and block poses -> policy process.  Order as on the robot: prepare, hands a little open, block into the left hand, close, let go, start, 40 s, hold, stop.
flow_test.sh SIM2REAL_DIR POLICY_DIR [ok|gap|lost]    gap: no block poses for 0.4 s, 0.8 s and 1.5 s while one hand holds; lost: the block falls at 20 s"""
import json, os, sys, threading, time
from pathlib import Path

S, DIR, script = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]; HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(S), str(S.parent/'cube1_observe')]; import fake_ros; fake_ros.install(); os.environ.update(ROS_DOMAIN_ID='99', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')   # asked for by the shared fake_robot.py
import numpy as np
import test_r3_frame0 as base, session, pose_frame0, take6_frame0
from hand_geometry import HandGeometry
sys.path.append(str(HERE.parents[1]/'cube1_wristobs/deploy')); pose_frame0.SOCK = Path(os.environ['POSE_DRIVE_SOCK']); take6_frame0.DIR = DIR; import fake_robot as fake, arm_ik; C, f = fake.C, pose_frame0.f


class Client(pose_frame0.PoseDriveClient):
    def start(self): threading.Thread(target=self._watch, daemon=True).start()     # flow_test.sh has already started the policy process


pose_frame0.PoseDriveClient = Client; policy = take6_frame0.Take6FrameZero(); b = policy.bundle; D = b.d; robot = fake.Fake(fake_ros.Node(), DIR/'policies'/policy.input['policy'], fake.profile())
for q in (*robot.pa.values(), *robot.ph.values()): q.publish = (lambda send, first: lambda m: (setattr(m, 'effort', [first+.01*k for k in range(len(m.position))]), send(m)))(q.publish, 1. if 'arm' in q.topic else 2.)     # loads for the recording
robot.arm, robot.hand = D['home'].copy(), np.zeros(40); stop = threading.Event(); port = base.MemoryPort(); dev = base.Device(); say = lambda *a: print(*a, flush=True); t = time.monotonic(); n = 0; late = []; ok = True


def world():
    k = 0; t = time.monotonic()
    while not stop.is_set():
        with robot.lock: robot.feedback(); robot.flush(); (k % 4 == 0) and robot.picture()      # 200 Hz feedback, 50 pictures a second
        k += 1; t += .005; time.sleep(max(0, t-time.monotonic()))


def measured():
    w = np.stack([policy.old_bases[s]@robot.g.base_wrist(s, robot.arm[7*s:7*s+7]) for s in range(2)]); dev.overrides.update(arm=robot.arm.copy(), q=robot.hand.copy(), wrist=np.stack([f.pose7(x) for x in w]))


def follow(packet):
    """the controller: TCP pose in each arm base -> joints (the packet alone, nothing from the policy)"""
    T = [f.mat(x)@policy.palms[s] for s, x in enumerate(packet[:14].reshape(2, 7))]; q = arm_ik.solve(robot.g, np.stack([f.pose7(robot.g.reference_base[s]@T[s]) for s in range(2)]), robot.arm, 8)
    with robot.lock: robot.arm = q; robot.hand = packet[14:].copy()


def tick(k=1, until=None):
    global t, n
    for _ in range(k):
        s.last_beat = time.monotonic(); t0 = time.monotonic(); s.tick(); late.append(1e3*(time.monotonic()-t0))
        if len(port.frames) > n: follow(port.frames[-1]); n = len(port.frames)
        measured(); t = max(t+.02, time.monotonic()-.05); time.sleep(max(0, t-time.monotonic()))
        if until and until(): return True
    return not until


def check(name, good, *more):
    global ok; ok &= bool(good); say('ok  ' if good else 'FAIL', name, *more)


s = session.Session(policy, port, real=lambda: dev, commission=base.FakeCommission(), preparation_only=False); s.hand_geometry = HandGeometry(); act = lambda a: s.command(a, s.revision, a in ('prepare', 'close', 'start'), 'offline')
dev.overrides.update(driver_state='HOMED', left_hand_state='CONNECTED_DISABLED', right_hand_state='CONNECTED_DISABLED', object_source='m6d', air_stream_live=True, disagreement=None, object=f.pose7(policy.placement.table_cubes[0]))
O, Wr = D['object_ref'], D['wrist_ref']; robot.cube = C.mat(O[0]); robot.cube[:3, 3] += (0, 0, .15); threading.Thread(target=world, daemon=True).start(); measured(); policy.start_drive(); time.sleep(3)
tick(5); say(s.status()['policy']); check('waits for prepare', 'prepare' in s.options()[0], s.options()); act('prepare'); dev.overrides.update(driver_state='ENABLED', arms_enabled=True, command_allowed=True, motion_allowed=True)
t0 = time.monotonic(); check('at the start, hands a little open', tick(1500, lambda: s.phase == 'placing'), '%.1f s' % (time.monotonic()-t0)); away = np.degrees(D['q_ref'][0]-robot.hand); check('open by 15 deg', 14.9 < away.max() < 15.01 and away.min() > -.01, away.max().round(2))
a, why = s.options(); check('no start before closing', 'close' in a and 'start' not in a, why)
with robot.lock: robot.cube = C.mat(O[0])
tick(50); act('close'); check('closed on the block', tick(400, lambda: s.phase == 'grasped'), s.phase); check('fingers at the start', np.abs(robot.hand-D['q_ref'][0]).max() < 1e-3); st = robot.g.wrists(robot.arm); check('wrists at the start', max(np.linalg.norm(st[k][:3, 3]-Wr[0][k, :3]) for k in range(2)) < 1e-3)
with robot.lock: robot.cube[:3, 3] += (0, 0, .15)
tick(50); a, why = s.options(); check('no start without the block', 'start' not in a, why)
for far, allowed in ((.020, False), (.012, True)):      # the start limit of pose_input.json, 15 mm / 15 deg
    with robot.lock: robot.cube = C.mat(O[0]); robot.cube[:3, 3] += (0, 0, far)
    tick(100); a, why = s.options(); check('%.0f mm off: start %s' % (1e3*far, 'offered' if allowed else 'refused'), ('start' in a) == allowed, why, policy.drive_state().get('warnings'))
with robot.lock: robot.cube = C.mat(O[0])
tick(100); a, why = s.options(); check('start offered', 'start' in a, why); act('start'); first = len(port.frames); late.clear(); t0 = time.monotonic(); inf, track, paused, gap = [], [], 0, dict(gap=[(5., 5.4), (9., 9.8), (31., 32.5)]).get(script, []); role = D['hand_role'][:, 0]; right = int(np.flatnonzero(role[:, 1] > .5)[0]) if role.ndim == 2 else 1000; lost = None
while s.phase == 'running' and time.monotonic()-t0 < 60:
    k, el = s.k, time.monotonic()-t0; i = min(max(k-10, 0), b.states-1); h = int(i > right+100); robot.poses = not any(x < el < y for x, y in gap); robot.drop = script == 'lost' and el > 20
    with robot.lock: robot.cube = robot.g.wrists(robot.arm)[h]@C.inv(C.mat(Wr[i][h]))@C.mat(O[i])      # the block goes with the hand that holds it
    tick(); inf.append(policy.last_ms); paused += s.k == k; track.append(1e3*max(np.linalg.norm(robot.g.wrists(robot.arm)[x][:3, 3]-Wr[i][x, :3]) for x in range(2)))
    if script == 'lost' and el > 24: break
el = time.monotonic()-t0; p = lambda x: np.percentile(x, [50, 95, 99, 100]).round(2).tolist()
if script == 'lost': w = policy.drive_state().get('warnings'); check('block lost: stands still, does not go on by itself', s.phase == 'running' and paused > 150 and any('停止' in x for x in w), 'step', s.k, 'paused ticks', paused, w)
else: check('run to the end', s.phase == 'holding' and s.k == policy.total, 'step', s.k, 'of', policy.total, 'in %.1f s' % el, 'packets', len(port.frames)-first, 'paused ticks', paused); tick(100); check('holds after the end', s.phase == 'holding')
check('wrist path near the reference', max(track) < 60, 'mm', p(track)); say('     whole tick ms', p(late), ' policy ms', p(inf), 'missed steps', sum('跳过' in e['message'] for e in s.events), 'clamped ticks', getattr(s, 'clamp_total', 0)); act('stop'); check('stop', not s.drive, s.phase); say('events', [e['message'] for e in s.events][-12:])
run = sorted(Path(os.environ['POSE_DRIVE_RUNS']).iterdir())[-1]; o, i = np.load(run/'obs.npy', mmap_mode='r'), np.load(run/'info.npy', mmap_mode='r'); steps = int(((i[:, 0] > 0) & (i[:, 1] == 0)).sum()); e = np.load(run/'effort.npy', mmap_mode='r')[steps//2]; check('recording', o.shape[1] == 1205 and steps == s.k and np.abs(o[steps//2]).max() > 0, o.shape, steps, '%.0f MB' % (sum(x.stat().st_size for x in run.iterdir())/1e6)); check('loads in the recording', np.allclose(e, np.r_[1+.01*np.arange(7), 1+.01*np.arange(7), 2+.01*np.arange(20), 2+.01*np.arange(20)]), e[[0, 7, 14, 34]]); stop.set(); time.sleep(.1); say('ALL OK' if ok else 'FAILED'); os._exit(0 if ok else 1)

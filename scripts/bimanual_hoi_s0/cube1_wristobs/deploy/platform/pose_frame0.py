"""Pose-policy mode (clip "new 1"): frame 0, close and the real policy run for the paired operator console.

Same workflow and the same stops as the R3 mode (r3_frame0.FrameZero). Different: the policy reads the cube POSE of the
real-time localizer instead of point clouds, and runs in its own sidecar (~/dexgym/tools/pose_policy/pose_drive.py).
The frame-0 geometry comes from the policy bundle and the active D435 hand-eye profile; the common table frame and the
per-side correction for the legacy controller bases are the R3 ones.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np

import frames as f
import policy as legacy
from r3_frame0 import DriveClient, FrameZero
import r3_placement
from r3_placement import Placement, _check_calibration, _rigid

DIR = Path.home()/'dexgym/tools/pose_policy'
STATE = Path.home()/'.local/state/dex-sim2real'
SOCK, LOG = STATE/'pose-drive.sock', STATE/'pose-drive.log'
OPEN_SCALE = .6          # prepare: finger flexion x 0.6, then Close goes to the frame-0 shape
WORDS = (('R3 策略边车', '策略进程'), ('R3 边车', '策略进程'), ('r3-drive.log', 'pose-drive.log'), ('GRU 与历史', '历史'), ('主 D435 方块位姿流', '方块位姿'), ('核对独立支撑与人员撤离，等待空中定位', '可点「合拢」'), ('合拢保持，禁止接管', '合拢保持，请把方块放进双手里'), ('R3 ', ''), ('R3', '位姿策略'))


def _core():
    """pose_core of the deployed policy directory, whatever else is on the path."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('pose_core', DIR/'pose_core.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault('pose_core', module)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True, eq=False)
class PosePlacement(Placement):
    calibration_digest: str = ''

    def assert_current(self):
        if r3_placement._snapshot()[-1] != self.calibration_digest:
            raise ValueError('D435 标定或配置已变更，请重启平台')


def load(table_base, tcp_from_palm):
    """The policy bundle and its frame-0 placement in the common table frame."""
    config = json.loads((DIR/'pose_input.json').read_text())
    path = DIR/'policies'/config['policy']
    core = _core()
    bundle = core.Bundle(path)
    pid, raw, cfg, digest = r3_placement._snapshot()
    cal = json.loads(raw)
    _, base_cam = _check_calibration(pid, cal, json.loads(cfg))
    g = core.Geometry(bundle, cal)
    if not np.allclose(g.tcp_from_wrist, tcp_from_palm, rtol=0, atol=1e-6):
        raise ValueError('策略的掌根安装位与控制器不一致')
    ref_cam = _rigid(np.linalg.inv(g.W) @ np.asarray(cal['T_simworld_camera'], float), 'reference_camera')
    if not np.allclose(ref_cam, g.reference_camera, rtol=0, atol=1e-6):
        raise ValueError('策略参考系与手眼标定不一致')
    table_base = _rigid(table_base, 'T_table_base', True)
    cam_ref = np.linalg.inv(ref_cam)
    cams = table_base @ base_cam
    table_ref = cams @ cam_ref
    # What the controller will get for frame 0 must be the policy's own idea of that pose in each arm base.
    d = bundle.d
    cube, wrists = core.mat(d['object_ref'][0]), np.stack([core.mat(w) for w in d['wrist_ref'][0]])
    for side in range(2):
        a = np.linalg.inv(table_base[side]) @ table_ref[side] @ wrists[side]
        b = np.linalg.inv(g.reference_base[side]) @ wrists[side]
        if np.abs(a-b).max() > 2e-5:
            raise ValueError('起始腕位在控制器和策略里不一致')
    fingerprint = sha256((digest+sha256(path.read_bytes()).hexdigest()).encode()).hexdigest()
    result = PosePlacement(pid, fingerprint, path.name, np.array(d['q_ref'][0], float), cube, wrists, cam_ref @ cube, cam_ref @ wrists,
                           base_cam, cams[0].copy(), table_ref, table_ref @ wrists, table_ref @ cube,
                           np.stack([np.eye(4), cams[0] @ np.linalg.inv(cams[1])]), digest)
    for value in vars(result).values():
        if isinstance(value, np.ndarray):
            if not np.isfinite(value).all():
                raise ValueError('起始位姿含非有限值')
            value.setflags(write=False)
    result.assert_current()
    return bundle, config, result


class PoseDriveClient(DriveClient):
    """The same bounded request channel as R3, to the pose sidecar."""

    def start(self):
        env = {k: os.environ[k] for k in ('HOME', 'USER', 'LOGNAME', 'LANG', 'XDG_RUNTIME_DIR') if k in os.environ}
        env['PATH'] = '/usr/local/bin:/usr/bin:/bin'
        with LOG.open('ab') as log:
            self.proc = subprocess.Popen(['/bin/bash', str(DIR/'run_pose.sh'), 'drive', '--parent', str(os.getpid())],
                                         env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, close_fds=True)
        threading.Thread(target=self._watch, daemon=True, name='pose-drive-status').start()

    @staticmethod
    def _connect():
        import socket
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        sock.settimeout(.2)
        sock.connect(str(SOCK))
        sock.setblocking(False)
        return sock


class PoseFrameZero(FrameZero):
    pose_policy = True
    start_frame = 0
    open_scale = OPEN_SCALE
    cube_limits = (10., 15.)     # hint colours of the page only: mm, degrees

    def __init__(self):
        self.frame_config = Path(f.__file__).with_name('frame_config.json')
        legacy.verify(self.frame_config, '0321971875d35bead0219ad22590de3bd8555d1f3464a25e1227a4d36c8af879')
        legacy.verify(legacy.TRIAL/'summary.json', '5fee812980f94cddb6a7adab0b0107606158361276a4c3a149869a872686fec9')
        legacy.verify(legacy.TRIAL/'placement.npz', 'fb29fbfd8d831a96a6c09f7b78f08d4f716049504eaf377253652b7c49de2c16')
        cfg = json.loads((legacy.TRIAL/'summary.json').read_bytes())['config']
        self.lead = int(round(float(cfg['lead_in'])*50))
        self.settle = int(round(float(cfg['settle'])*50))
        with np.load(legacy.TRIAL/'placement.npz', allow_pickle=False) as p:
            self.home = legacy.vector(p['home'], (14,))
        sides = ('left', 'right')
        self.old_bases = np.stack([f._transform(f._CAL['sides'][s]['T_world_base']) for s in sides])
        self.palms = np.stack([f._PALM[s] for s in sides])
        self.bundle, self.input, self.placement = load(self.old_bases, self.palms)
        p = self.placement
        self.total = int(self.bundle.total)
        self.real = self.sim = p.table_ref[0]
        self.label = '位姿策略 · 新 1 · %s · 准备 / 合拢 / 开始策略 · %s' % (self.bundle.label, p.profile_id)
        self._output = None
        self._bases = np.linalg.inv(p.common_from_table @ self.old_bases)
        self._bases.setflags(write=False)
        if not np.allclose(self._bases @ p.table_camera, p.base_camera, rtol=0, atol=1e-8):
            raise ValueError('双基座变换不闭合')
        if f.gravity_tilt(self.real) > legacy.LIMITS['tilt_deg']:
            raise ValueError('参考系重力倾角超限')

    @staticmethod
    def say(text):
        """The shared session texts, without the R3 wording."""
        for a, b in WORDS:
            text = text.replace(a, b)
        return text

    @staticmethod
    def station_parts():
        from pose_station import PoseStation, close_evidence, SOURCE
        return PoseStation, close_evidence, SOURCE

    def start_drive(self):
        if self.drive is None:
            self.drive = PoseDriveClient()
            self.drive.start()

    def prepare_issues(self):
        """The localizer and the policy process must already run before anything is enabled: a ROS node that joins while the
        arms or hands hold has stalled their drivers (2026-12-23 19:22)."""
        state = self.drive_state()
        if not state.get('ready'):
            return [state.get('error') or '策略进程加载中']
        return list(state.get('links') or [])

    def drive_state(self):
        state = super().drive_state()
        return dict(state, error=self.say(state.get('error') or ''))

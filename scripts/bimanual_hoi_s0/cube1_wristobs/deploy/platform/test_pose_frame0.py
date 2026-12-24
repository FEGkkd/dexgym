"""The pose-policy mode through every R3 session test (same stages, same stops), plus its own geometry, wording and link.
Synthetic feedback, in-memory packets only."""
import json
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

import session
import test_r3_frame0 as base
from pose_frame0 import PoseFrameZero, SOCK, f
from pose_station import SOURCE, PoseStation, close_evidence


class TestPoseFrameZero(base.TestFrameZero):
    def setUp(self):
        with patch.multiple(base, FrameZero=lambda config: PoseFrameZero(), SOURCE=SOURCE, close_evidence=lambda *a: ''), \
                patch.object(PoseFrameZero, 'start_drive', lambda self: None), \
                patch.object(PoseFrameZero, 'prepare_issues', lambda self: []):
            super().setUp()
        if self._testMethodName != 'test_prepare_needs_the_localizer_first':
            self.p.prepare_issues = lambda: []      # the shared R3 tests prepare without a policy process

    def test_prepare_close_start_hold_stop(self):
        st = self.s.status()
        self.assertTrue(st['policy'].startswith('位姿策略 · 新 1 · '))
        self.assertEqual((st['r3_start'], st['total']), (0, 714))
        self.assertEqual((st['limits']['object_mm'], st['limits']['object_deg']), (10., 15.))
        self.grasp()
        actions, issues = self.s.options()
        self.assertNotIn('start', actions)
        self.assertTrue(any('策略进程未启动' in i for i in issues), issues)
        drive = self.fake_drive(total=12)
        self.act('start', True)
        self.assertEqual((drive.resets, drive.start), (1, 0))
        np.testing.assert_allclose(drive.fingers, self.a.fingers)
        n = len(self.port.frames)
        for _ in range(12):
            self.tick()
        self.assertEqual((self.s.phase, self.s.k, len(self.port.frames)-n), ('holding', 12, 12))
        for packet in self.port.frames[n:]:
            self.check_packet(packet, self.a.fingers)
        st = self.s.status()
        text = json.dumps(st, allow_nan=False, ensure_ascii=False)
        for word in ('R3', 'GRU', '点云'):
            self.assertNotIn(word, json.dumps([st['events'], st['blockers'], st['policy']], ensure_ascii=False), text[:300])
        self.act('stop', False)
        self.assertFalse(self.s.drive)

    def test_running_fingers_clamped_to_measured_and_jump(self):
        self.reworded(super().test_running_fingers_clamped_to_measured_and_jump, '手指限幅：running')

    def test_close_clamps_blocked_fingers(self):
        self.reworded(super().test_close_clamps_blocked_fingers, '手指限幅：closing')

    def reworded(self, test, words):
        """The base test looks for its event with the R3 wording."""
        with patch.object(self.s, 'say', str):
            test()
        self.assertTrue(any(words in e['message'] for e in self.s.events))

    def test_paused_policy_keeps_sending_the_last_command(self):
        self.grasp()
        drive = self.fake_drive(total=50)
        orig = drive.request
        def request(op, limit, **e):
            out = orig(op, limit, **e)
            if op == 'step' and self.pause:
                drive.n -= 1
                out['step'] = drive.n
                out['paused'] = True
            return out
        drive.request, self.pause = request, False
        self.act('start', True)
        for _ in range(5): self.tick()
        self.pause, n = True, len(self.port.frames)
        for _ in range(30): self.tick()
        self.assertEqual((self.s.phase, self.s.k, len(self.port.frames)-n), ('running', 5, 30))
        self.pause = False
        self.tick()
        self.assertEqual(self.s.k, 6)

    def test_start_waits_for_the_pose(self):
        self.grasp()
        drive = self.fake_drive()
        drive.state = dict(drive.state, blockers=['方块位姿已过期'])
        actions, issues = self.s.options()
        self.assertNotIn('start', actions)
        self.assertIn('方块位姿已过期', issues)

    def test_prepare_needs_the_localizer_first(self):
        drive = self.fake_drive()
        self.assertIn('prepare', self.s.options()[0])
        drive.state = dict(drive.state, links=['定位程序没有运行'])
        actions, issues = self.s.options()
        self.assertNotIn('prepare', actions)
        self.assertIn('定位程序没有运行', issues)
        self.p.drive = None
        self.assertNotIn('prepare', self.s.options()[0])

    def test_hint_text(self):
        row = dict(object=f.pose7(self.a.table_cubes[0]))
        self.assertEqual(close_evidence(row, self.a, 0, 0), '')
        row['object'][0] += .02
        self.assertIn('20 mm', close_evidence(row, self.a, 0, 0))
        self.assertIn('还没有方块位姿', close_evidence({}, self.a, 0, 0))


class TestPoseStation(unittest.TestCase):
    """The cube of the sidecar on the page: position in the table frame, freshness, lost link."""

    def test_view(self):
        p = PoseFrameZero()
        station = PoseStation(p.placement)
        cam = f.pose7(p.placement.camera_cube)
        answer = dict(ok=True, calibration=p.placement.profile_id, bad=[], camera=list(cam))
        class Link:
            def __init__(self, path): assert path == SOCK
            def get(self):
                if answer.get('raise'): raise OSError('x')
                return dict(answer)
            def close(self): pass
        with patch('pose_station.Link', Link):
            answer['stamp'] = time.time_ns()-40_000_000
            t = threading.Thread(target=station._vision, args=(None,), daemon=True)
            t.start()
            time.sleep(.1)
            view = station._view
            self.assertIsNotNone(view, station._problem)
            np.testing.assert_allclose(f.mat(view['object']), p.placement.table_cubes[0], atol=1e-6)
            self.assertTrue(station.read()['air_stream_live'])
            time.sleep(.2)
            self.assertIsNone(station._view)
            self.assertIn('过期', station._problem)
            answer.update(stamp=time.time_ns(), calibration='other')
            time.sleep(.1)
            self.assertIn('标定不同', station._problem)
            answer.update(calibration=p.placement.profile_id, **{'raise': True})
            time.sleep(.1)
            self.assertIn('未就绪', station._problem)
            station._stop.set()
            t.join(1)
            self.assertFalse(t.is_alive())


if __name__ == '__main__':
    unittest.main()

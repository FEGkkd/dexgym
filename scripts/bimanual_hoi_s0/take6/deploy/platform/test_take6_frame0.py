"""The take6 mode through every session test of the pose-policy and R3 modes, plus its own opening of the hands, order of work, length and texts.
Synthetic feedback, in-memory packets only.  TAKE6_DIR: a policy directory that is not installed yet."""
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import pose_frame0
import session
import take6_frame0
import test_pose_frame0 as base
import test_r3_frame0
from take6_frame0 import BENDING, Take6FrameZero

take6_frame0.DIR = Path(os.environ.get('TAKE6_DIR', take6_frame0.DIR))
TOTAL = 2021


class TestTake6(base.TestPoseFrameZero):
    def setUp(self):
        keep = pose_frame0.DIR
        self.addCleanup(setattr, pose_frame0, 'DIR', keep)
        # The shared tests expect the hands where session.open_shape puts them: here they are the policy's own opening.
        with patch.object(base, 'PoseFrameZero', Take6FrameZero), patch.object(session, 'open_shape', lambda q, scale=None: self.p.open_hand(q)):
            super().setUp()

    def test_prepare_close_start_hold_stop(self):
        st = self.s.status()
        self.assertTrue(st['policy'].startswith('位姿策略 · take6 · take6_r21_long@20000 · '), st['policy'])
        self.assertEqual((st['r3_start'], st['total']), (0, TOTAL))
        self.grasp()
        drive = self.fake_drive(total=TOTAL)
        self.act('start', True)
        self.assertEqual((drive.resets, drive.start), (1, 0))
        n = len(self.port.frames)
        for _ in range(TOTAL-1):
            self.tick()
        self.assertEqual((self.s.phase, self.s.k), ('running', TOTAL-1))
        self.tick()
        self.assertEqual((self.s.phase, self.s.k, len(self.port.frames)-n), ('holding', TOTAL, TOTAL))
        for _ in range(100):      # the last command stays until the operator stops
            self.tick()
        self.assertEqual(self.s.phase, 'holding')
        self.act('stop', False)
        self.assertFalse(self.s.drive)

    def test_block_goes_in_before_the_hands_close(self):
        self.place()
        opened, closed = self.p.open_hand(self.a.fingers), self.a.fingers
        self.check_packet(self.port.frames[-1], opened)
        away = np.degrees(closed-opened)
        np.testing.assert_allclose(away[~BENDING], 0, atol=1e-9)
        self.assertTrue((away >= -1e-9).all() and away.max() < 15.0001 and (away[BENDING] > 14.9).mean() > .8, away.round(1))
        said = ' '.join(e['message'] for e in self.s.events)
        self.assertIn('请把方块放进左手并扶住，再点「合拢」', said)
        actions, _ = self.s.options()
        self.assertIn('close', actions)
        self.assertNotIn('start', actions)      # never a start with open hands
        self.act('close', True)
        for _ in range(500):
            self.tick()
            self.device.overrides['q'] = self.port.frames[-1][14:].copy()
            if self.s.phase == 'grasped': break
        self.assertEqual(self.s.phase, 'grasped')
        said = ' '.join(e['message'] for e in self.s.events)
        self.assertIn('请慢慢松手离开，再点「开始策略」', said)
        self.assertNotIn('放进双手', said)

    def test_close_clamps_blocked_fingers(self):
        """Fingers that the block stops where they are: the opening is smaller than the finger band, so Close ends by itself and squeezes with at most 15 deg."""
        self.place()
        blocked = self.device.overrides['q'].copy()
        self.act('close', True)
        for _ in range(500):
            self.tick()
            if self.s.phase == 'grasped': break
            self.assertLessEqual(np.abs(self.port.frames[-1][14:]-blocked).max(), session.R3_FINGER_BAND_RAD+1e-9)
        self.assertEqual(self.s.phase, 'grasped')
        self.assertLess(np.degrees(np.abs(self.port.frames[-1][14:]-blocked).max()), 15.001)

    def test_only_a_take6_policy(self):
        info = json.loads(json.dumps(self.p.bundle.info)); info['observation'] = 1199
        real = pose_frame0.load
        def other(*a):
            b, c, p = real(*a); b.info = info; return b, c, p
        with patch.object(pose_frame0, 'load', other), self.assertRaisesRegex(ValueError, '不是 take6 的策略包'):
            Take6FrameZero()

    def test_hands_do_not_touch(self):
        from hand_geometry import HandGeometry
        g, t = HandGeometry(), self.p.target(0, self.p.real)
        for q in (self.p.open_hand(t['q']), t['q']):
            self.assertGreater(g.gap_mm(t['wrist'], q), 20.)


if __name__ == '__main__':
    # only this file's tests: the imported base classes run in their own files
    unittest.main(argv=['take6', 'TestTake6'])

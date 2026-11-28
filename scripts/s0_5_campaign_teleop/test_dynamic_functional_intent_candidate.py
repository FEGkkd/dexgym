"""Controls for the causal signed-model candidate's path admission."""

from types import SimpleNamespace
import unittest

import numpy as np

from dynamic_functional_intent_candidate import SPEED_RAD_S, bounded_edge, quintic_extrema, restored_wrist_pair
from swept_live_guard import Reason


class FakeRobot:
    clearance_m = .0005
    bounds = np.tile([-2., 2.], (54, 1))
    coupling = np.zeros((8, 54))
    data = SimpleNamespace(ncon=0)

    def legality(self, q):
        return {"feasible": True, "collision_clearance_m": .002}


class FakeGuard:
    def __init__(self, reject_all=False):
        self.reject_all = reject_all
        self.boxes = []

    def prove(self, low, high, deadline_ns):
        self.boxes.append((low.copy(), high.copy()))
        deny = self.reject_all or high[0] - low[0] > .01
        self.last_metrics = {"termination": "QUERY_LIMIT" if deny else "PERMIT", "min_sample_gap_m": .002}
        return Reason.SWEEP_UNPROVEN if deny else Reason.PERMIT


class TrajectoryTests(unittest.TestCase):
    def test_quintic_derivative_extrema_against_independent_sample(self):
        t = np.linspace(0., 1., 100_001)
        duration = .02
        delta = np.linspace(-.1, .1, 54)
        speed, acceleration = quintic_extrema(delta, duration)
        numeric_speed = np.max(np.abs(30 * t ** 2 * (1 - t) ** 2)) * np.abs(delta) / duration
        numeric_accel = np.max(np.abs(60 * t * (1 - t) * (1 - 2 * t))) * np.abs(delta) / duration ** 2
        np.testing.assert_allclose(speed, numeric_speed, rtol=1e-10)
        np.testing.assert_allclose(acceleration, numeric_accel, rtol=1e-9)

    def test_rejected_edge_backtracks_within_speed_bounds(self):
        previous = np.zeros(54)
        proposal = np.ones(54)
        guard = FakeGuard()
        accepted, proof = bounded_edge(FakeRobot(), guard, previous, proposal, .02)
        self.assertAlmostEqual(accepted[0], .5 * SPEED_RAD_S[0] * .02 / 1.875)
        self.assertEqual([x["result"] for x in proof["attempts"]], ["SWEEP_UNPROVEN", "PERMIT"])
        self.assertTrue(np.all(np.asarray(proof["peak_abs_qd_rad_s"]) <= SPEED_RAD_S))
        np.testing.assert_array_equal(previous, np.zeros(54))
        np.testing.assert_array_equal(guard.boxes[-1][1], accepted)

    def test_hold_must_pass_the_same_swept_guard(self):
        previous = np.zeros(54)
        accepted, proof = bounded_edge(FakeRobot(), FakeGuard(reject_all=True), previous, np.ones(54), .02)
        self.assertIsNone(accepted)
        self.assertEqual(proof["attempts"][-1]["fraction"], 0.)
        self.assertEqual(proof["attempts"][-1]["result"], "SWEEP_UNPROVEN")

    def test_wrist_proxy_rejects_reflection(self):
        registered = np.repeat(np.eye(4)[None], 2, axis=0)
        registered[0, 0, 0] = -1.
        with self.assertRaises(ValueError):
            restored_wrist_pair(registered)


if __name__ == "__main__":
    unittest.main()

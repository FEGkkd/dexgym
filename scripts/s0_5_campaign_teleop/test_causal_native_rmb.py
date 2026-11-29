"""Regression checks for signed START and event-availability causality."""

from io import StringIO
import json
from types import SimpleNamespace
import unittest

import numpy as np

from build_causal_native_rmb import HandStream, NominalTimeline, StartLatch
from home_anchored_start_anchor import PRIMARY, Row, TICK_NS


class NativeStub:
    def __init__(self):
        self.calls = []
        self.resets = []

    def reset_side(self, side):
        self.resets.append(side)

    def step(self, row, receive, *, reconstructed, gate_open):
        self.calls.append((row["side"], receive, reconstructed, gate_open))
        value = [float(row["writer_sequence"])] * 20
        published = not row["geometry_issues"]
        return {"stage": "PUBLISHED" if published else "REJECTED", "published": published,
                "raw_rad": value, "filtered_rad": value}


def event(side, receive, index, *, writer=None, topology="default", invalid=False):
    asset = f"asset:{side}"
    physical = 2 * index
    return {"receive_ns": receive, "collector_mono_ns": 1000 + receive, "side": side, "glove_id": 1,
            "source_index": f"{asset}:{physical}", "writer_sequence": index, "source_instance": writer or side,
            "asset_id": asset, "asset_sha256": "sha", "physical_message": physical,
            "topology_id": topology, "geometry_issues": ["invalid"] if invalid else []}


class CandidateCausalityTests(unittest.TestCase):
    def test_native_holds_only_released_publications_and_resets_one_generation(self):
        events = [event("left", 0, 0), event("right", 5, 0), event("left", 10, 1, topology="bad", invalid=True),
                  event("right", 20, 1), event("left", 100, 2, topology="changed"), event("right", 150, 2)]
        assets = {f"manus_{side}": {"asset_id": f"asset:{side}", "sha256": "sha"} for side in ("left", "right")}
        native, trace = NativeStub(), StringIO()
        stream = HandStream(native, events, trace, 1000, 8, 60, assets)
        self.assertEqual(stream.at(7), [None, None])
        left, right = stream.at(8)
        self.assertEqual(left[:2], (0, 0))
        self.assertIsNone(right)
        self.assertEqual(stream.at(20)[0][:2], (0, 0))
        self.assertEqual(native.resets, [])
        self.assertEqual(stream.at(81), [None, None])
        self.assertEqual(stream.at(107), [None, None])
        left, right = stream.at(108)
        self.assertEqual(left[:2], (4, 100))
        self.assertIsNone(right)
        self.assertEqual(native.resets, [0])
        stream.finish()
        self.assertEqual(stream.counts, {"left": 3, "right": 3})
        self.assertEqual([json.loads(row)["available_ns"] for row in trace.getvalue().splitlines()],
                         [8, 13, 18, 28, 108, 158])

    def test_shared_start_latches_only_after_stable_history_and_restarts_only_on_generation(self):
        home = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        home[:, 0, 3] = [-0.3, 0.3]
        human = home.copy()
        human[:, :3, 3] = [[0.1, 0.2, 0.1], [0.1, 0.2, 0.6]]
        latch = StartLatch(home)
        versions = tuple((side, "one") for side in range(4))

        def observe(i, versions, *, valid=True):
            # A signed storage boundary alone has no authority to restart START.
            row = Row(f"part{i // 6}", i % 6, i * TICK_NS, i // 6, (), "VALID" if valid else "BAD",
                      tuple((f"writer{side}", i) for side in range(4)), np.full(4, i * TICK_NS),
                      human, np.ones((2, 5, 3)))
            return latch.observe(row, versions)

        for i in range(PRIMARY.ticks - 1):
            self.assertFalse(observe(i, versions))
            self.assertIsNone(latch.transform)
        i = PRIMARY.ticks - 1
        self.assertFalse(observe(i, versions))
        mapping = latch.transform.copy()
        self.assertEqual(latch.anchors[0]["last_cutoff_ns"], i * TICK_NS)
        mapped = mapping @ human
        np.testing.assert_allclose(mapped[:, :3, 3].mean(axis=0), home[:, :3, 3].mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(np.diff(mapped[:, :2, 3], axis=0), [[0.5, 0.0]], atol=1e-12)
        self.assertFalse(observe(i + 1, (None,) * 4, valid=False))
        np.testing.assert_array_equal(mapping, latch.transform)
        changed = (versions[0], versions[1], versions[2], (3, "two"))
        self.assertTrue(observe(i + 2, changed))
        self.assertIsNone(latch.transform)
        for j in range(i + 3, i + 2 + PRIMARY.ticks):
            self.assertFalse(observe(j, changed))
        self.assertEqual(latch.generation, 1)
        self.assertEqual(len(latch.anchors), 2)

    def test_marvin_uses_only_the_target_available_at_each_native_control_tick(self):
        target_history = []

        def marvin(target, measured, previous, branch, *, dt_s):
            target_history.append(target[:, 0, 3].tolist())
            self.assertEqual(dt_s, .004)
            return tuple(SimpleNamespace(
                pair_accepted=True, pair_hard_fault=False, accepted=True, ik_target_accepted=True,
                analytic_braking=False, analytic_exact_stop_used=False, rate_limited=False,
                workspace_projected=False, joint_command=q + .001, arm_angle_command_rad=0.)
                for q in previous.reshape(2, 7))

        robot = SimpleNamespace(home=np.zeros(54), bounds=np.tile([-1., 1.], (54, 1)))
        kernel = SimpleNamespace(propose=marvin, home_reference=lambda q: np.zeros(2))
        source = SimpleNamespace(at=lambda time: (None, None))
        frames = np.broadcast_to(np.eye(4), (7, 4, 4)).copy()
        timeline = NominalTimeline(robot, kernel, frames, source, 60_000_000)
        initial = frames[:2].copy()
        updated = initial.copy()
        updated[:, 0, 3] = [.1, -.1]

        timeline.set_target(0, initial, 0, permission=True, transform=np.eye(4), new_generation=False)
        timeline.advance(6_000_000, inclusive=False)
        timeline.set_target(6_000_000, updated, 0, permission=True, transform=np.eye(4), new_generation=False)
        timeline.advance(6_000_000, inclusive=True)
        self.assertEqual(target_history, [[0., 0.], [0., 0.]])
        self.assertEqual(timeline.arm_ns, 4_000_000)
        timeline.advance(8_000_000, inclusive=True)
        self.assertEqual(target_history[-1], [.1, -.1])
        self.assertEqual(timeline.arm_ns, 8_000_000)
        held = timeline.command.copy()
        timeline.set_target(10_000_000, None, 0, permission=False, transform=np.eye(4), new_generation=False)
        timeline.advance(12_000_000, inclusive=True)
        np.testing.assert_array_equal(timeline.command, held)
        self.assertFalse(timeline.sample(12_000_000)[1].any())


if __name__ == "__main__":
    unittest.main()

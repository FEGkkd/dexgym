"""Offline parity checks and optional synthetic 848x480 benchmark.

python -B -m unittest test_r3_depth_fast
python -B test_r3_depth_fast.py --bench
"""
import json
import sys
import time
import unittest

import numpy as np

if __package__:
    from .r3_depth import DepthAdapter, InsufficientPoints
    from .r3_depth_fast import FastDepthAdapter
    from .test_r3_depth import synthetic
else:
    from r3_depth import DepthAdapter, InsufficientPoints
    from r3_depth_fast import FastDepthAdapter
    from test_r3_depth import synthetic


def scene():
    cfg, profile, depth, rgb = synthetic(480, 848)
    cfg["depth"]["k"] = [429.57, 0, 427.76, 0, 429.57, 237.49, 0, 0, 1]
    cfg["color"]["k"] = [603.48, 0, 430.97, 0, 603.12, 242.54, 0, 0, 1]
    cfg["ext"]["t"] = [.0146, -.00035, .00027]
    profile["depth_correction"]["a_b_c"] = [1.03, .05, -.02]
    ref = profile["T_reference_camera"]
    ref[:3, :3] = [[1, 0, 0], [0, .8, -.6], [0, .6, .8]]
    ref[:3, 3] = [.02, .36, -.48]
    profile["T_simworld_camera"] = cfg["world_from_reference"] @ ref
    rng = np.random.default_rng(962)
    rgb[:] = rng.integers(0, 256, rgb.shape, np.uint8)
    depth[:] = rng.integers(350, 1100, depth.shape, np.uint16)
    return cfg, profile, depth, rgb


def outcome(adapter, depth, rgb):
    try:
        return adapter.convert(depth, rgb)
    except ValueError as exc:
        return None, (type(exc).__name__, str(exc), getattr(exc, "count", None))


def compare(ref, fast, depth, rgb):
    p, d = outcome(ref, depth, rgb)
    q, e = outcome(fast, depth, rgb)
    np.testing.assert_equal(e, d)
    if p is None:
        np.testing.assert_equal(q, None)
    else:
        np.testing.assert_equal(q.dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(q, p)
    return d


class FastDepthTests(unittest.TestCase):
    def test_native_resolution(self):
        cfg, profile, depth, rgb = scene()
        ref, fast = DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile)
        diag = compare(ref, fast, depth, rgb)
        self.assertEqual(diag["scanned_count"], 65536)
        compare(ref, fast, depth[::-1], rgb[:, ::-1])
        padded = np.pad(depth, ((0, 0), (0, 8)))[:, :-8]
        padded.flags.writeable = False
        compare(ref, fast, padded, rgb)
        for value in (0, 65535, 600):
            depth.fill(value)
            compare(ref, fast, depth, rgb)

    def test_prefix_and_exact_counts(self):
        cfg, profile, depth, rgb = synthetic(256, 288)
        cfg["roi_ref_m"] = [2, 2, 2]
        ref, fast = DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile)
        depth.fill(0)
        depth.flat[ref._order[:1023]] = 500
        with self.assertRaises(InsufficientPoints) as caught:
            fast.convert(depth, rgb)
        self.assertEqual(caught.exception.count, 1023)
        compare(ref, fast, depth, rgb)
        depth.flat[ref._order[65536]] = 500
        self.assertEqual(compare(ref, fast, depth, rgb)["scanned_count"], depth.size)
        depth.flat[ref._order[65535]] = 500
        self.assertEqual(compare(ref, fast, depth, rgb)["valid_count"], 1024)

    def test_pixel_ties_and_strict_bounds(self):
        cfg, profile, depth, rgb = synthetic(64, 64)
        cfg["ext"]["t"] = [.5/128, 0, 0]
        rgb[:, :, 0] = np.arange(64)
        profile["accepted"] = True
        cfg["roi_ref_m"] = [.25, .1875, .20]
        ref, fast = DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile)
        self.assertTrue(compare(ref, fast, depth, rgb)["calibration_accepted"])
        cfg["z_limits_m"] = [.5, 1.]
        compare(DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile), depth, rgb)

    def test_errors(self):
        cfg, profile, depth, rgb = synthetic()
        ref, fast = DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile)
        for d, c in ((depth[:-1], rgb), (depth.astype(float), rgb),
                     (depth, rgb[..., 0]), (depth, rgb.astype(float))):
            compare(ref, fast, d, c)
        profile["depth_correction"]["a_b_c"] = [1, 10, 0]
        compare(DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile), depth, rgb)
        cfg["ext"]["R"] = np.diag([-1, 1, -1])
        compare(DepthAdapter(cfg, profile), FastDepthAdapter(cfg, profile), depth, rgb)


def bench():
    cfg, profile, depth, rgb = scene()
    ref = DepthAdapter(cfg, profile)
    fast = FastDepthAdapter(cfg, profile, require_native=True)
    sparse = np.zeros_like(depth)
    sparse[230:245, 415:430] = 600
    outside = np.full_like(depth, 600)
    outside[:, 125:700] = 2500
    for name, d in (("mixed", depth), ("dense", np.full_like(depth, 600)),
                    ("sparse", sparse), ("outside", outside), ("far", np.full_like(depth, 2500)),
                    ("zero", np.zeros_like(depth))):
        diag = compare(ref, fast, d, rgb)
        row = dict(scene=name, diagnostics=diag)
        for label, adapter in (("ref", ref), ("native", fast)):
            for _ in range(5):
                outcome(adapter, d, rgb)
            ms = []
            for _ in range(100):
                start = time.perf_counter_ns()
                outcome(adapter, d, rgb)
                ms.append((time.perf_counter_ns() - start) / 1e6)
            row[label + "_ms_p50_p95_p99_max"] = np.percentile(ms, [50, 95, 99, 100]).tolist()
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--bench"]:
        bench()
    else:
        unittest.main()

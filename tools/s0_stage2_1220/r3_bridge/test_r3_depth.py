"""Synthetic native D435 tests. Run python -B -m unittest test_r3_depth."""
import unittest

import numpy as np

if __package__:
    from .r3_depth import DepthAdapter
else:
    from r3_depth import DepthAdapter


def synthetic(h=40, w=40):
    k = np.array([[64., 0, w/2], [0, 64., h/2], [0, 0, 1.]])
    stream = dict(k=k.ravel().tolist(), width=w, height=h)
    world = np.eye(4)
    world[:3, 3] = [.2, -.1, 1.2]
    world[:2, :2] = [[0, -1], [1, 0]]
    ref = np.eye(4)
    ref[2, 3] = -.5
    cfg = dict(depth=stream.copy(), color=stream.copy(),
               ext=dict(R=np.eye(3), t=[0., 0., 0.]), z_limits_m=[.1, 1.2],
               world_from_reference=world, roi_ref_m=[.25, .2, .2])
    profile = dict(accepted=False, depth_correction=dict(a_b_c=[1., 0., 0.]),
                   T_simworld_reference=world.copy(), T_simworld_camera=world @ ref,
                   T_reference_camera=ref)
    depth = np.full((h, w), 500, dtype=np.uint16)
    rgb = np.full((h, w, 3), [20, 70, 120], dtype=np.uint8)
    return cfg, profile, depth, rgb


class DepthTests(unittest.TestCase):
    def test_output_and_diagnostics(self):
        cfg, profile, d, rgb = synthetic()
        adapter = DepthAdapter(cfg, profile)
        points, metrics = adapter.convert(d, rgb)
        self.assertEqual(points.shape, (1024, 6))
        self.assertEqual(points.dtype, np.float32)
        self.assertIs(metrics["calibration_accepted"], False)
        self.assertEqual(metrics["valid_count"], d.size)
        self.assertAlmostEqual(metrics["rgb_median_8bit"], 60.75)
        np.testing.assert_allclose(points[:, 2], 0, atol=1e-7)
        np.testing.assert_allclose(points[0, 3:], np.array([20, 70, 120])/255.)
        np.testing.assert_array_equal(points, adapter.convert(d, rgb)[0])
        self.assertEqual(len(np.unique(points[:, :3], axis=0)), 1024)

    def test_rgb_rounding_and_ray_correction_before_reference_transform(self):
        cfg, profile, d, rgb = synthetic()
        profile["accepted"] = True
        cfg["ext"] = dict(R=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], t=[.006, 0, 0])
        profile["depth_correction"]["a_b_c"] = [1.03, .05, -.02]
        ref = profile["T_reference_camera"]
        ref[0, 3] = .01
        profile["T_simworld_camera"] = cfg["world_from_reference"] @ ref
        cfg["placement"] = dict(pos=[0, 0, 0], R=np.eye(3))  # old camera pose
        rgb[:, :, 0] = np.arange(40)
        rgb[:, :, 1] = np.arange(40)[:, None]
        points, metrics = DepthAdapter(cfg, profile).convert(d, rgb)
        self.assertIs(metrics["calibration_accepted"], True)
        # u_c = 40 - v_d + .768, v_c = u_d. Two rows project outside.
        self.assertEqual(metrics["valid_count"], 38 * 40)
        uc, vc = np.rint(points[:, 3:5].T * 255)
        x = (uc - 21)/128. + .006
        y = (vc - 20)/128.
        factor = 1.03 + .1*x - .04*y
        expected = np.column_stack((x/factor + .01, y/factor, .5/factor - .5))
        np.testing.assert_allclose(points[:, :3], expected, atol=1e-7)

    def test_priority_and_fallback(self):
        cfg, profile, d, rgb = synthetic(256, 288)
        cfg["roi_ref_m"] = [2, 2, 2]
        adapter = DepthAdapter(cfg, profile)
        points, metrics = adapter.convert(d, rgb)
        self.assertEqual(metrics["valid_count"], 65536)
        # All (16i,16j) are first, in seed-7 jitter order.
        jitter = np.random.default_rng(7).random(d.shape)[::16, ::16]
        v, u = np.unravel_index(jitter.argsort(axis=None), jitter.shape)
        expected = np.column_stack(((16*u-144)/128., (16*v-128)/128.))
        np.testing.assert_allclose(points[:len(u), :2], expected)
        d[:] = 0
        d[:4, :256] = 500
        _, metrics = adapter.convert(d, rgb)
        self.assertEqual(metrics["scanned_count"], d.size)
        self.assertEqual(metrics["valid_count"], 1024)
        d[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "1023"):
            adapter.convert(d, rgb)

    def test_input_rejections(self):
        cfg, profile, d, rgb = synthetic()
        a = DepthAdapter(cfg, profile)
        for bad, image in ((d * .001, rgb), (d[:-1], rgb), (d, rgb[:, :, 0]),
                           (d, rgb.astype(float)), (d*0, rgb), (d*10, rgb)):
            with self.assertRaises(ValueError):
                a.convert(bad, image)
        k = np.reshape(cfg["depth"]["k"], (3, 3))
        a.check_intrinsics(k, k.astype(np.float32))
        for bad in (k + .02, k * np.nan, k.ravel(), k.astype(int)):
            with self.assertRaises(ValueError):
                a.check_intrinsics(k, bad)
            with self.assertRaises(ValueError):
                a.check_intrinsics(bad, k)

    def test_calibration_rejections(self):
        cfg, profile, d, rgb = synthetic()
        for obj, key, bad in (
            (cfg["ext"], "R", np.diag([1., -1., 1.])),
            (cfg["ext"], "t", [np.inf, 0., 0.]),
            (cfg, "z_limits_m", [100, 1200]),
            (profile, "accepted", "false"),
            (profile, "T_reference_camera", np.eye(4)),
            (profile, "T_simworld_reference", np.eye(4)),
            (profile["depth_correction"], "a_b_c", [1., np.nan, 0.]),
        ):
            old, obj[key] = obj[key], bad
            with self.assertRaises(ValueError):
                DepthAdapter(cfg, profile)
            obj[key] = old
        profile["depth_correction"]["a_b_c"] = [1, 10, 0]
        with self.assertRaises(ValueError):
            DepthAdapter(cfg, profile).convert(d, rgb)


if __name__ == "__main__":
    unittest.main()

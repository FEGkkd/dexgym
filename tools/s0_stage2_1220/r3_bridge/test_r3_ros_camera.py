"""Inject synthetic callbacks with no ROS imports, network or hardware."""
import json
from types import SimpleNamespace as Msg
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import r3_ros_camera as camera
    from .test_r3_depth import DepthAdapter, synthetic
else:
    import r3_ros_camera as camera
    from test_r3_depth import DepthAdapter, synthetic


class FakeNode:
    def __init__(self):
        self.counts, self.callbacks, self.qos = {}, {}, {}

    def create_subscription(self, msg, topic, callback, qos):
        self.callbacks[topic] = callback
        self.qos[topic] = qos
        self.counts[topic] = 1

    def count_publishers(self, topic):
        return self.counts[topic]


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.cfg, profile, self.depth, self.rgb = synthetic()
        self.cfg["ext"]["R"] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        self.cfg["depth"].update(frame="camera_depth_optical_frame", model="plumb_bob")
        self.cfg["color"].update(frame="camera_color_optical_frame", model="plumb_bob")
        self.node = FakeNode()
        self.adapter = DepthAdapter(self.cfg, profile)
        with patch.object(camera, "_ros", return_value=(1, 2, 3, "sensor", "static")):
            self.cam = camera.Camera(self.node, self.adapter, self.cfg)
        self.emit("rgb_info", self.msg("rgb"))
        self.emit("depth_info", self.msg("depth"))
        self.ext = Msg(rotation=self.cfg["ext"]["R"].T.ravel(), translation=[0., 0., 0.])

    def emit(self, key, msg):
        self.node.callbacks[camera._TOPICS[key]](msg)

    def msg(self, key, ms=1000):
        depth = key == "depth"
        cfg = self.cfg["depth" if depth else "color"]
        header = Msg(frame_id=cfg["frame"], stamp=Msg(sec=ms//1000, nanosec=(ms%1000)*10**6))
        data = self.depth if depth else self.rgb
        return Msg(header=header, height=40, width=40, k=cfg["k"].copy(), d=[0.]*5,
                   distortion_model="plumb_bob", encoding="16UC1" if depth else "rgb8",
                   step=data.strides[0], is_bigendian=0, data=data.tobytes())

    def pair(self, rgb=1000, depth=1030):
        self.emit("rgb", self.msg("rgb", rgb))
        self.emit("depth", self.msg("depth", depth))

    def snap(self, ms=1050):
        cloud, metrics, blockers = self.cam.snapshot(ms*10**6)
        json.dumps(metrics, allow_nan=False)
        return cloud, metrics, blockers

    def test_topics_and_diagnostic_fallback(self):
        self.assertEqual(len(self.node.qos), 5)
        self.assertEqual(self.node.qos["/camera/camera/extrinsics/depth_to_color"], "static")
        self.assertEqual(list(self.node.qos.values()).count("sensor"), 4)
        self.assertIsNone(self.snap()[0])
        self.node.counts[camera._TOPICS["ext"]] = 0
        self.pair()
        points, m, b = self.snap()
        self.assertEqual(points.shape, (1024, 6))
        self.assertEqual(m["points"], 1024)
        self.assertTrue(b)
        self.assertFalse(m["extrinsics_verified"])
        self.assertFalse(m["calibration_accepted"])
        self.assertAlmostEqual(m["brightness"], 60.75)

    def test_no_rgb_backfill_and_single_conversion(self):
        self.emit("ext", self.ext)
        self.emit("depth", self.msg("depth", 990))
        self.emit("rgb", self.msg("rgb"))
        self.assertIsNone(self.snap()[0])
        self.emit("depth", self.msg("depth", 1030))
        self.rgb[:] = 0
        self.emit("rgb", self.msg("rgb", 1040))
        with patch.object(self.adapter, "convert", wraps=self.adapter.convert) as convert:
            points, m, b = self.snap()
            self.assertIs(points, self.snap()[0])
            self.assertEqual(convert.call_count, 1)
        self.assertFalse(b)
        self.assertEqual((m["rgb_age_ms"], m["depth_age_ms"]), (50, 20))
        self.assertEqual(m["rgb_stamp_ns"], 10**9)
        self.emit("depth", self.msg("depth", 1070))
        _, m, b = self.snap(1090)
        self.assertFalse(b)
        self.assertEqual((m["hz"], m["brightness"]), (25, 0))

    def test_reject_stale_skew_and_reordering(self):
        self.pair()
        self.assertIsNotNone(self.snap(1230)[0])
        self.assertIsNone(self.snap(1231)[0])
        self.pair(1300, 1400)
        self.assertIsNone(self.snap(1551)[0])  # RGB too old
        self.pair(1600, 1701)
        self.assertIsNone(self.snap(1710)[0])
        self.pair(1750, 1760)
        self.assertIsNone(self.snap(1759)[0])  # depth in future
        self.pair(1800, 1810)
        self.assertIsNotNone(self.snap(1811)[0])
        self.emit("rgb", self.msg("rgb", 1799))
        self.assertIsNone(self.snap(1811)[0])
        self.pair(1820, 1830)
        self.emit("depth", self.msg("depth", 1830))
        self.assertIsNone(self.snap(1831)[0])
        self.assertGreaterEqual(self.snap(1831)[1]["dropped"], 6)

    def test_conflicts_clear_cached_frame(self):
        self.emit("ext", self.ext)
        self.pair()
        self.assertIsNotNone(self.snap()[0])
        self.node.counts[camera._TOPICS["rgb"]] = 2
        self.assertIsNone(self.snap()[0])
        self.node.counts[camera._TOPICS["rgb"]] = 1
        self.assertIsNone(self.snap()[0])
        self.pair(1050, 1060)
        self.emit("ext", Msg(rotation=self.cfg["ext"]["R"].ravel(), translation=[0]*3))
        self.assertIsNone(self.snap(1070)[0])
        self.emit("ext", self.ext)
        self.pair(1080, 1090)
        info = self.msg("depth")
        info.k[0] += 1
        self.emit("depth_info", info)
        self.assertIsNone(self.snap(1100)[0])

    def test_bad_inputs_and_no_points(self):
        for ms, attrs in enumerate((dict(encoding="bgr8"), dict(step=2), dict(data=b""),
                                    dict(width=42)), 1000):
            msg = self.msg("rgb", ms)
            vars(msg).update(attrs)
            self.emit("rgb", msg)
            self.assertIsNone(self.snap()[0])
        self.pair(1040, 1050)
        msg = self.msg("rgb", 1060)
        msg.header.frame_id = "other"
        self.emit("rgb", msg)
        self.assertIsNone(self.snap(1070)[0])
        self.depth[:] = 0
        self.pair(1080, 1090)
        points, m, reasons = self.snap(1100)
        self.assertIsNone(points)
        self.assertTrue(any("转换失败" in b for b in reasons))
        self.assertEqual(m["points"], 0)

    def test_padded_big_endian_depth(self):
        msg = self.msg("depth")
        msg.is_bigendian = 1
        msg.step += 4
        msg.data = np.pad(self.depth, ((0, 0), (0, 2))).astype(">u2").tobytes()
        np.testing.assert_array_equal(camera._image(msg, True), self.depth)


if __name__ == "__main__":
    unittest.main()
